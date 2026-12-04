"""S17 video-stage retargeting and native Orca ball grasp physics."""

from dataclasses import dataclass
from itertools import combinations
from collections import Counter
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from s12_soft import BASE, CENTER, FINGERS, numbers, tetra_metrics

OUT = BASE.parents[2] / "S17"
MASS = .035
FRICTION = 1.35
DT = .05
RESIDUAL_BOUND = .08
# Manual timestamps from the actual KIT #3334 RGB preview. The simulator
# stretches the approach and contact windows to respect Orca slew limits.
VIDEO_SEC = np.array([1.00, 1.60, 1.80, 2.16, 2.32, 2.88])
STAGES_SEC = np.array([0., 1., 2., 3.7, 4.6, 5.6])
RETRACT_SEC = 4.15
HOLD_SEC = 3.
END_SEC = 9.05
LIFT_M = .05
CONTACT_RADIUS = .0005
MAX_STRAIN = .30
MAX_PENETRATION = .003
MAX_FORCE = 30.
PHASE_OBS_COLUMN = 62


def smooth(value):
    u = np.clip(value, 0., 1.)
    return u*u*(3.-2.*u)


def fraction(time, start, end):
    return (time-start)/(end-start)


@dataclass(frozen=True)
class GraspPlan:
    diameter: float
    relative_center: np.ndarray
    ctrl_open: np.ndarray
    ctrl_touch: np.ndarray
    ctrl_press: np.ndarray
    rotation_deg: float = 180.

def tetra_sphere(radius):
    """Conforming icosphere, with shared midpoint and center vertices."""
    phi = (1+np.sqrt(5))/2
    surface = []
    for a in (-1., 1.):
        for b in (-phi, phi):
            surface.extend([(0., a, b), (b, 0., a), (a, b, 0.)])
    points = np.asarray(surface)
    hull = ConvexHull(points)
    midpoint = np.asarray([(points[a]+points[b])/2 for a, b in sorted({
        tuple(sorted(edge)) for face in hull.simplices for edge in combinations(face, 2)
    })])
    points = np.vstack((points, midpoint))
    points = radius * points/np.linalg.norm(points, axis=1)[:, None]
    hull = ConvexHull(points)
    cells = np.c_[np.full(len(hull.simplices), len(points), int), hull.simplices]
    vertices = np.vstack((points, np.zeros(3)))
    edges = vertices[cells[:, 1:]]-vertices[cells[:, :1]]
    reversed_cells = np.linalg.det(edges) < 0
    cells[reversed_cells, 2:] = cells[reversed_cells, 2:][:, ::-1]
    faces = Counter(tuple(sorted(face)) for cell in cells for face in combinations(cell, 3))
    assert max(faces.values()) == 2
    assert {face for face, count in faces.items() if count == 1} == {
        tuple(sorted(face)) for face in hull.simplices
    }
    return vertices, cells


def scene_xml(diameter, timestep, plan=None, young=None, friction=FRICTION, damping=.002):
    root = ET.parse(BASE).getroot()
    root.set("model", "S17 Orca sphere grasp")
    root.find("option").set("timestep", str(timestep))
    if young is not None:
        root.find("option").set("jacobian", "sparse")
        defaults = ET.SubElement(root.find("default"), "default", {"class": "s17_vertices"})
        ET.SubElement(defaults, "joint", damping="0", stiffness="0", limited="false",
                      frictionloss="0", armature="0")
    world = root.find("worldbody")
    for name in ("cube", "cube_support"):
        world.remove(world.find(f"body[@name='{name}']"))
    for tag in ("tendon", "keyframe"):
        for node in root.findall(tag):
            root.remove(node)
    if plan is not None:
        mount = world.find("body[@name='right_mount']")
        source_rotation = Rotation.from_quat(np.fromstring(mount.get("quat"), sep=" ")[[1,2,3,0]])
        rotation = Rotation.from_euler("x", plan.rotation_deg, degrees=True)
        position = CENTER - rotation.apply(plan.relative_center)
        quat = (rotation*source_rotation).as_quat()[[3,0,1,2]]
        for node in (mount, world.find("body[@name='s10_target']")):
            node.set("pos", numbers(position))
            node.set("quat", numbers(quat))
    body = ET.SubElement(world, "body", name="ball", pos=numbers(CENTER))
    radius = diameter/2
    friction_text = numbers([friction, .025, .004])
    if young is None:
        ET.SubElement(body, "freejoint", name="ball_free")
        ET.SubElement(body, "geom", name="ball_geom", type="sphere", size=str(radius),
                      contype="2", conaffinity="5", condim="3", mass=str(MASS),
                      friction=friction_text, rgba=".95 .40 .15 1")
    else:
        body.set("childclass", "s17_vertices")
        vertices, cells = tetra_sphere(radius-CONTACT_RADIUS)
        flex = ET.SubElement(body, "flexcomp", name="ball_flex", type="direct", dim="3",
                             dof="full", mass=str(MASS), radius=str(CONTACT_RADIUS),
                             point=numbers(vertices), element=" ".join(map(str, cells.ravel())),
                             rgba=".95 .40 .15 1")
        ET.SubElement(flex, "contact", contype="2", conaffinity="5", condim="3",
                      friction=friction_text, solref=".004 1", solimp=".95 .99 .001",
                      selfcollide="auto", internal="true")
        ET.SubElement(flex, "elasticity", young=str(young), poisson=".3", damping=str(damping))
        ET.SubElement(flex, "edge", equality="false", damping="0")
    tray = ET.SubElement(world, "body", name="s17_tray", mocap="true",
                         pos=numbers(CENTER - [0., 0., radius+.002]))
    ET.SubElement(tray, "geom", name="s17_tray_geom", type="box", size=".018 .018 .002",
                  contype="4", conaffinity="2", rgba=".25 .35 .4 1")
    return ET.tostring(root, encoding="unicode")


def fit_plan(diameter, theta, elevation, seed, rotation_deg=180.):
    """Use Orca FK to fit a thumb-opposed spherical grasp with clean pad normals."""
    m = mujoco.MjModel.from_xml_string(scene_xml(diameter, .002))
    d = mujoco.MjData(m)
    qids = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    ball_qid = m.joint("ball_free").qposadr[0]
    ball_geom = m.geom("ball_geom").id
    joint_low, joint_high = m.actuator_ctrlrange.T
    mount = m.body("right_mount").pos.copy()
    fingertips = np.array([m.geom(f"orca_{finger}_tip_proxy_fit_02").id for finger in FINGERS[:len(theta)]])
    bodies = m.geom_bodyid[fingertips]
    sizes = m.geom_size[fingertips, 0]
    theta, elevation = np.deg2rad(theta), np.deg2rad(elevation)
    radial = np.array([np.sin(theta)*np.cos(elevation), np.cos(theta)*np.cos(elevation),
                       np.sin(elevation)]).T
    hand_geoms = np.flatnonzero(m.geom_contype == 1)
    inactive = np.setdiff1d(hand_geoms, fingertips)
    slopes = np.array([0., 0., 1.])
    qinitial = np.array([0., 0., .3, .9, 0., .3, 1.1, 0., .3, 1.25, 0., .3, 1.25, 0., .25, 1., .1])
    rng = np.random.default_rng(seed)
    qinitial = np.clip(qinitial+rng.normal(0., .16, 17), joint_low+1e-6, joint_high-1e-6)
    bounds = (np.r_[joint_low, -.07, .02, .15], np.r_[joint_high, .05, .12, .24])
    initial = np.r_[qinitial, -.013, .052, .19] + np.r_[np.zeros(17), rng.normal(0., .004, 3)]

    def error(x):
        q, relative = x[:17], x[17:]
        center = mount+relative
        d.qpos[qids] = q
        d.qpos[ball_qid:ball_qid+3] = center
        mujoco.mj_kinematics(m, d)
        fromto = np.zeros(6)
        distances = np.array([mujoco.mj_geomDistance(m, d, ball_geom, int(i), .004, fromto)
                              for i in inactive])
        directions = -d.xmat[bodies].reshape(-1, 3, 3)[:, :, 0]
        targets = center + (diameter/2+sizes)[:, None]*radial
        return np.r_[(d.geom_xpos[fingertips]-targets).ravel(),
                     .012*(directions + radial).ravel(), 3*np.minimum(0., distances+.0002),
                     .0008*(q-qinitial), .015*(relative-initial[17:])*slopes]

    fit = least_squares(error, initial, bounds=bounds, max_nfev=220, diff_step=1e-4)
    fit_error = error(fit.x)
    q = fit.x[:17]
    # Preload and opening are defined by moving active distal pads along the
    # sphere normals, rather than guessing a sign for every Orca joint.
    jac = np.zeros((3, m.nv))
    angular = np.zeros_like(jac)
    mujoco.mj_forward(m, d)
    act_dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    normal_jacobian = []
    for geom, direction in zip(fingertips, radial):
        mujoco.mj_jacGeom(m, d, jac, angular, int(geom))
        normal_jacobian.append(direction @ jac[:, act_dofs])
    normal_jacobian = np.asarray(normal_jacobian)
    # Do not alter wrist as a substitute for an opening/closing action.
    normal_jacobian[:, 0] = 0.
    pseudo_inverse = normal_jacobian.T @ np.linalg.solve(
        normal_jacobian @ normal_jacobian.T + .00012*np.eye(len(radial)), np.eye(len(radial))
    )
    inward = pseudo_inverse @ np.full(len(radial), -.0030)
    outward = pseudo_inverse @ np.full(len(radial), .015)
    plan = GraspPlan(diameter, fit.x[17:].copy(), np.clip(q+outward, joint_low, joint_high),
                     q.copy(), np.clip(q+inward, joint_low, joint_high), rotation_deg)
    surface_error = np.linalg.norm(d.geom_xpos[fingertips] - (mount+fit.x[17:]), axis=1)-diameter/2-sizes
    d.qpos[qids] = plan.ctrl_open
    mujoco.mj_kinematics(m, d)
    return plan, dict(fit_norm_m=float(np.linalg.norm(fit_error)),
                      pad_error_m=np.linalg.norm(fit_error[:3*len(radial)].reshape(-1, 3), axis=1).tolist(),
                      pad_surface_error_m=surface_error.tolist(),
                      open_thumb_index_span_m=float(np.linalg.norm(d.geom_xpos[fingertips[0]]-d.geom_xpos[fingertips[1]])),
                      nfev=fit.nfev)


class BallGrasp:
    def __init__(self, plan, *, timestep=.002, young=None, friction=FRICTION, damping=.002,
                 pulses=(), aligned_single=False):
        self.plan, self.young = plan, young
        self.xml = scene_xml(plan.diameter, timestep, plan, young, friction, damping)
        self.model = m = mujoco.MjModel.from_xml_string(self.xml)
        self.data = d = mujoco.MjData(m)
        self.substeps = round(DT/timestep)
        if not np.isclose(self.substeps*timestep, DT):
            raise ValueError("Nonintegral physics substeps")
        self.low, self.high = m.actuator_ctrlrange.T.copy()
        self.qids = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.dofids = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.root_qid = int(m.joint("s10_hand_free").qposadr[0])
        self.mount = m.body("right_mount").id
        self.hand = int(m.body_mocapid[m.body("s10_target").id])
        self.tray = int(m.body_mocapid[m.body("s17_tray").id])
        self.tray_geom = m.geom("s17_tray_geom").id
        self.ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self.flex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "ball_flex")
        self.ball_body = m.body("ball").id
        self.fingers = np.full(m.ngeom, -1, int)
        self.pads = np.zeros(m.ngeom, bool)
        for i in range(m.ngeom):
            name = m.geom(i).name
            for finger, label in enumerate(FINGERS):
                if name.startswith(f"orca_{label}_"):
                    self.fingers[i] = finger
                    self.pads[i] = "_tip_" in name or "_prox_" in name
        self.geom_bodies = m.geom_bodyid.copy()
        self.tip_geoms = [m.geom(f"orca_{f}_tip_ball_proxy").id for f in FINGERS]
        mujoco.mj_forward(m, d)
        if young is not None:
            self.elements = m.flex_elem.reshape(-1, 4).copy()
            rest = self.vertices.copy()
            edges = (rest[self.elements[:, 1:]]-rest[self.elements[:, :1]]).transpose(0, 2, 1)
            self.rest_inverse = np.linalg.inv(edges)
        self.tray_home = d.mocap_pos[self.tray].copy()
        self.goal = m.body_pos[self.mount].copy()
        self.model_quat = m.body_quat[self.mount].copy()
        microtime = np.arange(1, round(END_SEC/DT)*self.substeps+1)*timestep
        self.approach = smooth(fraction(microtime, STAGES_SEC[0], STAGES_SEC[2]))
        self.lift = LIFT_M*smooth(fraction(microtime, STAGES_SEC[4], STAGES_SEC[5]))
        self.retract = .16*smooth(fraction(microtime, RETRACT_SEC, 4.55))
        self.push_active = (microtime >= 6.15) & (microtime < 6.25)
        if aligned_single:
            self.push_active[:] = False
            self.push_active[123*self.substeps:125*self.substeps] = True
        self.external_schedule = np.zeros((round(END_SEC/DT), 3))
        previous_end = 0
        for start, duration, vector in pulses:
            vec = np.asarray(vector, float)
            if (start < max(previous_end, 113) or duration <= 0 or
                start+duration >= len(self.external_schedule) or not np.isfinite(vec).all() or
                vec.shape != (3,)):
                raise ValueError("Invalid S17 disturbance schedule")
            self.external_schedule[start:start+duration] = vec
            previous_end = start+duration
        self.scheduled_push = bool(pulses)
        self.episode = None
        self.reset(0)

    @property
    def vertices(self):
        return self.data.flexvert_xpos if self.young is not None else self.data.xpos[[self.ball_body]]

    @property
    def center(self):
        return self.vertices.mean(axis=0)

    def set_episode(self, seed, *, jitter=0., push=0., preload=1., course=1.):
        episode = (seed, jitter, push, preload, course)
        if self.episode == episode:
            return
        self.episode = episode
        rng = np.random.default_rng(seed)
        self.offset = np.r_[rng.uniform(-jitter, jitter, 2), 0.]
        angle = rng.uniform(0., 2*np.pi)
        self.push = push*np.array([np.cos(angle), np.sin(angle), 0.])
        self.preload = preload
        self.initial_ctrl = self.plan.ctrl_open + (1-course)*(self.plan.ctrl_touch-self.plan.ctrl_open)
        self.at_goal = self.goal + self.offset
        self.home = self.at_goal + [0., 0., .12*course]
        if self.young is None:
            self.force_ids = np.array([self.ball_body])
            self.force_weights = np.ones((1, 1))
        else:
            self.force_ids = self.model.flex_vertbodyid
            self.force_weights = self.model.body_mass[self.force_ids, None]/MASS
        self.applied_force = self.push*self.force_weights

    def reset(self, seed, *, jitter=0., push=0., preload=1., course=1.):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.set_episode(seed, jitter=jitter, push=push, preload=preload, course=course)
        d.qpos[self.root_qid:self.root_qid+7] = np.r_[self.home, self.model_quat]
        d.mocap_pos[self.hand] = self.home
        d.mocap_quat[self.hand] = self.model_quat
        d.qpos[self.qids] = self.initial_ctrl
        d.ctrl[:] = self.initial_ctrl
        self.step_count = 0
        self.hold = self.best = 0.
        mujoco.mj_forward(m, d)
        self.last_load, *_ = self.contacts()
        self.last_strain = 0.
        self.physics_error = None
        self.previous_center = self.center.copy()
        self.center_velocity = np.zeros(3)
        return self.observe()

    def reference(self, time, *, linear=False):
        progress = fraction(time, STAGES_SEC[2], STAGES_SEC[3])
        u = np.clip(progress, 0., 1.) if linear else smooth(progress)
        end = self.plan.ctrl_touch + self.preload*(self.plan.ctrl_press-self.plan.ctrl_touch)
        return np.clip(self.initial_ctrl + u*(end-self.initial_ctrl), self.low, self.high)

    def contacts(self):
        d = self.data
        c = d.contact[:d.ncon]
        match = c.flex == self.flex if self.young is not None else c.geom == self.ball_geom
        selected = np.flatnonzero(match.any(axis=1) & (c.efc_address >= 0) & (c.dist <= 0))
        if not len(selected):
            return np.zeros(5), 0., 0., 0., 0.
        force = np.maximum(0., d.efc_force[c.efc_address[selected]])
        depth = max(0., -float(np.min(c.dist[selected])))
        side = (~match[selected, 0]).astype(int)
        gids = c.geom[selected, 1-side]
        external = gids >= 0
        gids, force, selected, side = gids[external], force[external], selected[external], side[external]
        normal = c.frame[selected, :3]*np.where(side[:, None] == 1, 1., -1.)
        local_x = self.data.xmat[self.geom_bodies[gids]].reshape(-1, 3, 3)[:, :, 0]
        finger = self.fingers[gids]
        clean = (finger >= 0) & self.pads[gids] & (np.sum(normal*local_x, axis=1) <= -.4)
        tray = gids == self.tray_geom
        load = np.bincount(finger[clean], weights=force[clean], minlength=5)
        forbidden = force[~(clean | tray) & (force > .02)].sum()
        return load, float(np.max(force, initial=0)), depth, float(force[tray].sum()), float(forbidden)

    def observe(self, include_reference=False):
        d = self.data
        center = self.center
        phase = min(1., self.step_count*DT/END_SEC)
        reference = self.normalize(self.reference((self.step_count+1)*DT)) if include_reference else np.zeros(17)
        return np.r_[self.normalize(d.qpos[self.qids]), np.clip(.1*d.qvel[self.dofids], -5., 5.),
                     self.normalize(d.ctrl), 10*(center-CENTER), np.clip(self.center_velocity, -2., 2.),
                     np.clip(self.last_load, 0., 5.), phase, reference].astype(np.float32)

    def normalize(self, control):
        return 2*(control-self.low)/(self.high-self.low)-1.

    def step(self, target, *, precise=False):
        m, d = self.model, self.data
        d.ctrl[:] = np.clip(np.clip(target, self.low, self.high), d.ctrl-.1, d.ctrl+.1)
        min_load = np.full(5, np.inf)
        peak = depth = tray = forbidden = strain = 0.
        min_volume = 1.
        start = self.step_count*self.substeps
        end = start+self.substeps
        fixed = all(signal[start] == signal[end-1]
                    for signal in (self.approach, self.lift, self.retract, self.push_active))
        accelerated = fixed and not precise
        loads = np.zeros(5)
        impulse = np.zeros(3)
        scheduled_force = self.external_schedule[self.step_count]*self.force_weights
        self.physics_error = None
        for i in range(start, start+1 if accelerated else end):
            d.mocap_pos[self.hand] = self.home + self.approach[i]*(self.at_goal-self.home) + [0., 0., self.lift[i]]
            d.mocap_pos[self.tray] = self.tray_home - [0., 0., self.retract[i]]
            if self.scheduled_push:
                applied = scheduled_force
            else:
                applied = self.applied_force if self.push_active[i] else 0.
            d.xfrc_applied[self.force_ids, :3] = applied
            try:
                mujoco.mj_step(m, d, nstep=self.substeps if accelerated else 1)
            except mujoco.FatalError as error:
                self.physics_error = str(error)
                break
            if self.scheduled_push or self.push_active[i]:
                impulse += np.sum(applied, axis=0)*(DT if accelerated else m.opt.timestep)
            if precise and np.any(d.warning.number):
                break
            if precise or accelerated or i == end-1:
                loads, sample_peak, sample_depth, sample_tray, bad = self.contacts()
                min_load = np.minimum(min_load, loads)
                peak, depth = max(peak, sample_peak), max(depth, sample_depth)
                tray, forbidden = max(tray, sample_tray), max(forbidden, bad)
                if self.young is not None:
                    local_strain, local_min, _ = tetra_metrics(self.vertices, self.elements, self.rest_inverse)
                    strain = max(strain, local_strain)
                    min_volume = min(min_volume, local_min)
        self.step_count += 1
        time = self.step_count*DT
        numerical_ok = (self.physics_error is None and not np.any(d.warning.number)
                        and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        center = self.center.copy() if numerical_ok else self.previous_center.copy()
        self.center_velocity = (center-self.previous_center)/DT
        self.previous_center = center
        self.last_load = loads
        self.last_strain = strain
        alive = numerical_ok and center[2] > CENTER[2]-.10 and min_volume > .05
        lifted = center[2] >= CENTER[2]+.035
        released = time >= 4.6
        paired = min_load[0] > .02 and np.any(min_load[1:] > .02)
        quality = (strain <= MAX_STRAIN and depth <= MAX_PENETRATION
                   and peak <= MAX_FORCE and forbidden < .02 and tray < 1e-5)
        valid = alive and lifted and released and paired and quality
        self.hold = self.hold+DT if valid else 0.
        self.best = max(self.best, self.hold)
        gap = np.min(np.linalg.norm(d.geom_xpos[self.tip_geoms] - center, axis=1)) if numerical_ok else 1.
        altitude = np.clip((center[2]-CENTER[2])/LIFT_M, -1., 1.)
        reward = (.4*np.exp(-38*gap) + .25*np.tanh(loads[0]*4)
                  + .25*np.tanh(max(loads[1:])*4) + float(released)*(.8*altitude+1.4*valid)
                  - .3*np.clip(forbidden, 0, 2.) - 2*max(0., strain-.18)
                  - 250*max(0., depth-.002) - 3*float(not alive))
        return dict(time=time, center=center, loads=np.where(np.isfinite(min_load), min_load, 0.),
                    peak_force_n=peak, depth_m=depth, impulse_ns=impulse,
                    tray_force_n=tray, forbidden_force_n=forbidden, strain=strain, min_volume=min_volume,
                    alive=bool(alive), numerical_ok=bool(numerical_ok), valid=bool(valid), lifted=bool(lifted),
                    hold_sec=self.hold, best_hold_sec=self.best, reward=float(reward))
