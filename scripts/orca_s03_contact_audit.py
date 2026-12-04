"""Single-decode contact audit for the opt-in S03 CPU replay."""

import numpy as np

from orca_contact_forces import normal_loads
from orca_suite_env import AuditedPhysics


class SingleDecodeContactAudit(AuditedPhysics):
    def __init__(self, existing):
        super().__init__(existing.model, existing.membership, existing.cone, existing.substeps,
                         existing.forbidden, existing.audit_enabled)
        self.hand_geoms = self.model.geom_contype == 1
        self.forbidden_geoms = np.isin(np.arange(self.model.ngeom), self.forbidden)

    def sample_contacts(self, data):
        if not data.ncon:
            return
        contact = data.contact[:data.ncon]
        first, second = contact.geom.T
        cube_first = first == self.cube
        other = np.where(cube_first, second, first)
        touches = cube_first | (second == self.cube)
        dist = contact.dist
        hand = touches & self.hand_geoms[other]
        depth = float(np.max(np.where(hand, -dist, 0.), initial=0.))
        loads = normal_loads(contact.efc_address, data.efc_force, self.cone)
        forbidden = np.any(touches & (other >= 0) & self.forbidden_geoms[other] &
                           (dist <= 0) & (loads > 1e-5))
        belongs = self.membership[:, np.maximum(first, 0)] | self.membership[:, np.maximum(second, 0)]
        loads = np.where((first >= 0) & (second >= 0), loads, 0.)
        peak = np.max(np.sum(belongs * loads[None, :], axis=1), initial=0.)
        self.audit = np.maximum(self.audit, [depth, forbidden, peak]).astype(np.float32)
