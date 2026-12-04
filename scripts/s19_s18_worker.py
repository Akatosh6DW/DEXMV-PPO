"""Apply the frozen S19 ball timing map before the original S18 feedback."""

import numpy as np

import s18_physics as physics
from s17_ball import DT, STAGES_SEC, fraction, smooth


class MappedWorld(physics.World):
    def __init__(self, name, mappings):
        super().__init__(name)
        self.mapping = mappings['soft' if self.soft else 'rigid']
        lag = self.mapping[3]
        if lag:
            times = (np.arange(len(self.sim.approach))+1)*self.sim.model.opt.timestep
            self.sim.approach = smooth(fraction(times, STAGES_SEC[0], STAGES_SEC[2]+lag))

    def prefix(self, candidate, seed, precise):
        if not any(self.mapping):
            return super().prefix(candidate, seed, precise)
        delay, thumb_offset, opposing_offset, _ = self.mapping
        sim = self.sim
        sim.external_schedule.fill(0.)
        sim.scheduled_push = True
        sim.reset(seed, jitter=.002, preload=self.preload)
        group = self.preload + np.where(self.thumb, candidate[0]+thumb_offset, candidate[1]+opposing_offset)
        self.endpoint = np.clip(self.plan.ctrl_touch+group*self.inward, sim.low, sim.high)
        self.rows = []
        for _ in range(physics.START):
            times = (sim.step_count+1)*DT-np.where(self.thumb, delay, 0.)
            amount = smooth(fraction(times, STAGES_SEC[2], STAGES_SEC[3]))
            row = sim.step(sim.initial_ctrl+amount*(self.endpoint-sim.initial_ctrl), precise=precise)
            self.rows.append(row)
            if not row['alive']:
                break
        self.anchor = sim.center.copy()
        self.axes = physics.actuator_axes(sim.model, sim.data, sim.dofids, self.pad_ids, self.inward, self.thumb)
        self.seed = seed


def main():
    original_reader = physics.read_message

    def read_config(stream):
        config = original_reader(stream)
        if set(config['mappings']) != {'soft', 'rigid'} or any(
                len(values) != 4 or not np.isfinite(values).all() for values in config['mappings'].values()):
            raise ValueError('Invalid mapping for the two registered S18 materials')
        physics.World = lambda name: MappedWorld(name, config['mappings'])
        physics.read_message = original_reader
        return config

    physics.read_message = read_config
    physics.worker()


if __name__ == '__main__':
    main()
