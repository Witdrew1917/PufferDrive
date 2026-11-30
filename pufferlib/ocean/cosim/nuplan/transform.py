"""nuPlan map frame <-> PufferDrive scenario frame.

nuPlan map coordinates are UTM-sized (~1e5..1e6 m), which float32 (PufferDrive's agent and
road storage) can't resolve below ~0.1 m. The generated scenario map - and therefore
the frame the Drive.cosim_* hooks speak - is the nuPlan frame translated so the ego's
initial position is the origin. Drive subtracts its own world_mean on top of that
internally; callers never see it.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LocalFrame:
    origin_x: float
    origin_y: float

    def to_local(self, x, y):
        return np.asarray(x, dtype=np.float64) - self.origin_x, np.asarray(y, dtype=np.float64) - self.origin_y

    def to_global(self, x, y):
        return np.asarray(x, dtype=np.float64) + self.origin_x, np.asarray(y, dtype=np.float64) + self.origin_y
