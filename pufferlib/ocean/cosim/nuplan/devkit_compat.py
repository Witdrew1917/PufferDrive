"""nuplan-devkit fixes for numpy >= 2 (the devkit pins numpy 1.23), applied on import of this package.

LQRTracker (two_stage_controller) does float() on its size-1 LQR solution, which numpy 2 rejects for 1-d arrays;
the solution is returned as a scalar instead (same values, so the controller's behaviour is unchanged).
"""

import functools

import numpy as np


def patch_lqr_tracker() -> bool:
    if int(np.__version__.split(".")[0]) < 2:
        return False
    try:
        from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    except ImportError:
        return False
    solve = LQRTracker._solve_one_step_lqr
    if getattr(solve, "_pufferdrive_numpy2", False):
        return True

    @functools.wraps(solve)
    def solve_scalar(*args, **kwargs):
        result = solve(*args, **kwargs)
        return result.reshape(())[()] if isinstance(result, np.ndarray) and result.size == 1 else result

    solve_scalar._pufferdrive_numpy2 = True
    LQRTracker._solve_one_step_lqr = staticmethod(solve_scalar)
    return True
