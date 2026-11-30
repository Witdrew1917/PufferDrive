"""Closed-loop nuPlan / interPlan evaluation of PufferDrive policies by co-simulation (see docs/nuplan_eval.md)."""

import warnings

# pufferl.py runs filterwarnings("error", RuntimeWarning) at import. Leaked into the devkit process it fails every
# simulation on benign numpy warnings (e.g. nuplan_map/utils.py NaN->int cast). Import it once here under
# catch_warnings, which restores the filters; later imports are cached no-ops.
with warnings.catch_warnings():
    import pufferlib.pufferl  # noqa: F401

from pufferlib.ocean.cosim.nuplan.devkit_compat import patch_lqr_tracker  # noqa: E402

patch_lqr_tracker()
