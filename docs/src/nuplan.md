# nuPlan closed-loop evaluation

Closed-loop evaluation of a PufferDrive checkpoint on nuPlan: PDM's **Val14** (CLS-NR + CLS-R) and
**interPlan** (`interplan10`: the 80 paper scenarios; `interplan_all`: all 335 `benchmark_scenarios`).

nuplan-devkit runs the simulation, moves the ego with its official **`two_stage_controller`** (LQR tracker +
kinematic bicycle) and computes the official metrics. PufferDrive is only the planner:
`PufferDrivePlanner` (`pufferlib/ocean/cosim/nuplan/planner.py`) is a regular nuPlan `AbstractPlanner`. It
plans each 0.1 s tick in a one-env PufferDrive "shadow" env built on the scenario's map:

1. **Re-sync.** The shadow ego is set to nuPlan's ego state (pose, velocity, plus acceleration and steering for
   the `classic` / `jerk` dynamics). The nearest nuPlan agents (`num_partner_slots`, default 31) are written into
   static partner slots, and the observation of that state is computed.
2. **Rollout.** The policy runs `rollout_steps` steps (default 10 = 1 s, the LQR tracking horizon). Partners are
   frozen during the rollout. The env is snapshotted after step 1 and restored after the rollout.
3. **LSTM.** The recurrent state is zeroed once per scenario. It then carries over from rollout step 1 of each
   tick (one LSTM step per 0.1 s of real observations, as in training); steps 2.. run on a copy.
4. **Trajectory.** The planner returns [current ego, rollout poses at 0.1 s, constant velocity / yaw-rate tail to
   8 s] as an `InterpolatedTrajectory`, which nuPlan's LQR tracks.

The C hooks behind this are in `pufferlib/ocean/drive/drive_cosim.h` (`Drive.cosim_*` in `drive.py`).

## Setup

1. **One Python env with PufferDrive and the nuplan-devkit requirements** (devkit `requirements.txt`; `hydra-core`,
   `geopandas`, …). Build PufferDrive in it: `python setup.py build_c --inplace`.
2. **Source checkouts.** The runner puts these on `PYTHONPATH`. The defaults are `~/Repositories/<name>`; override
   them with `NUPLAN_DEVKIT_ROOT`, `INTERPLAN_ROOT` and `TUPLAN_GARAGE_ROOT`:
   [nuplan-devkit](https://github.com/motional/nuplan-devkit) v1.2,
   [interPlan](https://github.com/mh0797/interPlan) (interPlan suites) and
   [tuplan_garage](https://github.com/autonomousvision/tuplan_garage) (Val14 split, PDM route correction).
   `pufferlib/ocean/cosim/nuplan/py310_compat/sitecustomize.py` makes interPlan's `collections.Generator` import
   and nuBoard's `np.bool8` work on newer Python / numpy.
   The apptainer image (`scripts/apptainer/pufferdrive_cuda12.2.def`) already has the three checkouts at
   `/nuplan`, `/interPlan`, `/tuplan` and their dependencies. `scripts/clusters/_hal_interactive.sh`
   binds the data, maps and output dirs and sets the variables below.
   Importing the planner package also patches the devkit's `LQRTracker` for numpy >= 2: the size-1 LQR solution is
   returned as a scalar, with unchanged values (`devkit_compat.py`).
3. **Environment variables.**

   ```
   export NUPLAN_DATA_ROOT=/data/nuplan      # nuplan-v1.1/splits/<split>/<log>.db
   export NUPLAN_MAPS_ROOT=/data/nuplan/maps # nuplan-maps-v1.0.json + <city>/
   export NUPLAN_EXP_ROOT=/data/nuplan/exp   # outputs + runtime-built scenario cache
   ```

## Data

Download the nuPlan maps and the v1.1 DBs from [nuplan](https://www.nuscenes.org/nuplan) after accepting the
license. Sensor blobs are not needed.

| Suite | Split | Goal (`goal_source`) |
|---|---|---|
| `interplan10`, `interplan_all` | test | `mission_goal` |
| `val14` | val | `route_end` |

If the DBs aren't in `$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/<split>`, pass `--split-dir <dir with the .db files>`.
No offline conversion is needed: each scenario's map is built from the devkit map API at runtime and cached in
`$NUPLAN_EXP_ROOT/pufferdrive_scenario_cache`.

## Running

```
python scripts/eval_nuplan.py --suite val14 --checkpoint path/to/model.pt \
    [--config-ini my_run.ini] [--override env.dynamics_model=jerk ...]
python scripts/eval_nuplan.py --suite val14 --challenge closed_loop_nonreactive_agents_pufferdrive ...
python scripts/eval_nuplan.py ... --limit 2 --dry-run                          # print commands only
python scripts/eval_nuplan.py ... -- planner.pufferdrive_planner.rollout_steps=20  # hydra overrides
```

- **The checkpoint's config.** Checkpoints don't store the training config. The planner layers several configs
  (`pufferlib/ocean/cosim/nuplan/config.py`):
  1. `pufferlib/config/ocean/drive.ini`,
  2. `--config-ini` (any `[env]` / `[policy]` / `[rnn]` / `[base]` sections of the training run),
  3. `nuplan_eval.ini` (observation noise and goal dropout off),
  4. `--override section.key=value`.

  It then forces the co-sim contract: SDC-only control, static partners, no termination, collision/offroad
  ignored, `goal_behavior` generate-new (goal-stop with `goal_visible_mode = 2`), one map, and
  episode length = scenario length + rollout + margin. The training `dt` must equal nuPlan's 0.1 s.
- Omitting `--checkpoint` runs random weights, which is useful as a wiring test. `--rollout-steps`, `--device`,
  `--map-radius` and `--num-partner-slots` map to the planner config
  (`pufferlib/ocean/cosim/nuplan/hydra_config/planner/pufferdrive_planner.yaml`).
- `--worker ray_distributed` parallelises scenarios. The planner keeps one shadow env per process.

Outputs go to `$NUPLAN_EXP_ROOT/pufferdrive_eval/<suite>/<timestamp>/<challenge>/` (devkit metrics, aggregator
parquet, `runner_report.parquet`), plus a `summary.json` with the final score row and failed scenarios.
**The runner exits 1 if any scenario failed**, because the devkit leaves failed scenarios out of the score rather
than scoring them 0.

View a finished run in nuBoard (only the maps are needed):
`python scripts/eval_nuplan.py --nuboard <out-dir> [--port 5006] [--split-dir <dir with the .db files>]`.
The run directory can be copied to another machine, e.g. your laptop. The logs store the cluster's map and DB paths,
so `--nuboard` replaces them with `$NUPLAN_MAPS_ROOT` and any `.db` files it finds locally (`--split-dir`, or all of
`$NUPLAN_DATA_ROOT/nuplan-v1.1/splits/*`). A log without a local `.db` is still played back, but nuBoard can't show
its expert trajectory, mission goal, route or traffic lights (`pufferlib/ocean/cosim/nuplan/nuboard.py`).

## Deviations and approximations

- **No traffic lights** in PufferDrive, so red-light compliance is untrained and unobserved.
- **Partners are frozen during the rollout.** They are refreshed from nuPlan every tick, with no prediction.
  The default 1 s rollout keeps this short.
- **Simplified map.** The map is a disk around the ego (default radius 200 m, shrunk to fit 5000 road segments).
  Lane boundaries become broken road lines, the drivable-area outline becomes road edges, and there are no stop
  lines or speed bumps. Static objects are mirrored only when they stand on a lane.
- **Ego geometry.** PufferDrive's bicycle uses wheelbase = vehicle length. nuPlan's steering angle is converted
  through curvature when the ego is re-synced.
- `metric_summary_callback` (PDF histograms) is disabled; `summary.json` replaces it.
