# Waymo Open Sim Agent Challenge (WOSAC) benchmark

We provide a re-implementation of the [Waymo Open Sim Agent Challenge (WOSAC)](https://waymo.com/research/the-waymo-open-sim-agents-challenge/), which measures _distributional realism_ of simulated trajectories compared to logged human trajectories. Our version preserves the original logic and metric weighting but uses PyTorch on GPU for the metrics computation, unlike the original TensorFlow CPU implementation. The exact speedup depends on the setup and hardware, but in practice this leads to a substantial speedup (around 30–100×). Evaluating 100 scenarios (32 rollouts + metrics computation) currently completes in under a minute.

Besides speed benefits, the code is also simplified to make it easier to understand and extend.

> **Note:** In PufferDrive, agents are conditioned on a "goal" represented as a single (x, y) position, reflecting that drivers typically have a high-level destination in mind. Evaluating whether an agent matches human distributional properties can be decomposed into: (1) inferring a person's intended direction from context (1 second in WOSAC) and (2) navigating toward that goal in a human-like manner. We focus on the second component, though the evaluation could be adapted to include behavior prediction as in the original WOSAC.

![WOSAC implementation in PufferDrive](images/wosac_implementation_pufferdrive.png)

_Illustration of WOSAC implementation in PufferDrive (RHS) vs. the original challenge (LHS)._


## Usage

### Running a single evaluation from a checkpoint

The `[eval]` section in `drive.ini` contains all relevant configurations. `wosac_realism_eval` is run automatically as part of training's periodic evaluation (see `eval_interval` in `drive.ini`) and logged to W&B. To run the WOSAC eval once against a saved checkpoint without a full training loop, use the standalone `WOSACEvaluator` directly via `scripts/analyze/analyze_wosac.py` (set `LOAD_MODEL_PATH`/`SCALING_CHECKPOINTS_PATH` at the top of the script):

```bash
python scripts/analyze/analyze_wosac.py
```

> **Note:** `puffer eval puffer_drive` only runs the self-play render loop and does not dispatch the WOSAC evaluator; use training's periodic eval or the script above instead.

The default configs aim to emulate the WOSAC settings as closely as possible, but you can adjust them:

```ini
[eval]
map_dir = "resources/drive/binaries/validation" # Dataset to use
num_maps = 100  # Number of maps to run evaluation on. (It will always be the first num_maps maps of the map_dir)
wosac_num_rollouts = 32      # Number of policy rollouts per scene
wosac_init_steps = 10        # When to start the simulation
wosac_control_mode = "control_wosac"  # Control the tracks to predict
wosac_init_mode = "create_all_valid"  # Initialize from the tracks to predict
wosac_goal_behavior = 2      # Stop when reaching the goal
wosac_goal_radius = 2.0      # Can shrink goal radius for WOSAC evaluation
```

### Log evals to W&B during training

During experimentation, logging key metrics directly to W&B avoids a post-training step. Evaluations can be enabled during training, with results logged under a separate `eval/` section. The main configuration options:

```ini
[train]
checkpoint_interval = 500    # Set equal to eval_interval to use the latest checkpoint

[eval]
eval_interval = 500          # Run eval every N epochs
map_dir = "resources/drive/binaries/training"  # Dataset to use
num_maps = 20 # Number of maps to run evaluation on. (It will always be the first num_maps maps of the map_dir)
```

## Baselines

We provide baselines on a small curated dataset from the WOMD validation set with perfect ground-truth (no collisions or off-road events from labeling mistakes).

| Method | Realism meta-score | Kinematic metrics | Interactive metrics | Map-based metrics | minADE | ADE |
|--------|-------------------|-------------------|---------------------|-------------------|--------|------|
| Ground-truth (UB) | 0.8179 | 0.6070 | 0.9590 | 0.8722 | 0 | 0 |
| Self-play RL agent | 0.6750 | 0.2798 | 0.7966 | 0.7811 | 10.8057 | 11.4108 |
| [SMART-tiny-CLSFT](https://arxiv.org/abs/2412.05334) | 0.7818 | 0.5200 | 0.8914 | 0.8378 | 1.1236 | 3.1231 |
| Random | 0.4459 | 0.0506 | 0.7843 | 0.4704 | 23.5936 | 25.0097 |

*Table: WOSAC baselines in PufferDrive on 229 selected clean held-out validation scenarios.*

- **Random agent:** Following the [WOSAC 2023 paper](https://arxiv.org/abs/2305.12032), the random agent samples future trajectories by independently sampling (x, y, θ) at each timestep from a Gaussian distribution in the AV coordinate frame `(mu=1.0, sigma=0.1)`, producing uncorrelated random motion over the horizon of 80 steps.
- **Goal-conditioned self-play RL agent**: An agent trained through self-play RL to reach the end point points ("goals") without colliding or going off-road. Baseline can be reproduced using the default settings in the `drive.ini` file with the Waymo dataset. We also open-source the weights of this policy, see `pufferlib/resources/drive/puffer_drive_weights` `.bin` and `.pt`.


> ✏️ Download the dataset from [Hugging Face](https://huggingface.co/datasets/daphne-cornelisse/pufferdrive_wosac_val_clean) to reproduce these results or benchmark your policy.

## Evaluating trajectories

In this section, we describe how we evaluated [SMART-tiny-CLSFT](https://arxiv.org/abs/2412.05334) in PufferDrive and how you can use this to evaluate your own agent trajectories.

**High-level idea**

The WOSAC evaluation pipeline takes as input simulated trajectories (`sim_trajectories`) and ground-truth trajectories, computes summary statistics, and outputs scores based on these statistics ([entry point to code here](https://github.com/Emerge-Lab/PufferDrive/blob/b6ed82f80df3d58c98e72999c4ebe99b2d7515b6/pufferlib/pufferl.py#L1049-L1073)). If you already have simulated trajectories saved as a `.pkl` file—generated from the same dataset—you can directly use them to compute WOSAC scores.

**Command**

```bash
python pufferlib/ocean/benchmark/evaluate_imported_trajectories.py --simulated-file my_rollouts.pkl
```

**Instructions**

* Rollouts must be generated using the same dataset specified in the config file under `[eval] map_dir`. The corresponding scenario IDs can be found in the `.json` files (the `scenario_id` field).
* If you have a predefined list of `scenario_id`s, you can pass them to your dataloader to run inference only on those scenarios.
* Save the inference outputs in a dictionary with the following fields:

```bash
x        : (num_agents, num_rollouts, 81)
y        : (num_agents, num_rollouts, 81)
z        : (num_agents, num_rollouts, 81)
heading  : (num_agents, num_rollouts, 81)
id       : (num_agents, num_rollouts, 81)
```

* Recompile the code with `MAX_AGENTS=256` set in `drive.h`.
* Finally, run:
  `python pufferlib/ocean/benchmark/evaluate_imported_trajectories.py --simulated-file my_rollouts.pkl`

**Large exports**

For large splits, `--simulated-file` also accepts a directory of `.npz` chunks (as written by the CAT-K `pufferdrive_export` script). Each chunk holds `x`, `y`, `z`, `heading` of shape `(n, num_rollouts, 81)` plus `id` and `scenario_id` of shape `(n,)`, with every scenario contained in a single chunk; `dones` is assumed all False. Chunks are read one at a time and only the evaluated agents are kept in memory.

## Unicycle kinematic-feasibility diagnostic (optional)

Policies are typically trained with `env.dynamics_model = "delta_local"`, where each action is applied directly as a state delta `(dx, dy, dtheta)` — the simulator does not enforce that this delta is reachable by a vehicle with bounded forward speed and yaw rate over one fixed timestep. `WOSACEvaluator` can optionally report, for every consecutive pair of states in a `delta_local` policy's own simulated trajectory, how far that transition is from the closest state a unicycle-constrained vehicle (bounded `v`, `omega`) could reach in one fixed step. This is purely a diagnostic — it is **not** included in `realism_meta_score`, following the same precedent as `ade`/`min_ade`.

This is implemented in `pufferlib/ocean/benchmark/unicycle_feasibility.py` and solves a small one-step optimal-control problem (horizon = 1) with [acados](https://docs.acados.org/) via `acados_template`, which requires a real acados C-toolchain build (`ACADOS_SOURCE_DIR` + `pip install acados_template`) — not a plain `pip install`. It is off by default and scoped for small, pilot-scale runs: it solves one acados NLP per (agent, rollout, step) transition in a plain Python loop (no batching across problems), so it is not expected to be fast at full WOSAC-batch scale.

Enable it via the `[eval]` config:

```ini
[eval]
wosac_unicycle_feasibility_check = True  # requires acados + acados_template
wosac_unicycle_dt = 0.1       # must match the simulation step
wosac_unicycle_v_max = 10.0   # forward speed bound (m/s)
wosac_unicycle_omega_max = 20.0  # yaw rate bound (rad/s)
```

or per-run via `scripts/analyze/analyze_batched_wosac.py` batch-description overrides, e.g.
`--eval.wosac-unicycle-feasibility-check=True`. See
`scripts/analyze/batch_descriptions/unicycle_feasibility_pilot.txt` for a small pilot example.
When enabled, the per-agent results gain two extra diagnostic columns:
`unicycle_residual_mean` and `unicycle_residual_max`.

## Useful links

- [WOSAC challenge and leaderboard](https://waymo.com/open/challenges/2025/sim-agents/)
- [Sim agent challenge tutorial](https://github.com/waymo-research/waymo-open-dataset/blob/master/tutorial/tutorial_sim_agents.ipynb)
- [Reference paper introducing WOSAC](https://arxiv.org/pdf/2305.12032)
- [Metrics entry point](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/metrics.py)
- [Log-likelihood estimators](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/estimators.py)
- [Configurations proto file](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/protos/sim_agents_metrics.proto#L51)
- [Default sim agent challenge configs](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/challenge_2025_sim_agents_config.textproto)
