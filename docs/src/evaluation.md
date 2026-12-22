# Evaluations and benchmarks

Driving is a safety-critical multi-agent application, making careful evaluation and risk assessment essential. Mistakes in the real world are costly, so simulations are used to catch errors before deployment. To support rapid iteration, evaluations should ideally run efficiently. This is why we also paid attention to optimizing the speed of the evaluations. This page contains an overview of the available benchmarks and evals.

## Sanity maps 🐛

Quickly test the training on curated, lightweight scenarios without downloading the full dataset. Each sanity map tests a specific behavior.

```bash
puffer sanity puffer_drive --wandb --wandb-name sanity-demo --sanity-maps forward_goal_in_front s_curve
```

Or run them all at once:

```bash
puffer sanity puffer_drive --wandb --wandb-name sanity-all
```

- Tip: turn learning-rate annealing off for these short runs (`--train.anneal_lr False`) to keep the sanity checks from decaying the optimizer mid-run.

Available maps:

- `forward_goal_in_front`: Straight approach to a goal in view.
- `reverse_goal_behind`: Backward start with a behind-the-ego goal.
- `two_agent_forward_goal_in_front`: Two agents advancing to forward goals.
- `two_agent_reverse_goal_behind`: Two agents reversing to rear goals.
- `simple_turn`: Single, gentle turn to a nearby goal.
- `s_curve`: S-shaped path with alternating curvature.
- `u_turn`: U-shaped turn to a goal behind the start.
- `one_or_two_point_turn`: Tight turn requiring a small reversal.
- `three_or_four_point_turn`: Even tighter turn needing multiple reversals.
- `goal_out_of_sight`: Goal starts without direct path; needs some planning.

![Sanity map gallery placeholder](images/maps_screenshot.png)

## Distributional realism benchmark 📊

We provide a PufferDrive implementation of the Waymo Open Sim Agents Challenge (WOSAC) for fast, easy evaluation of how well your trained agent matches distributional properties of human behavior.

The `[eval]` section in `drive.ini` controls `wosac_realism_eval`, and training will automatically run this eval periodically (see `eval_interval` in `drive.ini`) and log results to W&B. To run it once against a saved checkpoint without a full training loop, use the standalone `WOSACEvaluator` directly, e.g. via `scripts/analyze/analyze_wosac.py` (set `LOAD_MODEL_PATH`/`SCALING_CHECKPOINTS_PATH` at the top of the script).

See [the WOSAC benchmark page](wosac.md) for the metric pipeline and all the details.

## Human-compatibility benchmark 🤝

You may be interested in how compatible your agent is with human partners. For this purpose, we support an eval where your policy only controls the self-driving car (SDC). The rest of the agents in the scene are stepped using the logs. While it is not a perfect eval since the human partners here are static, it will still give you a sense of how closely aligned your agent's behavior is to how people drive.

The `[eval]` section controls `human_replay_eval`, and training will automatically run this eval periodically and log results to W&B (see `eval_interval` in `drive.ini`). During this evaluation the self-driving car (SDC) is controlled by your policy while other agents replay log trajectories. To run it once against a saved checkpoint outside of training, use `scripts/analyze/analyze_single_cpt.py`, which drives the same `Evaluator`/`CheckpointEvaluator` logic for a single checkpoint in both self-play and human-replay modes with video rendering (set `CPT_PATH` at the top of the script).

> **Note:** `puffer eval puffer_drive` only runs the self-play render loop (useful for visually inspecting a policy, including targeting a specific scenario via `--eval.render-select-mode scenario_id --eval.render-target-scenario-id <id>`). It does not dispatch WOSAC or human-replay evaluation; use the periodic training eval or the scripts above for those.
