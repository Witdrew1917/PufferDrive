r"""Evaluate the base SMART (CAT-K) model with PufferDrive's WOSAC evaluator.

SMART is run natively (closed-loop ``SMARTDecoder.inference`` on the catk cached scenario, 11-step logged
history, 2 Hz tokens decoded to 10 Hz, catk validation sampling ``topk_prob`` / k=5 / temp=1) instead of
being stepped through the simulator. To stay consistent with the policies evaluated by
``analyze_batched_wosac.py`` the same WOSAC env config and ``WOSACEvaluator`` (batching, ground truth, metrics)
are used, and every SMART scene is initialised like the simulator initialises it:

* Agent set: PufferDrive creates the SDC plus at most MAX_AGENTS-1 objects valid at ``init_steps`` and, in
  ``control_wosac``, controls every vehicle / pedestrian / cyclist among them. The catk scenario is reduced
  to exactly these controlled agents (matched by Waymo object id) before tokenisation, so SMART neither sees
  nor interacts with agents that the simulator dropped.
* Time window: rollouts start from the logged state at ``init_steps`` (=10, SMART's current step) and are
  scored on the same 81 steps (t=10..90) in the same (un-shifted) map frame as the simulator rollouts.

Scenes for which the catk scenario or a controlled agent is missing are excluded from the results
(``--missing drop``, default) or kept with the missing agents replaying their logs (``--missing log``).
Static, non-controlled sim objects (Waymo OTHER/UNSET types) are not part of the SMART scene.
SMART is not goal-conditioned, unlike the PufferDrive policies.

Usage:
    python scripts/analyze/analyze_smart_wosac.py --ckpt smart.ckpt --catk-dir /scratch/cache/SMART/validation \
        --dataset-root resources/drive/binaries
    # explicit puffer <-> catk mapping (e.g. mapping.csv written by scripts/build_smart_labels.py --map-dirs),
    # save rollouts:
    python scripts/analyze/analyze_smart_wosac.py ... --mapping map.csv --save-rollouts results/smart_rollouts
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator
from pufferlib.pufferl import load_config, load_env


try:
    from scripts.analyze import analyze_batched_wosac as batched
except ImportError:  # run as a script: scripts/analyze is on sys.path
    import analyze_batched_wosac as batched


SMART_CURRENT_STEP = 10  # num_historical_steps - 1
OUTPUT_CSV = "results/smart_wosac.csv"
GROUP_METRICS = {
    "kinematic_metrics": [
        "likelihood_linear_speed",
        "likelihood_linear_acceleration",
        "likelihood_angular_speed",
        "likelihood_angular_acceleration",
    ],
    "interactive_metrics": [
        "likelihood_collision_indication",
        "likelihood_distance_to_nearest_object",
        "likelihood_time_to_collision",
    ],
    "map_based_metrics": ["likelihood_distance_to_road_edge", "likelihood_offroad_indication"],
}
_AGENT_KEYS = ("valid_mask", "role", "id", "type", "position", "heading", "velocity", "shape")


def subset_agents(scenario: dict, keep: torch.Tensor) -> dict:
    """Copy of a catk scenario restricted to the agents in boolean mask ``keep``."""
    out = {k: v for k, v in scenario.items() if k != "agent"}
    agent = dict(scenario["agent"])
    for k in _AGENT_KEYS:
        agent[k] = agent[k][keep].clone()
    agent["num_nodes"] = int(keep.sum())
    out["agent"] = agent
    return out


def match_scene(scenario: dict, sim_ids) -> tuple[dict | None, list[int]]:
    """Reduce ``scenario`` to the simulator's controlled agents. Returns (scene or None, missing ids)."""
    catk_ids = scenario["agent"]["id"].tolist()
    present = set(catk_ids) & {int(i) for i in sim_ids}
    missing = [int(i) for i in sim_ids if int(i) not in present]
    if not present:
        return None, missing
    keep = torch.tensor([i in present for i in catk_ids])
    return subset_agents(scenario, keep), missing


@torch.no_grad()
def smart_rollouts(model, scenes: list[dict], num_rollouts: int, sampling, device) -> list[dict]:
    """Closed-loop SMART rollouts (as in catk's validation_step). Per scene: {object id: (xy [R,80,2], head [R,80])}."""
    from torch_geometric.data import Batch, HeteroData

    batch = Batch.from_data_list([HeteroData(s) for s in scenes]).to(device)
    tokenized_map, tokenized_agent = model.token_processor(batch)
    map_feature = model.encoder.map_encoder(tokenized_map)
    trajs, heads = [], []
    for _ in range(num_rollouts):
        pred = model.encoder.agent_encoder.inference(tokenized_agent, map_feature, sampling)
        trajs.append(pred["pred_traj_10hz"])
        heads.append(pred["pred_head_10hz"])
    traj = torch.stack(trajs, 1).cpu().numpy()  # [n_agent, R, 80, 2]
    head = torch.stack(heads, 1).cpu().numpy()  # [n_agent, R, 80]
    ids = batch["agent"]["id"].cpu().numpy()
    ptr = batch["agent"].ptr.cpu().numpy()
    return [{int(ids[j]): (traj[j], head[j]) for j in range(ptr[i], ptr[i + 1])} for i in range(len(scenes))]


class SMARTWOSACEvaluator(WOSACEvaluator):
    """WOSACEvaluator whose simulated trajectories come from SMART instead of a simulator policy."""

    def __init__(
        self,
        config,
        model,
        catk_dir,
        mapping=None,
        sampling=None,
        smart_batch_size=4,
        missing="drop",
        save_rollouts=None,
    ):
        super().__init__(config)
        if self.init_steps != SMART_CURRENT_STEP:
            raise ValueError(f"SMART rollouts start at t={SMART_CURRENT_STEP}; got wosac_init_steps={self.init_steps}")
        self.model = model
        self.catk_dir = catk_dir
        self.mapping = mapping or {}
        self.sampling = sampling or SimpleNamespace(criterium="topk_prob", num_k=5, temp=1.0)
        self.smart_batch_size = smart_batch_size
        self.missing = missing
        self.save_rollouts = save_rollouts
        self.excluded = set()
        self.stats = defaultdict(int)
        self._batch_idx = 0

    def _load_scene(self, scenario_id):
        path = self.mapping.get(scenario_id) or os.path.join(self.catk_dir, f"{scenario_id}.pkl")
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def collect_simulated_trajectories(self, args, puffer_env, policy=None, actions=None):
        gt = puffer_env.get_ground_truth_trajectories()
        n, R, T = gt["x"].shape[0], self.num_rollouts, self.sim_steps
        # Default: log replay (only kept for agents SMART cannot simulate, see --missing).
        traj = {k: np.repeat(gt[k], R, axis=1).astype(np.float32) for k in ("x", "y", "heading")}
        traj["z"] = np.repeat(np.repeat(gt["z"][:, :, :1], T, axis=2), R, axis=1).astype(np.float32)
        traj["id"] = np.repeat(gt["id"][:, :, None], R, axis=1).repeat(T, axis=2).astype(np.int32)
        traj["dones"] = np.zeros((n, R, T), dtype=bool)

        sids, ids = gt["scenario_id"][:, 0], gt["id"][:, 0]
        rows = defaultdict(list)
        for row, sid in enumerate(sids):
            rows[str(sid)].append(row)

        pending = []  # (scenario_id, reduced scene)
        for sid, scene_rows in rows.items():
            self.stats["scenes"] += 1
            scenario = self._load_scene(sid)
            if scenario is None:
                self.stats["scenes_without_catk"] += 1
                self.excluded.add(sid)
                continue
            # The env may hold several copies of a scenario; they share one SMART scene.
            sim_ids = np.unique(ids[scene_rows])
            scene, missing = match_scene(scenario, sim_ids)
            self.stats["agents"] += len(sim_ids)
            self.stats["agents_missing_in_catk"] += len(missing)
            self.stats["catk_agents_removed"] += int(scenario["agent"]["num_nodes"]) - len(sim_ids) + len(missing)
            if missing and self.missing == "drop":
                self.excluded.add(sid)
            if scene is not None:
                pending.append((sid, scene))

        for start in range(0, len(pending), self.smart_batch_size):
            chunk = pending[start : start + self.smart_batch_size]
            print(f"\rSMART rollouts: scenes {start + len(chunk)}/{len(pending)}", end="", flush=True)
            outputs = smart_rollouts(self.model, [s for _, s in chunk], R, self.sampling, self.device)
            for (sid, _), out in zip(chunk, outputs):
                for row in rows[sid]:
                    agent = out.get(int(ids[row]))
                    if agent is None:
                        continue
                    xy, head = agent
                    # Step 0 is the logged state at init_steps (shared with the simulator), steps 1..80 are SMART's.
                    traj["x"][row, :, 1:] = xy[..., 0]
                    traj["y"][row, :, 1:] = xy[..., 1]
                    traj["heading"][row, :, 1:] = head
        print()

        if self.save_rollouts:
            os.makedirs(self.save_rollouts, exist_ok=True)
            path = os.path.join(self.save_rollouts, f"batch_{self._batch_idx:03d}.pkl")
            with open(path, "wb") as f:
                pickle.dump({**traj, "scenario_id": np.repeat(gt["scenario_id"][:, :, None], R, 1).repeat(T, 2)}, f)
        self._batch_idx += 1
        return traj

    def compute_metrics(
        self,
        ground_truth_trajectories,
        simulated_trajectories,
        agent_state,
        road_edge_polylines,
        aggregate_results=False,
    ):
        df = super().compute_metrics(
            ground_truth_trajectories, simulated_trajectories, agent_state, road_edge_polylines, False
        )
        df = df[~df.index.isin(self.excluded)].copy()
        # The base class stores batch means in the group columns; recompute them over the kept scenes.
        for group, columns in GROUP_METRICS.items():
            df[group] = df[columns].to_numpy().mean() if len(df) else np.nan
        if aggregate_results:
            out = df.mean().to_dict()
            out["total_num_agents"] = df["num_agents_per_scene"].sum()
            out["realism_score_std"] = df["realism_meta_score"].std()
            return out
        return df


def load_mapping(path, catk_dir):
    """``{puffer_scenario_id: catk pkl path}``; empty (identical ids in ``catk_dir``) without a mapping CSV."""
    from pufferlib.ocean.smart import distill

    return {} if path is None else distill.load_mapping(path, catk_dir)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="SMART (catk) Lightning checkpoint")
    parser.add_argument("--catk-dir", required=True, help="catk cached scenarios (<scenario_id>.pkl)")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("resources/drive/binaries"),
        help=f"PufferDrive dataset root; maps are read from <root>/{batched.WOSAC_MAP_DIR}",
    )
    parser.add_argument("--map-dir", default=None, help="Override the PufferDrive map dir")
    parser.add_argument(
        "--mapping",
        default=None,
        help="Mapping CSV, e.g. <labels>/mapping.csv from scripts/build_smart_labels.py "
        "(puffer_scenario_id + catk_path, or catk_scenario_id resolved in --catk-dir)",
    )
    parser.add_argument("--num-rollouts", type=int, default=batched.WOSAC_NUM_ROLLOUTS)
    parser.add_argument("--max-batches", type=int, default=batched.WOSAC_MAX_BATCHES)
    parser.add_argument("--target-scenarios", type=int, default=1000)
    parser.add_argument("--num-maps", type=int, default=None, help="Override the scenario pool size")
    parser.add_argument("--smart-batch-size", type=int, default=4, help="Scenes per SMART forward pass")
    parser.add_argument(
        "--criterium",
        default="topk_prob",
        choices=["topk_prob", "topk_prob_sampled_with_dist", "topk_dist_sampled_with_prob"],
    )
    parser.add_argument("--num-k", type=int, default=5)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument(
        "--missing",
        choices=["drop", "log"],
        default="drop",
        help="Scenes with simulator agents absent from catk: drop them, or let those agents replay logs",
    )
    parser.add_argument("--save-rollouts", default=None, help="Directory to pickle each batch's SMART rollouts")
    parser.add_argument("--output-csv", type=Path, default=Path(OUTPUT_CSV))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def make_config(args, base_config):
    config = batched.make_wosac_config(base_config, str(args.dataset_root))
    if args.map_dir is not None:
        config["env"]["map_dir"] = config["eval"]["map_dir"] = args.map_dir
    if args.num_maps is not None:
        config["env"]["num_maps"] = args.num_maps
    config["eval"].update(
        wosac_num_rollouts=args.num_rollouts,
        wosac_max_batches=args.max_batches,
        wosac_target_scenarios=args.target_scenarios,
    )
    config.setdefault("train", {})["device"] = args.device
    return config


def main(argv=None):
    from pufferlib.ocean.smart.distill import load_smart_teacher

    args = parse_args(argv)
    torch.manual_seed(args.seed)
    original_argv = sys.argv
    try:  # load_config parses sys.argv itself
        sys.argv = [sys.argv[0]]
        base_config = load_config(batched.ENV_NAME)
    finally:
        sys.argv = original_argv
    config = make_config(args, base_config)

    model = load_smart_teacher(args.ckpt, device=args.device)
    sampling = SimpleNamespace(criterium=args.criterium, num_k=args.num_k, temp=args.temp)
    env = load_env(batched.ENV_NAME, config)
    try:
        evaluator = SMARTWOSACEvaluator(
            config,
            model,
            args.catk_dir,
            load_mapping(args.mapping, args.catk_dir),
            sampling,
            args.smart_batch_size,
            args.missing,
            args.save_rollouts,
        )
        # Any non-None "policy" selects the policy branch; trajectories come from SMART.
        results = evaluator.evaluate(config, env, policy=model)
    finally:
        env.close()

    print("SMART scene statistics:", dict(evaluator.stats), f"excluded scenes: {len(evaluator.excluded)}")
    rows = []
    for scenario_id, row in results.iterrows():
        entry = {
            "model": "smart",
            "checkpoint": args.ckpt,
            "scenario_id": scenario_id,
            "criterium": args.criterium,
            "num_k": args.num_k,
            "temp": args.temp,
        }
        entry.update({m: float(row.get(m, float("nan"))) for m in batched.WOSAC_METRICS + ["ade", "min_ade"]})
        rows.append(entry)
    df = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"\nResults saved to {args.output_csv} ({len(df)} rows)")
    if not df.empty:
        print(
            df[
                [
                    "realism_meta_score",
                    "kinematic_metrics",
                    "interactive_metrics",
                    "map_based_metrics",
                    "ade",
                    "min_ade",
                ]
            ].agg(["mean", "sem"])
        )
    return df


if __name__ == "__main__":
    main()
