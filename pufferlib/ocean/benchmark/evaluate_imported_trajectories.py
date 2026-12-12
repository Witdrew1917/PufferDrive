import os
import sys
import glob
import json
import pickle
import numpy as np
import pandas as pd
import pufferlib.pufferl as pufferl
from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator


def align_trajectories(simulated, ground_truth):
    # Idea is to use the (scenario_id, id) pair to reindex simulated_trajectories in order to align it with GT
    gt_scenario_ids = ground_truth["scenario_id"][:, 0]
    sim_scenario_ids = simulated["scenario_id"][:, 0, 0]

    gt_ids = ground_truth["id"][:, 0]
    sim_ids = simulated["id"][:, 0, 0]

    lookup = {(s_id, a_id): idx for idx, (s_id, a_id) in enumerate(zip(sim_scenario_ids, sim_ids))}

    try:
        indices = [lookup[(s, i)] for (s, i) in zip(gt_scenario_ids, gt_ids)]
        indices = np.array(indices, dtype=int)
    except KeyError:
        print("An agent present in the GT is missing in your simulation")
        raise

    sim_traj = {k: v[indices] for k, v in simulated.items()}

    return sim_traj


class ChunkedTrajectories:
    """Simulated trajectories stored as a directory of .npz chunks, aligned to GT batches on demand.

    Each chunk holds x, y, z, heading [n, R, T], id [n] and scenario_id [n], with every scenario fully
    contained in one chunk. Only the id/scenario_id columns are read up front, so memory scales with
    the GT batch rather than with the size of the export. If a scenario appears in several chunks
    (e.g. padded duplicates across ranks), the first chunk in sorted order is used.
    """

    def __init__(self, chunk_dir):
        chunk_paths = sorted(glob.glob(os.path.join(chunk_dir, "*.npz")))
        if not chunk_paths:
            raise FileNotFoundError(f"No .npz chunks found in {chunk_dir}")
        if not glob.glob(os.path.join(chunk_dir, "rank*.json")):
            print("WARNING: no rank*.json completion marker found, the export may be incomplete.")

        self.chunk_paths = chunk_paths
        self.rows = {}  # (scenario_id, agent_id) -> (chunk index, row in chunk)
        seen = set()
        for i_chunk, path in enumerate(chunk_paths):
            with np.load(path) as chunk:
                sids, ids = chunk["scenario_id"], chunk["id"]
            new_scenarios = set(str(s) for s in np.unique(sids)) - seen
            for row, (s_id, a_id) in enumerate(zip(sids, ids)):
                if str(s_id) in new_scenarios:
                    self.rows[(str(s_id), int(a_id))] = (i_chunk, row)
            seen |= new_scenarios
        print(f"Indexed {len(seen)} scenarios, {len(self.rows)} agents in {len(chunk_paths)} chunks")

    def aligned(self, ground_truth):
        gt_ids = ground_truth["id"][:, 0]
        keys = [(str(s), int(a)) for s, a in zip(ground_truth["scenario_id"][:, 0], gt_ids)]
        missing = [k for k in keys if k not in self.rows]
        if missing:
            print(f"{len(missing)} agents present in the GT are missing in your simulation, e.g. {missing[:3]}")
            raise KeyError("An agent present in the GT is missing in your simulation")

        by_chunk = {}
        for dst, key in enumerate(keys):
            i_chunk, src = self.rows[key]
            by_chunk.setdefault(i_chunk, ([], []))
            by_chunk[i_chunk][0].append(src)
            by_chunk[i_chunk][1].append(dst)

        sim_traj = None
        for i_chunk, (src, dst) in sorted(by_chunk.items()):
            with np.load(self.chunk_paths[i_chunk]) as chunk:
                if sim_traj is None:
                    num_rollouts, num_steps = chunk["x"].shape[1:]
                    sim_traj = {
                        key: np.zeros((len(keys), num_rollouts, num_steps), dtype=np.float32)
                        for key in ("x", "y", "z", "heading")
                    }
                for key in ("x", "y", "z", "heading"):
                    sim_traj[key][dst] = chunk[key][src]

        sim_traj["id"] = gt_ids.astype(np.int32).reshape(-1, 1, 1)
        sim_traj["scenario_id"] = ground_truth["scenario_id"][:, 0].reshape(-1, 1, 1)
        sim_traj["dones"] = np.zeros(sim_traj["x"].shape, dtype=np.bool_)
        return sim_traj


class PickledTrajectories:
    """Simulated trajectories from a single pickle holding all agents."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.trajectories = pickle.load(f)

    def aligned(self, ground_truth):
        return align_trajectories(self.trajectories, ground_truth)


def check_alignment(simulated, ground_truth, tolerance=1e-4):
    # Check that initial positions match within a tolerance
    gt_x = ground_truth["x"][:, 0, 0]
    gt_y = ground_truth["y"][:, 0, 0]
    gt_z = ground_truth["z"][:, 0, 0]

    num_agents_gt = gt_x.shape[0]

    sim_x = simulated["x"][:num_agents_gt, 0, 0]
    sim_y = simulated["y"][:num_agents_gt, 0, 0]
    sim_z = simulated["z"][:num_agents_gt, 0, 0]

    diffs = np.maximum(np.maximum(np.abs(gt_x - sim_x), np.abs(gt_y - sim_y)), np.abs(gt_z - sim_z))

    if np.any(diffs > tolerance):
        print("Tolerance broken by this distance: ", np.max(diffs))
        return False
    return True


def evaluate_trajectories(simulated_trajectory_file, args):
    """
    Evaluates pre-computed simulated trajectories against live ground truth from the environment.

    Like the online WOSAC evaluation, scenarios are processed in batches of `eval.wosac_batch_size`
    scenes, resampled from the first `eval.wosac_scenario_pool_size` maps of `eval.map_dir` until
    `eval.wosac_target_scenarios` unique scenarios are covered or `eval.wosac_max_batches` is hit.
    """
    env_name = "puffer_drive"
    eval_cfg = args["eval"]
    args["env"]["map_dir"] = eval_cfg["map_dir"]
    dataset_name = args["env"]["map_dir"].rstrip("/").split("/")[-1]

    available_maps = len([f for f in os.listdir(args["env"]["map_dir"]) if f.endswith(".bin")])
    num_maps = min(eval_cfg["wosac_scenario_pool_size"], available_maps)
    num_target = min(eval_cfg["wosac_target_scenarios"], num_maps)
    max_batches = eval_cfg.get("wosac_max_batches", 100)

    print(f"Running WOSAC realism evaluation with {dataset_name} dataset ({available_maps} maps).")
    print(f"Scenario pool: {num_maps}, target unique scenarios: {num_target}, max batches: {max_batches}\n")

    backend = eval_cfg["backend"]
    assert backend == "PufferEnv", "WOSAC evaluation only supports PufferEnv backend."
    args["vec"] = dict(backend=backend, num_envs=1)

    args["env"]["init_mode"] = eval_cfg["wosac_init_mode"]
    args["env"]["control_mode"] = eval_cfg["wosac_control_mode"]
    args["env"]["init_steps"] = eval_cfg["wosac_init_steps"]
    args["env"]["goal_behavior"] = eval_cfg["wosac_goal_behavior"]
    args["env"]["goal_radius"] = eval_cfg["wosac_goal_radius"]
    args["env"]["num_agents"] = eval_cfg["wosac_batch_size"] * 10
    args["env"]["num_maps"] = num_maps

    print(f"Loading simulated trajectories from {simulated_trajectory_file}...")
    if os.path.isdir(simulated_trajectory_file):
        simulated = ChunkedTrajectories(simulated_trajectory_file)
    else:
        simulated = PickledTrajectories(simulated_trajectory_file)

    vecenv = pufferl.load_env(env_name, args)
    evaluator = WOSACEvaluator(args)

    covered = set()
    batch_results = []
    for batch_idx in range(max_batches):
        if batch_idx > 0:
            vecenv.driver_env.resample_maps()

        gt_trajectories = evaluator.collect_ground_truth_trajectories(vecenv)
        sim_trajectories = simulated.aligned(gt_trajectories)
        assert check_alignment(sim_trajectories, gt_trajectories), (
            "There might be an issue with the way you generated your data."
        )

        agent_state = vecenv.driver_env.get_global_agent_state()
        road_edge_polylines = vecenv.driver_env.get_road_edge_polylines()
        df_batch = evaluator.compute_metrics(
            gt_trajectories, sim_trajectories, agent_state, road_edge_polylines, aggregate_results=False
        )
        batch_results.append(df_batch)
        covered.update(str(s) for s in df_batch.index)
        print(
            f"Batch {batch_idx + 1}/{max_batches}: {len(df_batch)} scenarios, "
            f"coverage {len(covered)}/{num_target} ({100 * len(covered) / num_target:.1f}%)"
        )
        if len(covered) >= num_target:
            break
    vecenv.close()

    if len(covered) < num_target:
        print(f"WARNING: only {len(covered)}/{num_target} scenarios covered, increase --eval.wosac-max-batches")

    # Rollouts are fixed per scenario, so a scenario sampled twice must only count once.
    df = pd.concat(batch_results)
    df = df[~df.index.duplicated(keep="first")]

    if not eval_cfg["wosac_aggregate_results"]:
        return df

    results = df.mean().to_dict()
    results["total_num_agents"] = df["num_agents_per_scene"].sum()
    results["total_unique_scenarios"] = len(df)
    results["realism_score_std"] = df["realism_meta_score"].std()
    results = {k: v.item() if hasattr(v, "item") else v for k, v in results.items()}

    print("\n--- WOSAC METRICS START ---")
    print(json.dumps(results, indent=4))
    print("--- WOSAC METRICS END ---")
    return results


if __name__ == "__main__":
    simulated_file = None
    if "--simulated-file" in sys.argv:
        try:
            idx = sys.argv.index("--simulated-file")
            simulated_file = sys.argv[idx + 1]
            sys.argv.pop(idx)
            sys.argv.pop(idx)
        except (ValueError, IndexError):
            print("ERROR: --simulated-file argument found but no value was provided.")
            sys.exit(1)

    if simulated_file is None:
        print("ERROR: --simulated-file argument is required.")
        sys.exit(1)

    config = pufferl.load_config("puffer_drive")

    evaluate_trajectories(simulated_file, args=config)
