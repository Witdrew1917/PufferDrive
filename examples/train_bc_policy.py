"""
BC Policy training script with wandb sweep support.

Usage:
    python examples/train_bc_policy.py train                        # single run, default config
    python examples/train_bc_policy.py train --dynamics classic     # single run, classic dynamics
    python examples/train_bc_policy.py train --map-dir path/to/maps --num-maps 25000
    python examples/train_bc_policy.py --dynamics classic

    # Distil SMART: soft labels from scripts/build_smart_labels.py (delta_local only)
    python examples/train_bc_policy.py train --teacher-labels resources/drive/smart_labels/training \
        --teacher-val-labels resources/drive/smart_labels/validation --alpha 0.1 --tau 1.0

    # CAT-K closed-loop finetuning of a BC checkpoint (delta_local only)
    python examples/train_bc_policy.py finetune --ckpt models/anchors/bc_delta_local_1200maps_06r119vy.pt \
        --num-maps 1200 --lr 5e-5 --top-k 32

    # With periodic WOSAC realism evaluation during training
    python examples/train_bc_policy.py train --wosac-eval --wosac-eval-frequency 500
"""

import argparse
import os
import random
from types import SimpleNamespace
from typing import Union
import wandb
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, TensorDataset
from torch.distributions.categorical import Categorical
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium

from pufferlib.pufferl import load_config, load_env
from pufferlib.ocean.drive import binding
from pufferlib.ocean.torch import (
    BC_MODELS,
    BCMixerPolicy,
    BCPolicy,
    DX_VALUES,
    DY_VALUES,
    MAX_DX,
    MAX_DY,
    MAX_DYAW,
    YAW_VALUES,
)
from pufferlib.ocean.smart.utils import cal_polygon_contour, transform_to_global
from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

CHECKPOINT_PATH = "models/anchors"
os.makedirs(CHECKPOINT_PATH, exist_ok=True)
NUM_MAPS = 460000
MAP_DIR = "/spicy/training"

# Defined in drive.h
NUM_DX = binding.NUM_DX_BINS
NUM_DY = binding.NUM_DY_BINS
NUM_YAW = binding.NUM_YAW_BINS

DX_STEP = 2 * MAX_DX / (NUM_DX - 1)
DY_STEP = 2 * MAX_DY / (NUM_DY - 1)
YAW_STEP = 2 * MAX_DYAW / (NUM_YAW - 1)

HEAD_STEP_SIZES = {"dx": DX_STEP, "dy": DY_STEP, "dyaw": YAW_STEP}

# Kinematic constraints of the delta_local model (drive.h, not exported by binding)
A_LONG_MAX = 8.0
MAX_STEER = 0.7

# ---------------------------------------------------------------------------
# Multi-run config
# ---------------------------------------------------------------------------
NUM_MAPS_SWEEP = [67, 200, 1200, 12_000]  # 10 min, 30 min, 3 hr, 30 hr

TRAIN_DEFAULTS = {
    "learning_rate": 1e-4,
    "input_size": 128,
    "hidden_size": 512,
    "batch_size": 2048,
    "resample_every_n_epochs": 1,  # Resample after k full passes through the dataset
    "epochs": 5000,
    "num_maps": NUM_MAPS,
    "num_agents": 128,
    "eval_frequency": 100,  # Validation dataset
    "val_patience": 100,  # Stop if val loss doesn't improve for this many eval checks
    "weight_decay": 1e-4,
    "pct_start": 0.1,
    "div_factor": 10,
    "final_div_factor": 1e4,
}

# Scenario/rollout scale for periodic WOSAC checks during BC training. Deliberately much
# smaller/cheaper than pufferlib/config/ocean/drive.ini's wosac_* defaults, which target
# thorough standalone WOSAC evaluation runs rather than frequent in-the-loop checks.
WOSAC_FAST_DEFAULTS = {
    "wosac_map_dir": "/spicy/validation",
    "wosac_batch_size": 16,
    "wosac_target_scenarios": 16,
    "wosac_scenario_pool_size": 2000,
    "wosac_num_rollouts": 8,
    "wosac_init_steps": 10,
    "wosac_goal_behavior": 2,
    "wosac_goal_radius": 1.0,
    "wosac_control_mode": "control_wosac",
    "wosac_init_mode": "create_all_valid",
}

AnyBCPolicy = Union[BCPolicy, BCMixerPolicy]

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def seed_everything(seed: int):
    """Seed every RNG this script touches so identical configs produce identical runs.

    Note: driver_env's own map sampling (binding.shared / rand()) already defaults to a
    fixed seed and is deterministic run-to-run; this only needs to cover the Python/torch
    side (policy weight init, DataLoader shuffling, etc.).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def bc_model_spec(
    obs_dim, max_partner_objects, partner_features, max_road_objects, road_features, ego_dim, output_sizes
):
    """Env-like stand-in for the torch.py BC constructors, for anchors whose layout differs from the env's."""
    return SimpleNamespace(
        single_observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(obs_dim,)),
        single_action_space=gymnasium.spaces.MultiDiscrete(output_sizes),
        max_partner_objects=max_partner_objects,
        partner_features=partner_features,
        max_road_objects=max_road_objects,
        road_features=road_features,
        ego_features=ego_dim,
    )


def predict_actions(policy, obs, deterministic=True):
    """Integer actions [N] (single head) or [N, num_heads]; torch.py BC policies return float / per-head lists."""
    actions = policy(obs, deterministic=deterministic)
    return torch.stack(actions, dim=-1).long() if isinstance(actions, list) else actions.long()


def save_checkpoint(path: str, policy: AnyBCPolicy, metrics: dict):
    """Save model weights and performance metrics together.

    The checkpoint dict contains:
        "model_state_dict" : policy.state_dict()
        "metrics"          : {
            "num_maps"         : int,
            "val_accuracy"     : float,
            "train_accuracy"   : float,
            "train_loss"       : float,
            "val_loss"         : float,
        }

    Metrics are explicitly cast to plain Python scalars so the checkpoint
    is safe to load with weights_only=True (numpy scalars are not allowlisted
    by default in PyTorch >= 2.6).
    """
    clean_metrics = {k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()}
    checkpoint = {
        "model_state_dict": policy.state_dict(),
        "metrics": clean_metrics,
    }
    torch.save(checkpoint, path)


def load_bc_weights(policy, checkpoint_path: str, device: str = "cpu") -> dict:
    """Load BC checkpoint weights into policy (any module whose load_state_dict accepts BC keys), freeze it and
    return the checkpoint metrics. Supports the legacy (bare state_dict) and new ('model_state_dict') formats."""
    # weights_only=True is the safe default in PyTorch >= 2.6. Legacy checkpoints
    # may contain numpy scalars in the metrics dict, so we allowlist that type.
    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
        raw = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if isinstance(raw, dict) and "model_state_dict" in raw:
        # New format
        policy.load_state_dict(raw["model_state_dict"])
        metrics = raw.get("metrics", {})
    else:
        # Legacy format: raw is the state_dict itself
        policy.load_state_dict(raw)
        metrics = {}

    policy.eval()
    for p in policy.parameters():
        p.requires_grad = False

    if metrics:
        print(
            f"Loaded BC policy from {checkpoint_path} | "
            f"num_maps={metrics.get('num_maps', 'N/A')}  "
            f"val_acc={metrics.get('val_accuracy', float('nan')):.4f}  "
            f"val_loss={metrics.get('val_loss', float('nan')):.4f}"
        )
    else:
        print(f"Loaded BC policy from {checkpoint_path} (legacy checkpoint, no metrics)")

    return metrics


def load_bc_policy(
    checkpoint_path: str,
    obs_dim: int,
    input_size: int,
    max_partner_objects: int,
    partner_features: int,
    max_road_objects: int,
    road_features: int,
    ego_dim: int,
    hidden_size: int,
    output_sizes: list,
    device: str = "cpu",
    model: str = "BCPolicy",
) -> tuple[AnyBCPolicy, dict]:
    """Load a BCPolicy from a checkpoint file.

    Supports both the legacy format (bare state_dict) and the new format
    (dict with 'model_state_dict' and 'metrics' keys).

    Returns:
        policy  : BCPolicy with weights loaded, set to eval() and frozen.
        metrics : Performance metrics dict (empty dict for legacy checkpoints).
    """
    spec = bc_model_spec(
        obs_dim, max_partner_objects, partner_features, max_road_objects, road_features, ego_dim, output_sizes
    )
    policy = BC_MODELS[model](spec, input_size=input_size, hidden_size=hidden_size).to(device)

    metrics = load_bc_weights(policy, checkpoint_path, device)
    return policy, metrics


def wrap_angle(a: Tensor) -> Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def nearest_bin(x: Tensor, values: Tensor) -> Tensor:
    return (x[:, None] - values[None]).abs().argmin(-1)


def apply_delta_local(dx, dy, dyaw, prev_dx, dt):
    """Mirror of the DELTA_LOCAL kinematic constraints in drive.h. dx/dy/dyaw: [A, K], prev_dx: [A]."""
    prev_speed = (prev_dx / dt)[:, None]
    speed = torch.clamp(dx / dt, prev_speed - A_LONG_MAX * dt, prev_speed + A_LONG_MAX * dt)
    dx = speed * dt
    max_dy = dx.abs() * np.tan(MAX_STEER)
    dy = torch.clamp(dy, -max_dy, max_dy)
    return dx, dy, wrap_angle(dyaw)


def joint_topk(logits, per_head_k, top_k):
    """Top-K of the joint (dx, dy, dyaw) distribution of independent heads -> actions [A, K, 3], log-probs [A, K]."""
    (v0, i0), (v1, i1), (v2, i2) = (F.log_softmax(l, -1).topk(per_head_k, -1) for l in logits)
    joint = v0[:, :, None, None] + v1[:, None, :, None] + v2[:, None, None, :]
    joint_lp, flat = joint.flatten(1).topk(top_k, -1)
    k = per_head_k
    actions = torch.stack(
        [i0.gather(1, flat // (k * k)), i1.gather(1, (flat // k) % k), i2.gather(1, flat % k)], dim=-1
    )
    return actions, joint_lp


@torch.no_grad()
def sample_bc_rollout(puffer_env, policy, device, top_k=32, per_head_k=8, temp=1e-5, max_dev=None):
    """CAT-K roll-in: at each step execute, among the policy's top-K joint actions, the one whose next pose is
    closest to the GT next pose. Every visited state is labelled with the recovery action (rollout pose t -> GT
    pose t+1). Assumes control_sdc_only, i.e. GT is valid for the whole episode.

    Returns:
        obs [N, num_obs], labels [N, 3] (dx, dy, dyaw bins), mask [N]
    """
    driver = puffer_env.driver_env
    assert puffer_env.num_agents == driver.num_agents, "CAT-K rollout needs a single sub-env (vec num_envs=1)"
    dt = driver.dt
    obs, _ = puffer_env.reset()

    # GT of the scenarios that are actually loaded, aligned with agent slots (assumes init_steps == 0)
    gt = driver.get_ground_truth_trajectories()
    assert gt["valid"].all(), "CAT-K rollout expects fully valid (SDC) GT trajectories"
    gt_xy = torch.from_numpy(np.stack([gt["x"][:, 0], gt["y"][:, 0]], -1)).to(device)  # [A, T, 2]
    gt_head = torch.from_numpy(gt["heading"][:, 0]).to(device)  # [A, T]
    n_agents, sim_steps = gt_head.shape
    agent_idx = torch.arange(n_agents, device=device)

    state = driver.get_global_agent_state()
    agent_size = torch.from_numpy(np.stack([state["width"], state["length"]], -1)).to(device)[:, None]  # [A, 1, 2]
    dx_vals, dy_vals, yaw_vals = (v.to(device) for v in (DX_VALUES, DY_VALUES, YAW_VALUES))

    # drive.h initialises prev_action_dx from the initial speed; approximate it from the GT
    d0 = gt_xy[:, 1] - gt_xy[:, 0]
    prev_action_dx = d0[:, 0] * gt_head[:, 0].cos() + d0[:, 1] * gt_head[:, 0].sin()

    alive = torch.ones(n_agents, dtype=torch.bool, device=device)
    obs_buf, label_buf, mask_buf = [], [], []
    for time_idx in range(sim_steps - 1):
        state = driver.get_global_agent_state()
        pos_now = torch.from_numpy(np.stack([state["x"], state["y"]], -1)).to(device)
        head_now = torch.from_numpy(state["heading"]).to(device)
        cos_h, sin_h = head_now.cos(), head_now.sin()
        ob_tensor = torch.tensor(obs, dtype=torch.float32, device=device)  # copy: env reuses its obs buffer

        # Recovery label: GT pose at t+1 expressed in the rollout frame at t
        rel = gt_xy[:, time_idx + 1] - pos_now
        tgt_dx = cos_h * rel[:, 0] + sin_h * rel[:, 1]
        tgt_dy = -sin_h * rel[:, 0] + cos_h * rel[:, 1]
        tgt_dyaw = wrap_angle(gt_head[:, time_idx + 1] - head_now)
        label = torch.stack(
            [nearest_bin(tgt_dx, dx_vals), nearest_bin(tgt_dy, dy_vals), nearest_bin(tgt_dyaw, yaw_vals)], -1
        )
        mask = alive.clone()
        if max_dev is not None:
            mask &= (pos_now - gt_xy[:, time_idx]).norm(dim=-1) < max_dev
        obs_buf.append(ob_tensor)
        label_buf.append(label)
        mask_buf.append(mask)

        # Candidate next poses for the policy's joint top-K, under the simulator's constraints
        actions_top_k, _ = joint_topk(policy.get_action_dist_logits(ob_tensor), per_head_k, top_k)
        dx, dy, head_local = apply_delta_local(
            dx_vals[actions_top_k[..., 0]],
            dy_vals[actions_top_k[..., 1]],
            yaw_vals[actions_top_k[..., 2]],
            prev_action_dx,
            dt,
        )
        global_dx = cos_h[:, None] * dx - sin_h[:, None] * dy
        global_dy = sin_h[:, None] * dx + cos_h[:, None] * dy
        next_xy = pos_now[:, None] + torch.stack([global_dx, global_dy], -1)  # [A, K, 2]
        next_head = wrap_angle(head_now[:, None] + head_local)  # [A, K]

        # Closest among top-K (temp -> 0 makes this deterministic)
        cand_contour = cal_polygon_contour(next_xy, next_head, agent_size)  # [A, K, 4, 2]
        gt_contour = cal_polygon_contour(gt_xy[:, time_idx + 1, None], gt_head[:, time_idx + 1, None], agent_size)
        dist = torch.norm(cand_contour - gt_contour, dim=-1).mean(-1)  # [A, K]
        samples = Categorical(logits=-dist / temp).sample()  # [A] in K

        prev_action_dx = dx[agent_idx, samples]
        action_np = actions_top_k[agent_idx, samples].cpu().numpy().astype(np.int32)
        obs, _, terminals, truncations, _ = puffer_env.step(action_np)

        # Agents that terminated are reset by the env; their later states are not part of this rollout
        done = np.asarray(terminals, dtype=bool) | np.asarray(truncations, dtype=bool)
        alive &= ~torch.from_numpy(done).to(device)

    return torch.cat(obs_buf), torch.cat(label_buf), torch.cat(mask_buf)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_output_sizes(dynamics_model):
    if dynamics_model == "classic":
        return [binding.NUM_ACCEL_BINS * binding.NUM_STEER_BINS]
    if dynamics_model == "delta_local":
        return [binding.NUM_DX_BINS, binding.NUM_DY_BINS, binding.NUM_YAW_BINS]
    raise ValueError(f"Unknown dynamics model: {dynamics_model}")


def build_env_args(dynamics_model, num_maps, num_agents=128):
    args = load_config("puffer_drive")
    args["vec"]["backend"] = "Serial"
    args["env"]["num_maps"] = num_maps
    args["env"]["map_dir"] = MAP_DIR
    args["env"]["reg_mode"] = "log_prob_direct"
    args["env"]["dynamics_model"] = dynamics_model
    args["base"]["rnn_name"] = "none"
    args["env"]["fix_lambdas"] = True
    args["env"]["fix_rewards"] = True
    args["env"]["lambda_value"] = 0.0
    args["env"]["control_mode"] = "control_sdc_only"
    args["env"]["episode_length"] = 91
    args["env"]["num_agents"] = num_agents
    return args


def build_wosac_env_args(dynamics_model):
    """Env config for periodic WOSAC realism checks: requires control_wosac/create_all_valid
    and the PufferEnv vec backend (WOSAC evaluation does not support other backends)."""
    wosac = WOSAC_FAST_DEFAULTS
    args = load_config("puffer_drive")
    args["vec"]["backend"] = "PufferEnv"
    args["vec"]["num_envs"] = 1
    args["env"]["dynamics_model"] = dynamics_model
    args["base"]["rnn_name"] = "none"
    args["env"]["map_dir"] = wosac["wosac_map_dir"]
    args["env"]["num_maps"] = wosac["wosac_scenario_pool_size"]
    args["env"]["num_agents"] = wosac["wosac_batch_size"] * 10
    args["env"]["control_mode"] = wosac["wosac_control_mode"]
    args["env"]["init_mode"] = wosac["wosac_init_mode"]
    args["env"]["init_steps"] = wosac["wosac_init_steps"]
    args["env"]["goal_behavior"] = wosac["wosac_goal_behavior"]
    args["env"]["goal_radius"] = wosac["wosac_goal_radius"]
    args["env"]["episode_length"] = 91
    args["eval"] = {**args.get("eval", {}), **wosac}
    args["train"] = {
        **args.get("train", {}),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "use_rnn": False,
    }
    return args


_cumulative_unique_hashes: set = set()


def load_data(driver_env, distiller=None, min_step=0):
    driver_env.resample_maps()
    total_samples, unique_samples = driver_env._prepare_human_data()

    if min_step > 0:
        keep = driver_env.expert_sample_index["t"] >= min_step
        driver_env.expert_observations_full = driver_env.expert_observations_full[keep]
        driver_env.expert_actions_discrete = driver_env.expert_actions_discrete[keep]
        driver_env.expert_sample_index = {k: v[keep] for k, v in driver_env.expert_sample_index.items()}

    obs_np = driver_env.expert_observations_full.numpy()
    act_np = driver_env.expert_actions_discrete.numpy()
    batch_hashes = {driver_env._hash_pair(obs_np[i], act_np[i]) for i in range(len(obs_np))}
    _cumulative_unique_hashes.update(batch_hashes)

    if min_step > 0:
        # Counts above are pre-filter; report what's actually kept for training.
        total_samples, unique_samples = len(obs_np), len(batch_hashes)

    print(
        f"Resampled: {total_samples} samples ({unique_samples} unique, {len(_cumulative_unique_hashes)} cumulative unique)"
    )
    wandb.log(
        {
            "data/total_samples": total_samples,
            "data/unique_samples": unique_samples,
            "data/cumulative_unique_samples": len(_cumulative_unique_hashes),
        }
    )
    if distiller is not None:
        dataset, coverage = distiller.build_dataset(driver_env)
        print(f"Teacher label coverage: {coverage:.3f}")
        wandb.log({"data/teacher_coverage": coverage})
        return dataset

    obs = driver_env.expert_observations_full.float()
    actions = driver_env.expert_actions_discrete.long()

    return TensorDataset(obs, actions)


def compute_head_metrics(policy, batch_obs, batch_actions, bin_tolerance=5):
    """Per-head accuracy within k bins and mean absolute error in physical units."""
    head_names = ["dx", "dy", "dyaw"]
    with torch.no_grad():
        dists = policy.dist(batch_obs)
        result = {}
        for i, d in enumerate(dists):
            name = head_names[i] if i < len(head_names) else f"head_{i}"
            step = HEAD_STEP_SIZES.get(name, 1.0)

            pred = d.logits.argmax(dim=-1)
            target = batch_actions[:, i] if batch_actions.dim() > 1 else batch_actions.squeeze(-1)
            abs_bin_err = (pred - target.long()).abs().float()

            # Tolerance is in bin space; label shows equivalent physical value
            phys_tol = bin_tolerance * step
            result[f"acc_within_{bin_tolerance}bins_{name}"] = (abs_bin_err <= bin_tolerance).float().mean().item()
            result[f"mean_abs_err_{name}"] = (abs_bin_err * step).mean().item()

    return result


def compute_accuracy(policy, batch_obs, batch_actions):
    with torch.no_grad():
        pred = predict_actions(policy, batch_obs)
        if policy.num_heads == 1:
            return (batch_actions.squeeze(-1) == pred).float().mean().item()
        return (batch_actions == pred).float().mean(dim=0).mean().item()


def save_action_distribution_plot(policy, dataset, dynamics_model, num_maps, run_id, device):
    for batch in DataLoader(dataset, batch_size=len(dataset)):
        all_obs = batch[0]
        all_actions = batch[1].numpy()

    EXPERT_COLOR = "tab:green"
    LEARNED_COLOR = "tab:blue"
    GRID_KW = dict(alpha=0.25, linestyle="--", linewidth=0.6)

    sns.set_theme(style="white", context="notebook")

    def style_axis(ax, title, xlabel, color):
        ax.set_title(title, fontsize=11, color=color, pad=8)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.axvline(x=0, color="#888", linestyle=":", linewidth=1, alpha=0.7, zorder=1)
        ax.grid(True, **GRID_KW)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=11)

    def plot_dist(ax, vals, color, bins, rng):
        ax.hist(
            vals,
            bins=bins,
            range=rng,
            color=color,
            alpha=1.0,
            edgecolor="white",
            linewidth=0.2,
            zorder=2,
        )

    if dynamics_model == "classic":
        NUM_STEER = binding.NUM_STEER_BINS
        NUM_ACCEL = binding.NUM_ACCEL_BINS
        accel_step = 8.0 / (NUM_ACCEL - 1)
        steer_step = 2.0 / (NUM_STEER - 1)

        accel_idx = all_actions.flatten().astype(int) // NUM_STEER
        steer_idx = all_actions.flatten().astype(int) % NUM_STEER
        accel_vals = -4.0 + accel_idx * accel_step
        steer_vals = -1.0 + steer_idx * steer_step

        policy.eval()
        with torch.no_grad():
            pred = predict_actions(policy, all_obs.to(device)).cpu().numpy().flatten()
        pred_accel_idx = pred.astype(int) // NUM_STEER
        pred_steer_idx = pred.astype(int) % NUM_STEER
        pred_accel_vals = -4.0 + pred_accel_idx * accel_step
        pred_steer_vals = -1.0 + pred_steer_idx * steer_step

        n_expert_steer = (steer_idx != NUM_STEER // 2).sum()
        n_pred_steer = (pred_steer_idx != NUM_STEER // 2).sum()

        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
        fig.suptitle(
            f"Expert vs Learned Action Distributions  ·  {len(all_actions):,} samples  ·  "
            f"{dynamics_model}  ·  {num_maps} maps",
            fontsize=13,
            weight="semibold",
        )

        rows = [
            (
                "Steering",
                "Steering (rad)",
                NUM_STEER,
                (-1.0, 1.0),
                steer_vals,
                pred_steer_vals,
                f"non-zero: {n_expert_steer:,}",
                f"non-zero: {n_pred_steer:,}",
            ),
            ("Acceleration", "Acceleration (m/s²)", NUM_ACCEL, (-4.0, 4.0), accel_vals, pred_accel_vals, "", ""),
        ]
        for r, (name, xlabel, bins, rng, ev, lv, e_extra, l_extra) in enumerate(rows):
            e_title = f"Expert · {name}" + (f"  ({e_extra})" if e_extra else "")
            l_title = f"Learned · {name}" + (f"  ({l_extra})" if l_extra else "")
            plot_dist(axes[r, 0], ev, EXPERT_COLOR, bins, rng)
            plot_dist(axes[r, 1], lv, LEARNED_COLOR, bins, rng)
            style_axis(axes[r, 0], e_title, xlabel, EXPERT_COLOR)
            style_axis(axes[r, 1], l_title, xlabel, LEARNED_COLOR)
            # match y-limits across the row for a fair visual comparison
            ymax = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
            axes[r, 0].set_ylim(0, ymax)
            axes[r, 1].set_ylim(0, ymax)

    elif dynamics_model == "delta_local":
        NUM_DX = binding.NUM_DX_BINS
        NUM_DY = binding.NUM_DY_BINS
        NUM_YAW = binding.NUM_YAW_BINS
        MAX_DX = 3.0
        MAX_DY = 0.1
        MAX_DYAW = np.pi / 6.0

        dx_step = 2 * MAX_DX / (NUM_DX - 1)
        dy_step = 2 * MAX_DY / (NUM_DY - 1)
        yaw_step = 2 * MAX_DYAW / (NUM_YAW - 1)

        expert_dx_vals = -MAX_DX + all_actions[:, 0].astype(int) * dx_step
        expert_dy_vals = -MAX_DY + all_actions[:, 1].astype(int) * dy_step
        expert_yaw_vals = -MAX_DYAW + all_actions[:, 2].astype(int) * yaw_step

        policy.eval()
        with torch.no_grad():
            pred = predict_actions(policy, all_obs.to(device)).cpu().numpy()
        pred_dx_vals = -MAX_DX + pred[:, 0].astype(int) * dx_step
        pred_dy_vals = -MAX_DY + pred[:, 1].astype(int) * dy_step
        pred_yaw_vals = -MAX_DYAW + pred[:, 2].astype(int) * yaw_step

        fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
        fig.suptitle(
            f"Expert vs Learned Action Distributions  ·  {len(all_actions):,} samples  ·  "
            f"{dynamics_model}  ·  {num_maps} maps",
            fontsize=13,
        )

        rows = [
            ("ΔX", "ΔX (m)", NUM_DX, (-MAX_DX, MAX_DX), expert_dx_vals, pred_dx_vals),
            ("ΔY", "ΔY (m)", NUM_DY, (-MAX_DY, MAX_DY), expert_dy_vals, pred_dy_vals),
            ("ΔYaw", "ΔYaw (rad)", NUM_YAW, (-MAX_DYAW, MAX_DYAW), expert_yaw_vals, pred_yaw_vals),
        ]
        for r, (name, xlabel, bins, rng, ev, lv) in enumerate(rows):
            plot_dist(axes[r, 0], ev, EXPERT_COLOR, bins, rng)
            plot_dist(axes[r, 1], lv, LEARNED_COLOR, bins, rng)
            style_axis(axes[r, 0], f"Expert · {name}", xlabel, EXPERT_COLOR)
            style_axis(axes[r, 1], f"Learned · {name}", xlabel, LEARNED_COLOR)
            ymax = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
            axes[r, 0].set_ylim(0, ymax)
            axes[r, 1].set_ylim(0, ymax)

    else:
        return

    sns.despine(fig=fig)
    wandb.log({"action_distribution": wandb.Image(fig)})
    plt.close(fig)


def evaluate(policy, dataloader, device, bin_tolerance=5, distiller=None):
    policy.eval()
    losses, accuracies = [], []
    entropy_accum = {}
    head_metrics_accum = {}

    with torch.no_grad():
        for batch in dataloader:
            batch_obs, batch_actions, *teacher = (x.to(device) for x in batch)

            if distiller is not None:
                loss = distiller.loss(policy, batch_obs, batch_actions, *teacher)
                for k, v in distiller.metrics(policy, batch_obs, batch_actions, *teacher).items():
                    head_metrics_accum.setdefault(k, []).append(v)
            else:
                loss = -policy._log_prob(batch_obs, batch_actions.float())
            accuracy = compute_accuracy(policy, batch_obs, batch_actions)
            entropy = policy._entropy(batch_obs)
            head_metrics = compute_head_metrics(policy, batch_obs, batch_actions, bin_tolerance)

            losses.append(loss.item())
            accuracies.append(accuracy)
            if isinstance(entropy, dict):
                for k, v in entropy.items():
                    entropy_accum.setdefault(k, []).append(v)
            else:
                entropy_accum.setdefault("entropy", []).append(entropy)
            for k, v in head_metrics.items():
                head_metrics_accum.setdefault(k, []).append(v)

    policy.train()
    return {
        "loss": np.mean(losses),
        "accuracy": np.mean(accuracies),
        **{k: np.mean(v) for k, v in entropy_accum.items()},
        **{k: np.mean(v) for k, v in head_metrics_accum.items()},
    }


class _StackedActionPolicy:
    """Adapts a BC policy for WOSACEvaluator's bc_policy mode, which calls
    `policy(obs, deterministic=True)` and expects a single tensor of shape
    (num_agents, num_heads). BCPolicy/BCMixerPolicy.forward() instead returns a
    *list* of per-head tensors whenever the action space has more than one head
    (e.g. the default delta_local dynamics model's [dx, dy, yaw] heads) — this
    wrapper stacks that list into the single tensor the evaluator expects.
    """

    def __init__(self, policy):
        self.policy = policy

    def __call__(self, obs, deterministic=False):
        actions = self.policy(obs, deterministic=deterministic)
        if isinstance(actions, (list, tuple)):
            actions = torch.stack(actions, dim=-1)
        return actions


def run_wosac_eval(policy, wosac_vecenv, wosac_evaluator, wosac_args):
    """Run one periodic WOSAC realism check against the BC policy and log results to wandb.

    Non-fatal: any failure is caught and logged as a warning so a WOSAC hiccup never aborts
    the main BC training loop. Returns the scalar realism_meta_score, or None on failure.
    """
    try:
        policy.eval()
        wosac_vecenv.driver_env.resample_maps()  # fresh scenarios each check
        gt_trajectories = wosac_evaluator.collect_ground_truth_trajectories(wosac_vecenv)
        simulated_trajectories = wosac_evaluator.collect_simulated_trajectories(
            args=wosac_args, puffer_env=wosac_vecenv, policy=_StackedActionPolicy(policy)
        )
        agent_state = wosac_vecenv.driver_env.get_global_agent_state()
        road_edge_polylines = wosac_vecenv.driver_env.get_road_edge_polylines()
        wosac_results = wosac_evaluator.compute_metrics(
            gt_trajectories, simulated_trajectories, agent_state, road_edge_polylines, aggregate_results=True
        )
        wandb.log({"wosac/" + k: v for k, v in wosac_results.items()})
        return float(wosac_results["realism_meta_score"])
    except Exception as e:
        print(f"WOSAC eval failed (non-fatal): {e}")
        return None
    finally:
        policy.train()


def record_rollout_video(policy, dynamics_model, device, video_dir="bc_eval_videos"):
    """Run one closed-loop rollout with headless rendering and log an mp4 per map to wandb."""
    import glob
    import shutil

    args = build_env_args(dynamics_model, num_maps=1)
    args["env"]["map_dir"] = MAP_DIR
    args["env"]["control_mode"] = "control_sdc_only"
    args["env"]["termination_mode"] = 1
    args["env"]["obs_partner_noise_speed"] = 0.0
    args["env"]["obs_partner_noise_pos"] = 0.0
    args["env"]["async_resets"] = False
    args["env"]["resample_frequency"] = 0
    args["env"]["fix_lambdas"] = True
    args["env"]["fix_rewards"] = True
    args["env"]["num_agents"] = 64
    args["env"]["episode_length"] = 91
    args["env"]["num_maps"] = NUM_MAPS
    args["vec"] = dict(backend="PufferEnv", num_envs=1)

    env = load_env("puffer_drive", args)

    episode_length = env.driver_env.episode_length or 91
    num_maps = min(NUM_MAPS, 15)

    os.makedirs(video_dir, exist_ok=True)
    logged = 0

    # Collect (timestep, entropy) across all maps for the scatterplot
    all_timesteps = []
    all_entropies = []

    for map_idx in range(num_maps):
        obs, info = env.reset()
        print(f"Rendering map {map_idx}")
        before = set(glob.glob("*.mp4"))

        for t in range(episode_length):
            with torch.no_grad():
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device)
                actions = predict_actions(policy, obs_tensor)
                # Entropy of the actor distribution at this timestep (mean over agents/heads)
                entropy = policy._entropy(obs_tensor)
                if isinstance(entropy, dict):
                    step_entropy = float(np.mean(list(entropy.values())))
                else:
                    step_entropy = float(entropy)
            all_timesteps.append(t)
            all_entropies.append(step_entropy)

            action_np = actions.cpu().numpy()
            if action_np.ndim == 1:
                action_np = action_np[:, None]

            obs, _, terminated, truncated, _ = env.step(action_np)

            if not terminated[map_idx]:
                env.driver_env.render(env_idx=map_idx)

            if truncated.all() or terminated.all():
                break

        env.driver_env.stop_recorder(map_idx)  # flushes ffmpeg before we look for the file

        new_files = sorted(set(glob.glob("*.mp4")) - before)
        if not new_files:
            print(f"  Warning: no video produced for map_idx={map_idx}")
            continue

        for mp4_path in new_files:
            dest = os.path.join(video_dir, os.path.basename(mp4_path))
            shutil.move(mp4_path, dest)
            scenario_id = os.path.splitext(os.path.basename(mp4_path))[0]
            caption = f"map_{map_idx}_scenario_{scenario_id}"

            # wandb.Video copies/encodes the file at log time, so it's safe
            # to delete `dest` once wandb.log returns.
            wandb.log({"rollout_video": wandb.Video(dest, format="mp4", caption=caption)})
            print(f"  Logged map_idx={map_idx}: {dest}")
            logged += 1

            try:
                os.remove(dest)
            except OSError as e:
                print(f"  Warning: could not delete {dest}: {e}")

    # ------------------------------------------------------------------
    # Log timestep vs entropy scatterplot across all rollout maps
    # ------------------------------------------------------------------
    if all_timesteps:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(all_timesteps, all_entropies, alpha=0.2, s=10, color="steelblue")
        ax.set_xlabel("t")
        ax.set_ylabel("Entropy")
        ax.set_title(f"Policy entropy vs time ({num_maps} maps; {len(all_timesteps)} steps)")
        wandb.log({"entropy_vs_timestep": wandb.Image(fig)})
        plt.close(fig)

    env.close()

    # Sweep up anything left behind: the moved-and-deleted dir, plus any
    # stray mp4s ffmpeg may have left in the cwd.
    if os.path.isdir(video_dir):
        try:
            shutil.rmtree(video_dir)
        except OSError as e:
            print(f"Warning: could not remove {video_dir}: {e}")

    for stray in glob.glob("*.mp4"):
        try:
            os.remove(stray)
        except OSError as e:
            print(f"Warning: could not delete {stray}: {e}")

    print(f"Logged {logged} videos across {num_maps} maps")


def finetune(
    dynamics_model: str,
    ckpt_path: str,
    map_dir: str = None,
    num_maps_override: int = None,
    lr_override: float = None,
    top_k: int = 32,
    max_dev: float = None,
    model = BCPolicy, 
    seed: int = 1337,
    wosac_eval: bool = False,
    wosac_eval_frequency: int = 500,
):
    seed_everything(seed)

    output_sizes = get_output_sizes(dynamics_model)
    run = wandb.init(
        project="delta_bc_corl_26",
        tags=["bc_policy", dynamics_model] + (["finetune"]),
        config={
            **TRAIN_DEFAULTS,
            "dynamics_model": dynamics_model,
            "output_sizes": output_sizes,
            "init_checkpoint": ckpt_path,
            "catk_top_k": top_k,
            "catk_max_dev": max_dev,
            "seed": seed,
        },
    )
    # Apply CLI overrides to wandb config
    if num_maps_override is not None:
        wandb.config.update({"num_maps": num_maps_override}, allow_val_change=True)
    if map_dir is not None:
        wandb.config.update({"map_dir": map_dir}, allow_val_change=True)
    if lr_override is not None:
        wandb.config.update({"learning_rate": lr_override}, allow_val_change=True)

    config = wandb.config

    lr = config.learning_rate
    hidden_size = config.hidden_size
    batch_size = config.batch_size
    resample_every = config.resample_every_n_epochs
    epochs = config.epochs
    num_maps = config.num_maps
    eval_frequency = config.eval_frequency
    val_patience = config.val_patience
    weight_decay = config.weight_decay

    print(
        f"dynamics={dynamics_model}  lr={lr}  hidden={hidden_size}  num_maps={num_maps}  "
        f"batch={batch_size}  resample_every={resample_every}  val_patience={val_patience}"
    )

    # Train env
    args = build_env_args(dynamics_model, num_maps=num_maps)
    # Rollouts read global state from driver_env only, and maps must not swap mid-rollout
    args["vec"].update(num_envs=1, num_workers=1, batch_size=1)
    args["env"]["resample_frequency"] = 0
    if hasattr(config, "map_dir") and config.map_dir is not None:
        args["env"]["map_dir"] = config.map_dir

    effective_map_dir = args["env"]["map_dir"]
    run.name = f"{dynamics_model}_{os.path.basename(effective_map_dir)}_{num_maps}maps"
    checkpoint_path = f"{CHECKPOINT_PATH}/bc_{dynamics_model}_{num_maps}maps_{run.id}.pt"
    checkpoint_save_frequency = 250

    env = load_env("puffer_drive", args)
    driver_env = env.driver_env

    # Validation env: same config but uses a held-out set of maps
    val_args = build_env_args(dynamics_model, num_maps=10000)
    val_args["env"]["map_dir"] = "/spicy/validation"
    val_env = load_env("puffer_drive", val_args)
    val_driver_env = val_env.driver_env

    # WOSAC realism eval env (opt-in): separate control_wosac/PufferEnv-backed env
    wosac_vecenv = wosac_evaluator = wosac_args = None
    if wosac_eval:
        wosac_args = build_wosac_env_args(dynamics_model)
        wosac_vecenv = load_env("puffer_drive", wosac_args)
        wosac_evaluator = WOSACEvaluator(wosac_args)
        wosac_evaluator.mode = "bc_policy"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # load ckpt
    policy = model(driver_env, input_size=config.input_size, hidden_size=config.hidden_size).to(device)

    with torch.serialization.safe_globals([np.core.multiarray.scalar]):
        raw = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        # New format
        policy.load_state_dict(raw["model_state_dict"])
        metrics = raw.get("metrics", {})
    else:
        # Legacy format: raw is the state_dict itself
        policy.load_state_dict(raw)
        metrics = {}

    param_count = sum(p.numel() for p in policy.parameters())
    print(f"Parameters: {param_count:,}")
    wandb.log({"model/param_count": param_count})

    optimizer = AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)

    # Train data is generated by CAT-K closed-loop rollouts each epoch.
    # Validation data: expert (obs, action) pairs, as in BC training
    val_dataset = load_data(val_driver_env, None)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_avg_loss = float("inf")
    global_step = 0

    # Metrics tracked for the final checkpoint
    last_train_accuracy = float("nan")
    last_train_loss = float("nan")
    last_val_accuracy = float("nan")
    last_val_loss = float("nan")

    # Early stopping state (tracked in units of eval checks, not epochs)
    best_val_loss = float("inf")
    best_wosac_score = float("-inf")
    val_patience_counter = 0
    stop_training = False

    for epoch in range(epochs):
        if epoch > 0 and epoch % resample_every == 0:
            driver_env.resample_maps()

        cl_obs, cl_labels, cl_mask = sample_bc_rollout(env, policy, device, top_k=top_k, max_dev=max_dev)
        dataloader = DataLoader(
            TensorDataset(cl_obs[cl_mask], cl_labels[cl_mask]), batch_size=batch_size, shuffle=True
        )
        wandb.log({"closed_loop/num_samples": int(cl_mask.sum()), "closed_loop/valid_frac": cl_mask.float().mean().item()})

        epoch_losses = []
        for batch_obs, batch_actions in dataloader:
            loss = -policy._log_prob(batch_obs, batch_actions)
            entropy = policy._entropy(batch_obs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

            # Log statistics
            wandb.log(
                {
                    f"train/{k}": v
                    for k, v in {
                        "loss": loss.item(),
                        "epoch": epoch,
                        "global_step": global_step,
                        **(entropy if isinstance(entropy, dict) else {"entropy": entropy}),
                    }.items()
                }
            )

            global_step += 1

        avg_loss = np.mean(epoch_losses)
        last_train_loss = avg_loss

        if avg_loss < best_avg_loss:
            best_avg_loss = avg_loss

        wandb.log({"train/avg_loss": avg_loss, "train/best_avg_loss": best_avg_loss})

        # ------------------------------------------------------------------
        # Validation + patience-based early stopping
        # ------------------------------------------------------------------
        if epoch % eval_frequency == 0 or stop_training:
            val_metrics = evaluate(policy, val_dataloader, device)
            last_val_loss = val_metrics["loss"]
            last_val_accuracy = val_metrics["accuracy"]

            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                val_patience_counter = 0
            else:
                val_patience_counter += 1

            wandb.log(
                {
                    **{"val/" + k: v for k, v in val_metrics.items()},
                    "early_stopping/patience_counter": val_patience_counter,
                    "early_stopping/best_val_loss": best_val_loss,
                }
            )
            print(
                f"  val: loss={last_val_loss:.4f}  acc={last_val_accuracy:.4f}  "
                f"patience={val_patience_counter}/{val_patience}"
            )

            if val_patience_counter >= val_patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: val loss has not improved for "
                    f"{val_patience} consecutive eval checks (best val loss={best_val_loss:.4f})"
                )
                stop_training = True

        # ------------------------------------------------------------------
        # Periodic WOSAC realism check (opt-in, own cadence)
        # ------------------------------------------------------------------
        if wosac_eval and (epoch % wosac_eval_frequency == 0 or stop_training):
            wosac_score = run_wosac_eval(policy, wosac_vecenv, wosac_evaluator, wosac_args)
            if wosac_score is not None:
                if wosac_score > best_wosac_score:
                    best_wosac_score = wosac_score
                    val_patience_counter = 0  # WOSAC improvement also resets early-stopping patience
                wandb.log({"wosac/best_realism_meta_score": best_wosac_score})

        print(f"Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}  best={best_avg_loss:.4f}")

        # Periodic checkpoint save (overwrites previous)
        if (epoch + 1) % checkpoint_save_frequency == 0:
            periodic_metrics = {
                "num_maps": num_maps,
                "val_accuracy": last_val_accuracy,
                "train_accuracy": last_train_accuracy,
                "train_loss": last_train_loss,
                "val_loss": last_val_loss,
                "epoch": epoch + 1,
                "wosac_realism_score": best_wosac_score if wosac_eval else None,
            }
            save_checkpoint(checkpoint_path, policy, periodic_metrics)
            print(f"  [checkpoint] saved at epoch {epoch + 1} -> {checkpoint_path}")

        if stop_training:
            break

        # Hard floor on train loss (original safety-net criterion)
        if avg_loss < 0.001:
            print(f"Early stopping at epoch {epoch + 1}: train loss below threshold")
            break

    # Final validation pass so saved metrics always reflect the last weights
    final_val_metrics = evaluate(policy, val_dataloader, device)
    last_val_loss = final_val_metrics["loss"]
    last_val_accuracy = final_val_metrics["accuracy"]

    # ------------------------------------------------------------------
    # Save checkpoint: weights + performance metrics
    # ------------------------------------------------------------------
    checkpoint_metrics = {
        "num_maps": num_maps,
        "val_accuracy": last_val_accuracy,
        "train_loss": last_train_loss,
        "val_loss": last_val_loss,
        "wosac_realism_score": best_wosac_score if wosac_eval else None,
    }

    save_checkpoint(checkpoint_path, policy, checkpoint_metrics)
    wandb.save(checkpoint_path, base_path=".")
    print(
        f"Saved final checkpoint: {checkpoint_path}\n"
        f"  num_maps={num_maps}  val_acc={last_val_accuracy:.4f}  val_loss={last_val_loss:.4f}  "
        f"  train_acc={last_train_accuracy:.4f}  train_loss={last_train_loss:.4f}"
    )
    wandb.summary["best_avg_loss"] = best_avg_loss
    wandb.summary["best_val_loss"] = best_val_loss
    if wosac_eval:
        wandb.summary["best_wosac_realism_score"] = best_wosac_score
    wandb.summary.update({"checkpoint_metrics/" + k: v for k, v in checkpoint_metrics.items()})

    env.close()
    val_env.close()
    if wosac_vecenv is not None:
        wosac_vecenv.close()
    wandb.finish()


# ---------------------------------------------------------------------------
# Core training loop (called by both single-run and sweep agent)
# ---------------------------------------------------------------------------
def train(
    dynamics_model: str,
    map_dir: str = None,
    num_maps_override: int = None,
    num_agents_override: int = None,
    teacher_labels: str = None,
    teacher_val_labels: str = None,
    alpha: float = 0.0,
    tau: float = 1.0,
    topk: int = 64,
    t_min: int = None,
    min_step: int = 0,
    model = BCPolicy,
    seed: int = 1337,
    wosac_eval: bool = False,
    wosac_eval_frequency: int = 500,
):
    seed_everything(seed)

    output_sizes = get_output_sizes(dynamics_model)
    if teacher_labels is not None and dynamics_model != "delta_local":
        raise ValueError("SMART distillation is only supported for delta_local dynamics")

    teacher_config = {}
    if teacher_labels is not None:
        teacher_config = {
            "teacher_labels": teacher_labels,
            "teacher_val_labels": teacher_val_labels,
            "teacher_alpha": alpha,
            "teacher_tau": tau,
            "teacher_topk": topk,
            "teacher_t_min": t_min,
        }

    run = wandb.init(
        project="delta_bc_corl_26",
        tags=["bc_policy", dynamics_model] + (["smart_distill"] if teacher_labels else []),
        config={
            **TRAIN_DEFAULTS,
            "dynamics_model": dynamics_model,
            "output_sizes": output_sizes,
            "seed": seed,
            "min_step": min_step,
            **teacher_config,
        },
    )

    # Apply CLI overrides to wandb config
    if num_maps_override is not None:
        wandb.config.update({"num_maps": num_maps_override}, allow_val_change=True)
    if num_agents_override is not None:
        wandb.config.update({"num_agents": num_agents_override}, allow_val_change=True)
    if map_dir is not None:
        wandb.config.update({"map_dir": map_dir}, allow_val_change=True)

    config = wandb.config

    lr = config.learning_rate
    hidden_size = config.hidden_size
    batch_size = config.batch_size
    resample_every = config.resample_every_n_epochs
    epochs = config.epochs
    num_maps = config.num_maps
    num_agents = getattr(config, "num_agents", 128)
    eval_frequency = config.eval_frequency
    val_patience = config.val_patience
    weight_decay = config.weight_decay
    pct_start = config.pct_start
    div_factor = config.div_factor
    final_div_factor = config.final_div_factor


    print(
        f"dynamics={dynamics_model}  lr={lr}  hidden={hidden_size}  num_maps={num_maps}  "
        f"num_agents={num_agents}  batch={batch_size}  resample_every={resample_every}  "
        f"val_patience={val_patience}"
    )

    # Train env
    args = build_env_args(dynamics_model, num_maps=num_maps, num_agents=num_agents)
    if hasattr(config, "map_dir") and config.map_dir is not None:
        args["env"]["map_dir"] = config.map_dir

    effective_map_dir = args["env"]["map_dir"]
    run.name = f"{dynamics_model}_{os.path.basename(effective_map_dir)}_{num_maps}maps"
    checkpoint_path = f"{CHECKPOINT_PATH}/bc_{dynamics_model}_{num_maps}maps_{run.id}.pt"
    checkpoint_save_frequency = 250

    env = load_env("puffer_drive", args)
    driver_env = env.driver_env

    # Validation env: same config but uses a held-out set of maps
    val_args = build_env_args(dynamics_model, num_maps=229)
    val_args["env"]["map_dir"] = "/spicy/validation"
    val_env = load_env("puffer_drive", val_args)
    val_driver_env = val_env.driver_env

    # WOSAC realism eval env (opt-in): separate control_wosac/PufferEnv-backed env
    wosac_vecenv = wosac_evaluator = wosac_args = None
    if wosac_eval:
        wosac_args = build_wosac_env_args(dynamics_model)
        wosac_vecenv = load_env("puffer_drive", wosac_args)
        wosac_evaluator = WOSACEvaluator(wosac_args)
        wosac_evaluator.mode = "bc_policy"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    policy = model(driver_env, input_size=config.input_size, hidden_size=config.hidden_size).to(device)

    param_count = sum(p.numel() for p in policy.parameters())
    print(f"Parameters: {param_count:,}")
    wandb.log({"model/param_count": param_count})

    optimizer = AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = OneCycleLR(
                optimizer,
                max_lr=lr,
                total_steps=epochs,
                pct_start=pct_start,
                div_factor=div_factor,
                anneal_strategy="cos",
                final_div_factor=final_div_factor,
            )


    distiller = val_distiller = None
    if teacher_labels is not None:
        from pufferlib.ocean.smart.distill import DEFAULT_T_MIN, Distiller

        kw = dict(alpha=alpha, tau=tau, topk=topk, t_min=DEFAULT_T_MIN if t_min is None else t_min)
        distiller = Distiller(teacher_labels, **kw).to(device)
        val_distiller = Distiller(teacher_val_labels or teacher_labels, **kw).to(device)

    # Train data
    dataset = load_data(driver_env, distiller, min_step=min_step)
    if len(dataset) < batch_size:
        raise ValueError(
            f"Resampled dataset has {len(dataset)} samples, which is smaller than batch_size={batch_size}. "
            f"Increase num_agents (currently {num_agents}) so episode_length * num_agents comfortably "
            f"exceeds batch_size after invalid-step filtering, or lower batch_size."
        )
    minibatches = len(dataset) // batch_size
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    data_iter = iter(dataloader)

    # Validation data
    val_dataset = load_data(val_driver_env, val_distiller, min_step=min_step)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_avg_loss = float("inf")
    global_step = 0

    # Metrics tracked for the final checkpoint
    last_train_accuracy = float("nan")
    last_train_loss = float("nan")
    last_val_accuracy = float("nan")
    last_val_loss = float("nan")

    # Early stopping state (tracked in units of eval checks, not epochs)
    best_val_loss = float("inf")
    best_wosac_score = float("-inf")
    val_patience_counter = 0
    stop_training = False

    for epoch in range(epochs):
        if epoch > 0 and epoch % resample_every == 0:
            dataset = load_data(driver_env, distiller, min_step=min_step)
            if len(dataset) < batch_size:
                raise ValueError(
                    f"Resampled dataset has {len(dataset)} samples, which is smaller than "
                    f"batch_size={batch_size}. Increase num_agents (currently {num_agents}) or "
                    f"lower batch_size."
                )
            minibatches = len(dataset) // batch_size
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            data_iter = iter(dataloader)

        epoch_losses = []
        epoch_accuracies = []
        for _ in range(minibatches):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            batch_obs, batch_actions, *teacher = (x.to(device) for x in batch)

            if distiller is not None:
                loss = distiller.loss(policy, batch_obs, batch_actions, *teacher)
            else:
                loss = -policy._log_prob(batch_obs, batch_actions.float())
            entropy = policy._entropy(batch_obs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            accuracy = compute_accuracy(policy, batch_obs, batch_actions)

            epoch_losses.append(loss.item())
            epoch_accuracies.append(accuracy)

            # Log statistics
            head_metrics = compute_head_metrics(policy, batch_obs, batch_actions)
            wandb.log(
                {
                    f"train/{k}": v
                    for k, v in {
                        "loss": loss.item(),
                        "accuracy": accuracy,
                        "epoch": epoch,
                        "global_step": global_step,
                        **(entropy if isinstance(entropy, dict) else {"entropy": entropy}),
                        **head_metrics,
                    }.items()
                }
            )

            global_step += 1

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]


        avg_loss = np.mean(epoch_losses)
        last_train_loss = avg_loss
        last_train_accuracy = np.mean(epoch_accuracies)

        if avg_loss < best_avg_loss:
            best_avg_loss = avg_loss

        wandb.log({"train/avg_loss": avg_loss, "train/best_avg_loss": best_avg_loss, "train/lr": current_lr})

        # ------------------------------------------------------------------
        # Validation + patience-based early stopping
        # ------------------------------------------------------------------
        if epoch % eval_frequency == 0 or stop_training:
            val_metrics = evaluate(policy, val_dataloader, device, distiller=val_distiller)
            last_val_loss = val_metrics["loss"]
            last_val_accuracy = val_metrics["accuracy"]

            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                val_patience_counter = 0
            else:
                val_patience_counter += 1

            wandb.log(
                {
                    **{"val/" + k: v for k, v in val_metrics.items()},
                    "early_stopping/patience_counter": val_patience_counter,
                    "early_stopping/best_val_loss": best_val_loss,
                }
            )
            print(
                f"  val: loss={last_val_loss:.4f}  acc={last_val_accuracy:.4f}  "
                f"patience={val_patience_counter}/{val_patience}"
            )

            if val_patience_counter >= val_patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: val loss has not improved for "
                    f"{val_patience} consecutive eval checks (best val loss={best_val_loss:.4f})"
                )
                stop_training = True

        # ------------------------------------------------------------------
        # Periodic WOSAC realism check (opt-in, own cadence)
        # ------------------------------------------------------------------
        if wosac_eval and (epoch % wosac_eval_frequency == 0 or stop_training):
            wosac_score = run_wosac_eval(policy, wosac_vecenv, wosac_evaluator, wosac_args)
            if wosac_score is not None:
                if wosac_score > best_wosac_score:
                    best_wosac_score = wosac_score
                    val_patience_counter = 0  # WOSAC improvement also resets early-stopping patience
                wandb.log({"wosac/best_realism_meta_score": best_wosac_score})

        print(f"Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}  best={best_avg_loss:.4f}")

        # Periodic checkpoint save (overwrites previous)
        if (epoch + 1) % checkpoint_save_frequency == 0:
            periodic_metrics = {
                "num_maps": num_maps,
                "val_accuracy": last_val_accuracy,
                "train_accuracy": last_train_accuracy,
                "train_loss": last_train_loss,
                "val_loss": last_val_loss,
                "epoch": epoch + 1,
                "wosac_realism_score": best_wosac_score if wosac_eval else None,
            }
            save_checkpoint(checkpoint_path, policy, periodic_metrics)
            print(f"  [checkpoint] saved at epoch {epoch + 1} -> {checkpoint_path}")

        if stop_training:
            break

        # Hard floor on train loss (original safety-net criterion)
        if avg_loss < 0.001:
            print(f"Early stopping at epoch {epoch + 1}: train loss below threshold")
            break

    # Final validation pass so saved metrics always reflect the last weights
    final_val_metrics = evaluate(policy, val_dataloader, device, distiller=val_distiller)
    last_val_loss = final_val_metrics["loss"]
    last_val_accuracy = final_val_metrics["accuracy"]

    # ------------------------------------------------------------------
    # Save checkpoint: weights + performance metrics
    # ------------------------------------------------------------------
    checkpoint_metrics = {
        "num_maps": num_maps,
        "val_accuracy": last_val_accuracy,
        "train_accuracy": last_train_accuracy,
        "train_loss": last_train_loss,
        "val_loss": last_val_loss,
        "wosac_realism_score": best_wosac_score if wosac_eval else None,
    }

    save_checkpoint(checkpoint_path, policy, checkpoint_metrics)
    wandb.save(checkpoint_path, base_path=".")
    print(
        f"Saved final checkpoint: {checkpoint_path}\n"
        f"  num_maps={num_maps}  val_acc={last_val_accuracy:.4f}  val_loss={last_val_loss:.4f}  "
        f"  train_acc={last_train_accuracy:.4f}  train_loss={last_train_loss:.4f}"
    )
    wandb.summary["best_avg_loss"] = best_avg_loss
    wandb.summary["best_val_loss"] = best_val_loss
    if wosac_eval:
        wandb.summary["best_wosac_realism_score"] = best_wosac_score
    wandb.summary.update({"checkpoint_metrics/" + k: v for k, v in checkpoint_metrics.items()})

    save_action_distribution_plot(
        policy,
        dataset,
        dynamics_model,
        num_maps=num_maps,
        run_id=run.id,
        device=device,
    )

    # Visual sanity check rollout
    # On train maps
    #try:
    #    record_rollout_video(policy, dynamics_model, device)
    #except Exception as e:
    #    print(f"Video recording failed (non-fatal): {e}")

    env.close()
    val_env.close()
    if wosac_vecenv is not None:
        wosac_vecenv.close()
    wandb.finish()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="BC policy training")
    sub = parser.add_subparsers(dest="mode", required=True)

    for name, help_text in [
        ("train", "Single training run"),
        ("multi", "Sequentially train one run per value in NUM_MAPS_SWEEP"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--dynamics", choices=["classic", "delta_local"], default="delta_local")
        p.add_argument("--seed", type=int, default=1337, help="Seed for reproducibility (weight init, data shuffling)")
        p.add_argument("--wosac-eval", action="store_true", help="Periodically score the policy with WOSAC realism metrics")
        p.add_argument(
            "--wosac-eval-frequency",
            type=int,
            default=500,
            help="Epochs between WOSAC realism checks (only used with --wosac-eval)",
        )
        if name == "train":
            p.add_argument("--map-dir", type=str, default=None, help="Override map_dir")
            p.add_argument("--num-maps", type=int, default=None, help="Override num_maps")
            p.add_argument(
                "--num-agents",
                type=int,
                default=None,
                help="Override num_agents (concurrently loaded agents; bounds samples per resample)",
            )
            p.add_argument("--val-patience", type=int, default=None, help="Override val_patience")
            p.add_argument("--teacher-labels", type=str, default=None, help="SMART label cache (train maps)")
            p.add_argument("--teacher-val-labels", type=str, default=None, help="SMART label cache (val maps)")
            p.add_argument("--alpha", type=float, default=0.0, help="Weight of hard expert labels in [0, 1]")
            p.add_argument("--tau", type=float, default=1.0, help="Teacher softmax temperature")
            p.add_argument("--topk", type=int, default=64, help="Teacher tokens kept per step")
            p.add_argument("--t-min", type=int, default=None, help="First step using teacher labels")
            p.add_argument(
                "--min-step",
                type=int,
                default=0,
                help="Drop expert samples with t < min-step from BC training/validation (e.g. SMART's unreliable window)",
            )
            p.add_argument("--model", type=str, default="default", help="Which model to train")
        if name == "multi":
            p.add_argument("--map-dir", type=str, default=None, help="Override map_dir for all runs")

    p = sub.add_parser("finetune", help="CAT-K closed-loop finetuning of a BC checkpoint (delta_local only)")
    p.add_argument("--dynamics", choices=["delta_local"], default="delta_local")
    p.add_argument("--seed", type=int, default=1337, help="Seed for reproducibility (weight init, data shuffling)")
    p.add_argument("--wosac-eval", action="store_true", help="Periodically score the policy with WOSAC realism metrics")
    p.add_argument(
        "--wosac-eval-frequency",
        type=int,
        default=500,
        help="Epochs between WOSAC realism checks (only used with --wosac-eval)",
    )
    p.add_argument("--ckpt", type=str, required=True, help="BC checkpoint to finetune")
    p.add_argument("--map-dir", type=str, default=None, help="Override map_dir")
    p.add_argument("--num-maps", type=int, default=None, help="Override num_maps")
    p.add_argument("--lr", type=float, default=None, help="Override learning_rate (catk uses 5e-5)")
    p.add_argument("--top-k", type=int, default=32, help="CAT-K: joint actions considered per step")
    p.add_argument("--max-dev", type=float, default=None, help="Drop samples further than this [m] from GT")
    p.add_argument("--model", type=str, default="default", help="Which model to train")

    return parser.parse_args()


if __name__ == "__main__":
    import sys

    args = parse_args()
    sys.argv = sys.argv[:1]  # strip before load_config sees them

    if args.mode == "train":
        train(
            dynamics_model=args.dynamics,
            map_dir=args.map_dir,
            num_maps_override=args.num_maps,
            num_agents_override=args.num_agents,
            teacher_labels=args.teacher_labels,
            teacher_val_labels=args.teacher_val_labels,
            alpha=args.alpha,
            tau=args.tau,
            topk=args.topk,
            t_min=args.t_min,
            min_step=args.min_step,
            model=BCMixerPolicy if args.model == "BCMixerPolicy" else BCPolicy,
            seed=args.seed,
            wosac_eval=args.wosac_eval,
            wosac_eval_frequency=args.wosac_eval_frequency,
        )

    elif args.mode == "finetune":
        finetune(
            dynamics_model=args.dynamics,
            ckpt_path=args.ckpt,
            map_dir=args.map_dir,
            num_maps_override=args.num_maps,
            lr_override=args.lr,
            top_k=args.top_k,
            max_dev=args.max_dev,
            model=BCMixerPolicy if args.model == "BCMixerPolicy" else BCPolicy,
            seed=args.seed,
            wosac_eval=args.wosac_eval,
            wosac_eval_frequency=args.wosac_eval_frequency,
        )

    elif args.mode == "multi":
        for i, n in enumerate(NUM_MAPS_SWEEP, start=1):
            print(f"\n{'=' * 60}\nRun {i}/{len(NUM_MAPS_SWEEP)}: num_maps={n}\n{'=' * 60}")
            train(
                dynamics_model=args.dynamics,
                map_dir=args.map_dir,
                num_maps_override=n,
                seed=args.seed,
                wosac_eval=args.wosac_eval,
                wosac_eval_frequency=args.wosac_eval_frequency,
            )
