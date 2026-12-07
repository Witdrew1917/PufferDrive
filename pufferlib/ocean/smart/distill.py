"""Distil the SMART (CAT-K) next-token teacher into single-agent, single-step delta_local policies.

Overview
--------
SMART predicts, per agent, a categorical over 0.5 s motion tokens (2 Hz) expressed in the agent's
current frame. Every vehicle token is a sequence of 6 box contours at 10 Hz starting at the origin,
so it decomposes exactly into 5 consecutive ``delta_local`` actions (dx, dy, dyaw at dt = 0.1 s).

Receding-horizon labelling: to label the 10 Hz step ``t`` we query SMART with a 2 Hz history that
*ends at t* and keep only the first 0.1 s sub-step of each token. Because SMART's teacher-forced
``forward`` is causal, a single pass labels every step with the same phase ``t % 5``; five passes
label a whole scenario.

Soft labels per action head are linear in the token distribution: ``q_h = p_token @ W_h``, where
``W_h[token]`` is the two-hot encoding of that token's first sub-step on the head's bins.
"""

import csv
import os
import pickle
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor


SHIFT = 5  # 10 Hz steps per SMART token
NUM_STEPS = 91  # 10 Hz steps per scenario (catk and PufferDrive)
DEFAULT_T_MIN = 10  # unsliced logit j=0 is never trained by SMART -> first reliable query step is 10

# ---------------------------------------------------------------------------
# Token -> delta_local actions
# ---------------------------------------------------------------------------


def contour_to_pose(contour: Tensor) -> tuple[Tensor, Tensor]:
    """[..., 4, 2] box contour (left_front, right_front, right_back, left_back) -> center, heading."""
    center = contour.mean(dim=-2)
    fwd = contour[..., 0, :] - contour[..., 3, :]
    return center, torch.atan2(fwd[..., 1], fwd[..., 0])


def wrap_angle(a: Tensor) -> Tensor:
    return (a + torch.pi) % (2 * torch.pi) - torch.pi


def relative_pose(xy: Tensor, heading: Tensor, target_xy: Tensor, target_heading: Tensor) -> Tensor:
    """[..., 3] (dx, dy, dyaw) taking pose (xy [..., 2], heading [...]) to the target pose, in the pose's frame.

    This is the inverse of the ``delta_local`` update in drive.h (xy += R(heading) (dx, dy), heading += dyaw).
    """
    d = target_xy - xy
    cos, sin = heading.cos(), heading.sin()
    dx = cos * d[..., 0] + sin * d[..., 1]
    dy = -sin * d[..., 0] + cos * d[..., 1]
    return torch.stack([dx, dy, wrap_angle(target_heading - heading)], dim=-1)


def token_substep_deltas(token_traj_all: Tensor) -> Tensor:
    """[n_token, 6, 4, 2] token contours -> [n_token, 5, 3] (dx, dy, dyaw) per 10 Hz sub-step.

    Each delta is expressed in the frame of the previous sub-step's pose, matching the
    ``delta_local`` dynamics in drive.h (x forward, y left, heading += dyaw).
    """
    center, heading = contour_to_pose(token_traj_all)  # [n_token, 6, 2], [n_token, 6]
    return relative_pose(center[:, :-1], heading[:, :-1], center[:, 1:], heading[:, 1:])


def two_hot(values: Tensor, bin_min: float, bin_max: float, num_bins: int) -> Tensor:
    """Linear-interpolation ("two-hot") encoding onto a uniform grid; preserves the mean of
    in-range values. Out-of-range values are clipped to the edge bins. Returns [..., num_bins]."""
    step = (bin_max - bin_min) / (num_bins - 1)
    pos = ((values.clamp(bin_min, bin_max) - bin_min) / step).clamp(0, num_bins - 1)
    lo = pos.floor().long().clamp(max=num_bins - 2)
    w_hi = pos - lo
    out = values.new_zeros(*values.shape, num_bins)
    out.scatter_(-1, lo.unsqueeze(-1), (1 - w_hi).unsqueeze(-1))
    out.scatter_add_(-1, (lo + 1).unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def nearest_bin(values: Tensor, bin_min: float, bin_max: float, num_bins: int) -> Tensor:
    """Hard counterpart of :func:`two_hot`: index of the nearest bin (out-of-range values clip to the edges)."""
    step = (bin_max - bin_min) / (num_bins - 1)
    return ((values - bin_min) / step).round().clamp(0, num_bins - 1).long()


def delta_local_bins() -> list[tuple[float, float, int]]:
    """(min, max, num_bins) for the dx, dy, dyaw heads, read from the compiled drive.h constants."""
    from pufferlib.ocean.drive import binding

    max_dx, max_dy, max_dyaw = 3.5, 0.1, float(np.pi / 6.0)  # DELTA_MAX_* in drive.h
    return [
        (-max_dx, max_dx, binding.NUM_DX_BINS),
        (-max_dy, max_dy, binding.NUM_DY_BINS),
        (-max_dyaw, max_dyaw, binding.NUM_YAW_BINS),
    ]


def build_bin_tables(
    token_traj_all: Tensor, bins: Sequence[tuple[float, float, int]], substep: int = 0
) -> list[Tensor]:
    """Per-head [n_token, num_bins] tables mapping a token to its sub-step action distribution."""
    deltas = token_substep_deltas(token_traj_all)[:, substep]  # [n_token, 3]
    return [two_hot(deltas[:, i], lo, hi, n) for i, (lo, hi, n) in enumerate(bins)]


def token_bin_indices(token_traj_all: Tensor, bins: Sequence[tuple[float, float, int]]) -> Tensor:
    """[n_token, 5, 3] nearest ``delta_local`` bin of every sub-step of every token (hard version of the tables)."""
    deltas = token_substep_deltas(token_traj_all)
    return torch.stack([nearest_bin(deltas[..., i], *b) for i, b in enumerate(bins)], dim=-1)


def soft_labels(topk_idx: Tensor, topk_logits: Tensor, tables: Sequence[Tensor], tau: float = 1.0) -> list[Tensor]:
    """Teacher top-K token logits [B, K] -> per-head soft labels [B, num_bins_h]."""
    p = torch.softmax(topk_logits.float() / tau, dim=-1)  # [B, K]
    return [torch.einsum("bk,bkn->bn", p, W[topk_idx.long()]) for W in tables]


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------

DEFAULT_TOKEN_PROCESSOR = {
    "map_token_file": "map_traj_token5.pkl",
    "agent_token_file": "agent_vocab_555_s2.pkl",
    "map_token_sampling": {"num_k": 1, "temp": 1.0},
    "agent_token_sampling": {"num_k": 1, "temp": 1.0},
}
DEFAULT_DECODER = {
    "hidden_dim": 128,
    "num_freq_bands": 64,
    "num_heads": 8,
    "head_dim": 16,
    "dropout": 0.1,
    "hist_drop_prob": 0.1,
    "num_map_layers": 3,
    "num_agent_layers": 6,
    "pl2pl_radius": 10,
    "pl2a_radius": 30,
    "a2a_radius": 60,
    "time_span": 30,
    "num_historical_steps": 11,
    "num_future_steps": 80,
}


def require_smart_deps() -> None:
    """Raise a helpful error if the optional SMART dependencies (``pufferlib[smart]``) are missing."""
    import importlib.util

    missing = [m for m in ("torch_geometric", "omegaconf") if importlib.util.find_spec(m) is None]
    if missing:
        raise ImportError(
            f"SMART requires {', '.join(missing)}: pip install torch_geometric omegaconf (or pip install -e '.[smart]')"
        )


def smart_model_config(hyper_parameters: dict | None = None):
    """SMART ``model_config`` namespace (token_processor, decoder) from catk Lightning ``hyper_parameters``.

    Missing values fall back to ``DEFAULT_TOKEN_PROCESSOR`` / ``DEFAULT_DECODER``.
    """
    from types import SimpleNamespace

    decoder_cfg, tp_cfg = dict(DEFAULT_DECODER), dict(DEFAULT_TOKEN_PROCESSOR)
    hp = (hyper_parameters or {}).get("model_config")
    if hp is not None:
        decoder_cfg.update({k: hp["decoder"][k] for k in DEFAULT_DECODER if k in hp["decoder"]})
        for k in ("map_token_file", "agent_token_file"):
            tp_cfg[k] = hp["token_processor"].get(k, tp_cfg[k])
    tp_cfg["map_token_sampling"] = SimpleNamespace(**tp_cfg["map_token_sampling"])
    tp_cfg["agent_token_sampling"] = SimpleNamespace(**tp_cfg["agent_token_sampling"])
    return SimpleNamespace(token_processor=tp_cfg, decoder=decoder_cfg)


def encoder_state_dict(state_dict: dict) -> dict:
    """The SMART decoder weights (``encoder.*``) of a catk Lightning ``state_dict``, without the prefix."""
    return {k[len("encoder.") :]: v for k, v in state_dict.items() if k.startswith("encoder.")}


def load_smart_teacher(checkpoint_path: str | None, device="cpu"):
    """Build the SMART teacher (``pufferlib.ocean.torch.SMART``) and load a catk Lightning checkpoint.

    The decoder config is read from the checkpoint hyper-parameters when present. Token-processor
    buffers are non-persistent and rebuilt from the vendored vocab pickles.
    """
    require_smart_deps()
    from pufferlib.ocean.torch import SMART

    ckpt = None
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = SMART(model_config=smart_model_config((ckpt or {}).get("hyper_parameters")))
    if ckpt is not None:
        model.encoder.load_state_dict(encoder_state_dict(ckpt.get("state_dict", ckpt)), strict=True)

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Receding-horizon querying
# ---------------------------------------------------------------------------

_AGENT_TIME_KEYS = ("valid_mask", "position", "heading", "velocity")
AGENT_KEYS = ("valid_mask", "role", "id", "type", "position", "heading", "velocity", "shape")


def subset_agents(scenario: dict, keep: Tensor) -> dict:
    """Copy of a catk scenario restricted to the agents in boolean mask ``keep``."""
    out = {k: v for k, v in scenario.items() if k != "agent"}
    agent = dict(scenario["agent"])
    for k in AGENT_KEYS:
        agent[k] = agent[k][keep].clone()
    agent["num_nodes"] = int(keep.sum())
    out["agent"] = agent
    return out


def match_scene(scenario: dict, sim_ids) -> tuple[dict | None, list[int]]:
    """Reduce ``scenario`` to the simulator's controlled agents (by Waymo object id).

    Returns (scene or None if no agent matches, simulator ids missing from the catk scenario).
    """
    catk_ids = scenario["agent"]["id"].tolist()
    present = set(catk_ids) & {int(i) for i in sim_ids}
    missing = [int(i) for i in sim_ids if int(i) not in present]
    if not present:
        return None, missing
    keep = torch.tensor([i in present for i in catk_ids])
    return subset_agents(scenario, keep), missing


@torch.no_grad()
def teacher_forward(teacher, scenarios: Sequence[dict], device="cpu"):
    """One batched teacher-forced SMART pass over catk scenarios (whose time tensors must be clones: the
    tokenizer edits them in place). Returns (batch, tokenized_agent, logits [n_agent_total, n_grid, n_token]);
    agents of scenario i are rows ``batch["agent"].ptr[i]:ptr[i+1]``."""
    from torch_geometric.data import Batch, HeteroData

    batch = Batch.from_data_list([HeteroData(s) for s in scenarios]).to(device)
    tokenized_map, tokenized_agent = teacher.token_processor(batch)
    pred = teacher.encoder(tokenized_map, tokenized_agent)
    return batch, tokenized_agent, pred["next_token_logits_all"]


def load_catk_scenario(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# PufferDrive map <-> catk scenario mapping
# ---------------------------------------------------------------------------

PUFFER_SCENARIO_ID_LEN = 16  # Drive.scenario_id is char[16]
_ZBIN_VERSION, _ZBIN_NUM_SECTIONS, _ZBIN_SCENARIO_ID_SIZE = 14, 4, 512  # see drive/zbin.h
MAPPING_FIELDS = ("puffer_scenario_id", "catk_scenario_id", "catk_path", "map_file")


def _cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def read_map_scenario_id(path: str) -> str:
    """Scenario id stored in a PufferDrive map binary (legacy .bin or zdrive v14 zbin), as stored on disk.

    The simulator exposes only the first ``PUFFER_SCENARIO_ID_LEN`` characters (``puffer_scenario_id``).
    """
    with open(path, "rb") as f:
        raw = f.read(8 + 4 * _ZBIN_NUM_SECTIONS)
        if len(raw) == 8 + 4 * _ZBIN_NUM_SECTIONS:
            version, n_sections = np.frombuffer(raw[:8], dtype="<u4")
            offsets = np.frombuffer(raw[8:], dtype="<u4")
            header_bytes = 8 + 4 * int(n_sections)
            is_zbin = (
                version == _ZBIN_VERSION
                and _ZBIN_NUM_SECTIONS <= n_sections <= 64
                and offsets[0] == header_bytes
                and np.all(np.diff(offsets.astype(np.int64)) >= 0)
                and offsets[-1] <= os.path.getsize(path)
            )
            if is_zbin:
                f.seek(int(offsets[0]))
                return _cstr(f.read(_ZBIN_SCENARIO_ID_SIZE))
        f.seek(0)
        return _cstr(f.read(PUFFER_SCENARIO_ID_LEN))


def puffer_scenario_id(scenario_id: str) -> str:
    return scenario_id[:PUFFER_SCENARIO_ID_LEN]


def index_catk_dirs(catk_dirs: Sequence[str]) -> dict[str, str]:
    """``{catk_scenario_id: path}`` over all ``<id>.pkl`` files; earlier directories take precedence."""
    index: dict[str, str] = {}
    for d in catk_dirs:
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".pkl"):
                    index.setdefault(e.name[:-4], e.path)
    return index


def build_scenario_mapping(
    map_dirs: Sequence[str], catk_dirs: Sequence[str]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Match every PufferDrive map (``*.bin`` in ``map_dirs``) to its catk cached scenario by scenario id.

    Both are keyed by the Waymo scenario id: map binaries store it in their header, catk names its cache
    files ``<scenario_id>.pkl``. Returns ``(matched, unmatched)`` rows (fields ``MAPPING_FIELDS``; unmatched
    rows have empty catk fields), unique per ``puffer_scenario_id`` (first map file wins).
    """
    catk = index_catk_dirs(catk_dirs)
    by_prefix: dict[str, list[str]] = {}
    for cid in catk:
        by_prefix.setdefault(puffer_scenario_id(cid), []).append(cid)

    matched, unmatched, seen = [], [], set()
    for d in map_dirs:
        for name in sorted(os.listdir(d)):
            if not name.endswith(".bin"):
                continue
            map_file = os.path.join(d, name)
            sid = read_map_scenario_id(map_file)
            pid = puffer_scenario_id(sid)
            if pid in seen:
                continue
            seen.add(pid)
            cid = sid if sid in catk else None
            if cid is None and len(by_prefix.get(pid, [])) == 1:  # id truncated in the map file
                cid = by_prefix[pid][0]
            row = {
                "puffer_scenario_id": pid,
                "catk_scenario_id": cid or "",
                "catk_path": catk[cid] if cid else "",
                "map_file": map_file,
            }
            (matched if cid else unmatched).append(row)
    return matched, unmatched


def save_mapping(path: str, rows: Sequence[dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MAPPING_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_mapping(path: str, catk_dir: str | None = None) -> dict[str, str]:
    """``{puffer_scenario_id: catk pkl path}`` from a mapping CSV.

    Uses the ``catk_path`` column if present, otherwise ``<catk_dir>/<catk_scenario_id>.pkl``.
    """
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            p = r.get("catk_path") or ""
            if not p:
                if catk_dir is None:
                    raise ValueError(f"{path} has no catk_path column; pass the catk directory")
                p = os.path.join(catk_dir, f"{r['catk_scenario_id']}.pkl")
            out[r["puffer_scenario_id"]] = p
    return out


def make_phase_shifted(scenario: dict, phase: int) -> dict:
    """Drop the first ``phase`` 10 Hz steps so query steps t ≡ phase (mod 5) land on the 2 Hz grid.

    All time-indexed agent tensors are cloned: SMART's tokenizer edits them in place.
    """
    out = {k: v for k, v in scenario.items() if k != "agent"}
    agent = {}
    for k, v in scenario["agent"].items():
        agent[k] = v[:, phase:].clone() if k in _AGENT_TIME_KEYS else (v.clone() if torch.is_tensor(v) else v)
    out["agent"] = agent
    return out


def grid_index_for_step(t: int, phase: int) -> int:
    """Unsliced logit index j whose prediction starts at 10 Hz step t (t ≡ phase mod 5)."""
    return (t - phase - SHIFT) // SHIFT


@torch.no_grad()
def label_scenarios(
    teacher,
    scenarios: Sequence[dict],
    topk: int = 64,
    t_min: int = DEFAULT_T_MIN,
    device="cpu",
) -> list[dict[str, np.ndarray]]:
    """Run 5 phase-shifted teacher-forced passes and return, per scenario, SDC labels indexed by
    the 10 Hz action step t (action t -> t+1):

        topk_idx    [91, K] int16     teacher top-K token ids
        topk_logits [91, K] float16   their logits
        soft_valid  [91]    bool      label is usable (token history valid and t >= t_min)
        sdc_id      int               Waymo object id of the SDC
    """
    n = len(scenarios)
    sdc_rows = [int(torch.where(s["agent"]["role"][:, 0])[0][0]) for s in scenarios]
    out = [
        {
            "topk_idx": np.zeros((NUM_STEPS, topk), np.int16),
            "topk_logits": np.zeros((NUM_STEPS, topk), np.float16),
            "soft_valid": np.zeros(NUM_STEPS, bool),
            "sdc_id": int(s["agent"]["id"][r]),
            "scenario_id": s.get("scenario_id", ""),
        }
        for s, r in zip(scenarios, sdc_rows)
    ]

    for phase in range(SHIFT):
        batch, tokenized_agent, logits = teacher_forward(
            teacher, [make_phase_shifted(s, phase) for s in scenarios], device
        )
        valid = tokenized_agent["valid_mask"]  # [n_agent_total, n_grid]

        ptr = batch["agent"].ptr
        sdc_global = torch.tensor([int(ptr[i]) + sdc_rows[i] for i in range(n)], device=logits.device)
        sdc_logits = logits[sdc_global]  # [n, n_grid, n_token]
        sdc_valid = valid[sdc_global]
        top_l, top_i = sdc_logits.topk(topk, dim=-1)
        top_l, top_i, sdc_valid = top_l.cpu(), top_i.cpu(), sdc_valid.cpu()

        for t in range(phase + SHIFT, NUM_STEPS - 1, SHIFT):
            j = grid_index_for_step(t, phase)
            if j >= sdc_logits.shape[1]:
                break
            for i in range(n):
                out[i]["topk_idx"][t] = top_i[i, j].numpy()
                out[i]["topk_logits"][t] = top_l[i, j].numpy()
                out[i]["soft_valid"][t] = bool(sdc_valid[i, j]) and t >= t_min
    return out


# ---------------------------------------------------------------------------
# Label cache I/O
# ---------------------------------------------------------------------------


def save_labels(cache_dir: str, labels: dict[str, np.ndarray]) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{labels['scenario_id']}.npz")
    np.savez_compressed(path, **labels)
    return path


class TeacherLabelCache:
    """Lazy lookup of cached teacher labels by scenario id."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self._cache: dict[str, dict | None] = {}

    def get(self, scenario_id: str) -> dict | None:
        if scenario_id not in self._cache:
            path = os.path.join(self.cache_dir, f"{scenario_id}.npz")
            self._cache[scenario_id] = dict(np.load(path)) if os.path.exists(path) else None
        return self._cache[scenario_id]

    def gather(self, scenario_ids: Sequence[str], agent_ids: Sequence[int], ts: Sequence[int], topk: int):
        """Teacher labels for samples. Returns (topk_idx [N,K], topk_logits [N,K], soft_valid [N])."""
        N = len(ts)
        idx = np.zeros((N, topk), np.int64)
        logit = np.zeros((N, topk), np.float32)
        valid = np.zeros(N, bool)
        for n, (sid, aid, t) in enumerate(zip(scenario_ids, agent_ids, ts)):
            lab = self.get(sid)
            if lab is None or int(lab["sdc_id"]) != int(aid):
                continue
            idx[n] = lab["topk_idx"][t, :topk]
            logit[n] = lab["topk_logits"][t, :topk]
            valid[n] = lab["soft_valid"][t]
        return torch.from_numpy(idx), torch.from_numpy(logit), torch.from_numpy(valid)


# ---------------------------------------------------------------------------
# Soft-label BC training
# ---------------------------------------------------------------------------


def load_vehicle_token_traj(agent_token_file: str = "agent_vocab_555_s2.pkl") -> Tensor:
    """Vehicle token contours [n_token, 6, 4, 2] from the vendored SMART vocabulary."""
    path = os.path.join(os.path.dirname(__file__), "tokens", agent_token_file)
    with open(path, "rb") as f:
        return torch.tensor(pickle.load(f)["token_all"]["veh"], dtype=torch.float32)


class Distiller:
    """Joins cached SMART labels onto PufferDrive expert data and computes the distillation loss.

    loss = mean_b[ soft_valid_b * ((1-alpha) * CE(q_b, pi_b) + alpha * NLL_hard_b)
                 + (1 - soft_valid_b) * NLL_hard_b ],   averaged over the action heads.
    """

    def __init__(self, cache_dir: str, alpha=0.0, tau=1.0, topk=64, t_min=DEFAULT_T_MIN, bins=None):
        self.cache = TeacherLabelCache(cache_dir)
        self.alpha, self.tau, self.topk, self.t_min = alpha, tau, topk, t_min
        self.tables = build_bin_tables(load_vehicle_token_traj(), bins or delta_local_bins())

    def to(self, device):
        self.tables = [W.to(device) for W in self.tables]
        return self

    def build_dataset(self, driver_env):
        """TensorDataset(obs, hard_actions, topk_idx, topk_logits, soft_valid) for the last
        ``driver_env._prepare_human_data()`` call. Returns (dataset, fraction_with_teacher_label)."""
        from torch.utils.data import TensorDataset

        index = driver_env.expert_sample_index
        tidx, tlogits, valid = self.cache.gather(index["scenario_id"], index["agent_id"], index["t"], self.topk)
        valid &= torch.from_numpy(index["t"] >= self.t_min)
        dataset = TensorDataset(
            driver_env.expert_observations_full.float(),
            driver_env.expert_actions_discrete.long(),
            tidx,
            tlogits,
            valid,
        )
        return dataset, valid.float().mean().item()

    def _terms(self, policy, obs, actions, tidx, tlogits, valid):
        logp = [torch.log_softmax(lg.float(), dim=-1) for lg in policy.get_action_dist_logits(obs)]
        q = soft_labels(tidx, tlogits, self.tables, self.tau)
        soft_ce = torch.stack([-(qh * lp).sum(-1) for qh, lp in zip(q, logp)]).mean(0)
        hard_nll = torch.stack(
            [-lp.gather(-1, actions[:, h : h + 1].long()).squeeze(-1) for h, lp in enumerate(logp)]
        ).mean(0)
        return logp, q, soft_ce, hard_nll

    def loss(self, policy, obs, actions, tidx, tlogits, valid):
        _, _, soft_ce, hard_nll = self._terms(policy, obs, actions, tidx, tlogits, valid)
        per_sample = torch.where(valid, (1 - self.alpha) * soft_ce + self.alpha * hard_nll, hard_nll)
        return per_sample.mean()

    @torch.no_grad()
    def metrics(self, policy, obs, actions, tidx, tlogits, valid, head_names=("dx", "dy", "dyaw")):
        logp, q, soft_ce, hard_nll = self._terms(policy, obs, actions, tidx, tlogits, valid)
        out = {"hard_nll": hard_nll.mean().item(), "teacher_coverage": valid.float().mean().item()}
        if not valid.any():
            return out
        out["teacher_ce"] = soft_ce[valid].mean().item()
        for name, qh, lp, h in zip(head_names, q, logp, range(len(q))):
            qv, lv = qh[valid], lp[valid]
            ent = -(qv * qv.clamp_min(1e-12).log()).sum(-1)
            out[f"teacher_kl_{name}"] = (-(qv * lv).sum(-1) - ent).mean().item()
            out[f"teacher_agree_{name}"] = (qv.argmax(-1) == lv.argmax(-1)).float().mean().item()
            out[f"teacher_vs_expert_agree_{name}"] = (qv.argmax(-1) == actions[valid, h]).float().mean().item()
        return out
