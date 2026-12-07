"""Closed-loop SMART control of PufferDrive agents through the simulator's ``delta_local`` action bins.

The simulator is used exactly as configured; SMART is just another policy. Each step the controller reads the
simulator's global agent state (in the scenario frame, i.e. the catk frame), keeps a per-agent history
(the catk logged history before the episode's first simulated step, simulated states afterwards) and outputs one
``(dx, dy, dyaw)`` bin triple per controlled agent, which the simulator executes with its own kinematic
constraints.

On the 2 Hz token grid (t % 5 == 0, from t = 10 on: SMART's first trained prediction step) it runs one
teacher-forced SMART pass over the history, samples the next 0.5 s motion token for every agent and converts it to
action bins with one of two adapters:

* ``track`` (default): the token's five 10 Hz poses are placed in the world at SMART's (token-snapped) current
  pose; every 0.1 s the action is the nearest bin to the delta from the agent's *actual* simulated pose to the next
  target, so bin quantisation / constraint errors are corrected every step.
* ``delta``: the token's five sub-step deltas are executed open loop (nearest bins), the same token -> action
  mapping as the distillation soft labels.

Before SMART's first query (episodes starting at t < 10) agents track their logged poses through the same bins.
Agents without a catk counterpart get the zero-delta action (they brake within the simulator's acceleration limit).

SMART's agent decoder only attends to past time steps, so the logits at step t are unaffected by the padding of the
not-yet-simulated future.
"""

import os
import warnings
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from pufferlib.ocean.smart import distill


AGENT_TYPES = ("veh", "ped", "cyc")  # catk agent type 0, 1, 2
ADAPTERS = ("track", "delta")
FIRST_QUERY_STEP = distill.DEFAULT_T_MIN  # SMART is not trained to predict tokens starting before t = 10
# The simulator parks removed / not-yet-spawned agents at INVALID_POSITION (-10 km from the map mean, drive.h);
# agents this far from their scene's logged centre are treated as absent from the scene.
OFF_MAP_DISTANCE = 2000.0


def sample_tokens(logits: Tensor, criterium: str = "topk_prob", num_k: int = 5, temp: float = 1.0) -> Tensor:
    """catk's ``topk_prob`` sampling (sample among the top-k tokens by softmax(logits / temp)) or ``argmax``."""
    if criterium == "argmax":
        return logits.argmax(-1)
    if criterium != "topk_prob":
        raise ValueError(f"Unsupported sampling criterium {criterium!r} (use 'topk_prob' or 'argmax')")
    top_l, top_i = logits.topk(num_k, dim=-1)
    choice = torch.multinomial(torch.softmax(top_l / temp, dim=-1), 1)
    return top_i.gather(-1, choice).squeeze(-1)


class CatkSceneLoader:
    """PufferDrive scenario id -> catk cached scenario (or None), via a mapping CSV and/or ``<catk_dir>/<id>.pkl``."""

    def __init__(self, catk_dir: str | None = None, mapping: str | None = None):
        if catk_dir is None and mapping is None:
            raise ValueError("SMART needs the catk cached scenarios: set a catk dir and/or a mapping CSV")
        self.catk_dir = catk_dir
        self.mapping = distill.load_mapping(mapping, catk_dir) if mapping else {}

    def __call__(self, scenario_id: str) -> dict | None:
        path = self.mapping.get(scenario_id)
        if path is None and self.catk_dir is not None:
            path = os.path.join(self.catk_dir, f"{scenario_id}.pkl")
        return distill.load_catk_scenario(path) if path and os.path.exists(path) else None


class SMARTSimController:
    """Token -> ``delta_local`` action-bin adapter driving every simulator-controlled agent with SMART.

    Either drive it explicitly (``reset(driver, scenarios)`` after ``env.reset()``, then ``act(driver)`` before each
    ``env.step``) or call :meth:`policy_actions` before every step, which also detects episode resets (Python reset,
    the simulator's automatic resets and map resampling) and loads the catk scenarios with ``scene_loader``.
    """

    def __init__(self, model, sampling=None, device="cpu", adapter="track", scene_loader=None, dt: float = 0.1):
        if adapter not in ADAPTERS:
            raise ValueError(f"adapter must be one of {ADAPTERS}")
        self.model, self.device, self.adapter, self.dt = model, device, adapter, dt
        self.sampling = sampling or {"criterium": "topk_prob", "num_k": 5, "temp": 1.0}
        self.scene_loader = scene_loader
        self.bins = distill.delta_local_bins()
        tp = model.token_processor
        # [n_type, n_token, 5, 3] nearest bins of every token's sub-steps (delta adapter)
        self.tables = torch.stack(
            [distill.token_bin_indices(getattr(tp, f"agent_token_all_{k}"), self.bins) for k in AGENT_TYPES]
        ).to(device)
        self.zero_action = np.array(
            [distill.nearest_bin(torch.tensor(0.0), *b).item() for b in self.bins], dtype=np.int32
        )
        self.t = None
        self._map_ids = None
        self._warned = set()

    # ------------------------------------------------------------------ episode bookkeeping

    def reset(self, driver, scenarios: Sequence[dict | None]):
        """Match each env's simulator agents to its catk scenario (call at the episode's first step)."""
        state = driver.get_global_agent_state()
        offsets = driver.agent_offsets
        self.init_steps = self.t = int(driver.init_steps)
        self._map_ids = driver.map_ids
        n, S = len(state["id"]), distill.SHIFT
        self.num_agents = n
        self.plan = np.broadcast_to(self.zero_action, (n, S, 3)).copy()  # delta adapter
        self.targets = np.zeros((n, S, 3), dtype=np.float64)  # track adapter: world (x, y, heading) per sub-step
        self.active = np.zeros(n, dtype=bool)  # has a SMART action for the current token
        self.query_t = None
        self.envs = []
        self.stats = {
            "agents": n,
            "smart_agents": 0,
            "missing_in_catk": 0,
            "envs_without_catk": 0,
            "invalid_token_queries": 0,
        }
        for e, scenario in enumerate(scenarios):
            rows = np.arange(offsets[e], offsets[e + 1])
            if scenario is None:
                self.stats["envs_without_catk"] += 1
                continue
            scene, missing = distill.match_scene(scenario, state["id"][rows])
            self.stats["missing_in_catk"] += len(missing)
            if scene is None:
                continue
            index = {int(i): j for j, i in enumerate(scene["agent"]["id"].tolist())}
            keep = np.array([int(i) in index for i in state["id"][rows]])
            agent = scene["agent"]
            logged = agent["valid_mask"]
            self.envs.append(
                {
                    "scene": scene,
                    "center": agent["position"][..., :2][logged].mean(0)
                    if logged.any()
                    else torch.zeros(2),  # keeps the logged trajectories (used before the first SMART query)
                    "rows": rows[keep],
                    "idx": torch.tensor([index[int(i)] for i in state["id"][rows[keep]]], dtype=torch.long),
                    # SMART history: logged before init_steps, overwritten with simulated states as they happen.
                    "pos": agent["position"].clone().float(),
                    "head": agent["heading"].clone().float(),
                    "vel": agent["velocity"].clone().float(),
                    "valid": agent["valid_mask"].clone(),
                }
            )
            self.stats["smart_agents"] += int(keep.sum())

    def _needs_reset(self, driver) -> bool:
        if self.t is None or driver.tick == 0 or driver.map_ids is not self._map_ids:
            return True  # first call, Python reset, or new map batch (resampling / viewer map cycling)
        n_steps = int(driver.episode_length) - 1 - self.init_steps
        return bool(driver.async_resets) and self.t - self.init_steps >= n_steps  # simulator auto-reset

    def policy_actions(self, driver) -> np.ndarray:
        """Action bins [num_agents, 3] for the driver's current state; handles episode boundaries."""
        if self._needs_reset(driver):
            if self.scene_loader is None:
                raise ValueError("policy_actions needs a scene_loader")
            scenes = []
            for sid in driver.scenario_ids:
                scene = self.scene_loader(sid)
                if scene is None and sid not in self._warned:
                    self._warned.add(sid)
                    warnings.warn(f"SMART: no catk scenario for {sid}; its agents get the zero action")
                scenes.append(scene)
            self.reset(driver, scenes)
        return self.act(driver)

    # ------------------------------------------------------------------ stepping

    def _record(self, state):
        t = self.t
        self.on_map = np.zeros(self.num_agents, dtype=bool)
        for env in self.envs:
            idx, rows = env["idx"], env["rows"]
            pos, head, vel, valid = env["pos"], env["head"], env["vel"], env["valid"]
            xy = torch.from_numpy(np.stack([state["x"][rows], state["y"][rows]], axis=-1)).float()
            on_map = (xy - env["center"]).norm(dim=-1) < OFF_MAP_DISTANCE
            self.on_map[rows] = on_map.numpy()
            pos[idx, t, :2] = xy
            head[idx, t] = torch.from_numpy(state["heading"][rows]).float()
            if t > self.init_steps:
                prev_ok = valid[idx, t - 1]
                vel[idx, t] = torch.where(prev_ok[:, None], (xy - pos[idx, t - 1, :2]) / self.dt, 0.0)
            valid[idx, t] = on_map
            # Pad the future with the current state (not attended to by the causal decoder).
            pos[idx, t + 1 :] = pos[idx, t : t + 1]
            head[idx, t + 1 :] = head[idx, t : t + 1]
            vel[idx, t + 1 :] = vel[idx, t : t + 1]
            valid[idx, t + 1 :] = on_map[:, None]

    def _follow_log(self):
        """Before SMART's first query: next target = the logged pose at t + 1 (zero action where not logged)."""
        self.active[:] = False
        for env in self.envs:
            agent, idx, rows = env["scene"]["agent"], env["idx"], env["rows"]
            ok = agent["valid_mask"][idx, self.t + 1].numpy()
            self.targets[rows, 0, :2] = agent["position"][idx, self.t + 1, :2].double().numpy()
            self.targets[rows, 0, 2] = agent["heading"][idx, self.t + 1].double().numpy()
            self.active[rows] = ok

    @torch.no_grad()
    def _query(self):
        self.active[:] = False
        self.query_t = self.t
        if not self.envs:
            return
        scenes = []
        for env in self.envs:
            scene = dict(env["scene"])
            agent = dict(scene["agent"])
            agent.update(position=env["pos"].clone(), heading=env["head"].clone(), velocity=env["vel"].clone())
            agent["valid_mask"] = env["valid"].clone()
            scene["agent"] = agent
            scenes.append(scene)
        batch, tokenized_agent, logits = distill.teacher_forward(self.model, scenes, self.device)
        j = distill.grid_index_for_step(self.t, 0)
        if j >= logits.shape[1]:
            return
        tokens = sample_tokens(logits[:, j], **self.sampling)  # [n_agent_total]
        valid = tokenized_agent["valid_mask"][:, j].cpu().numpy()

        # delta adapter: the token's sub-step deltas as bins
        types = tokenized_agent["type"].long().clamp(max=len(AGENT_TYPES) - 1)
        plan = self.tables[types, tokens].cpu().numpy()  # [n_agent_total, 5, 3]

        # track adapter: the token's sub-step poses placed at SMART's (token-snapped) current pose
        ar = torch.arange(len(tokens), device=tokens.device)
        center, heading = distill.contour_to_pose(tokenized_agent["token_traj_all"][ar, tokens])  # [n,6,2], [n,6]
        anchor_pos, anchor_head = tokenized_agent["gt_pos"][:, j], tokenized_agent["gt_heading"][:, j]
        cos, sin = anchor_head.cos()[:, None], anchor_head.sin()[:, None]
        c = center[:, 1:]
        world = (
            torch.stack(
                [
                    anchor_pos[:, None, 0] + cos * c[..., 0] - sin * c[..., 1],
                    anchor_pos[:, None, 1] + sin * c[..., 0] + cos * c[..., 1],
                    anchor_head[:, None] + heading[:, 1:],
                ],
                dim=-1,
            )
            .double()
            .cpu()
            .numpy()
        )  # [n_agent_total, 5, 3]

        ptr = batch["agent"].ptr.cpu().numpy()
        for e, env in enumerate(self.envs):
            src = ptr[e] + env["idx"].numpy()
            rows, ok = env["rows"], valid[src]
            self.plan[rows] = np.where(ok[:, None, None], plan[src], self.zero_action)
            self.targets[rows] = world[src]
            self.active[rows] = ok
            self.stats["invalid_token_queries"] += int((~ok).sum())

    def act(self, driver) -> np.ndarray:
        """Record the current simulator state and return the action bins [num_agents, 3] for this step."""
        state = driver.get_global_agent_state()
        if self.t >= distill.NUM_STEPS - 1:  # past the logged horizon: nothing left to predict
            self.t += 1
            return np.broadcast_to(self.zero_action, (self.num_agents, 3)).copy()
        self._record(state)
        if self.t >= FIRST_QUERY_STEP and self.t % distill.SHIFT == 0:
            self._query()
        if self.query_t is None:
            self._follow_log()
            k, adapter = 0, "track"
        else:
            k, adapter = self.t - self.query_t, self.adapter
        self.t += 1
        if adapter == "delta":
            actions = self.plan[:, k].copy()
            actions[~self.on_map] = self.zero_action
            return actions
        xy = torch.from_numpy(np.stack([state["x"], state["y"]], axis=-1).astype(np.float64))
        target = torch.from_numpy(self.targets[:, k])
        delta = distill.relative_pose(
            xy, torch.from_numpy(state["heading"].astype(np.float64)), target[:, :2], target[:, 2]
        )
        actions = np.stack(
            [distill.nearest_bin(delta[:, h], *b).numpy() for h, b in enumerate(self.bins)], axis=-1
        ).astype(np.int32)
        actions[~(self.active & self.on_map)] = self.zero_action
        return actions
