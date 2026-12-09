"""Standalone evaluator for checkpoint benchmarking."""

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import pufferlib
import pufferlib.pytorch


class StepRecorder:
    """Un-aggregated per-step, per-agent diagnostics collected during CheckpointEvaluator.rollout.

    Each row is one (step, agent) pair aligned with the observation the policy acted on at that step:
    NaviPID tracking errors, per-sample KL to the PID / BC anchors (as in training, before lambda and
    weights are applied), and the per-sample KL weights. reward/terminal/truncated are the outcome of the
    step's action. Rows after an agent's first terminal/truncation are dropped.
    """

    def __init__(self, driver, train_config, bc_anchor=None):
        from pufferlib.ocean.drive.drive import NAVI_PID_DIAGNOSTIC_NAMES, RegMode

        self.driver = driver
        self.bc_anchor = bc_anchor
        self.diag_names = NAVI_PID_DIAGNOSTIC_NAMES
        self.pid_slice = driver.pid_target_slice
        self.smearing = float(driver.pid_anchor_smearing)
        self.pid_masked_heads = (0,) if getattr(driver, "pid_mask_long_actions", False) else ()
        self.bc_masked_heads = (1, 2) if getattr(driver, "bc_mask_lat_actions", False) else ()
        self.adaptive = bool(train_config.get("adaptive_weight_reg", False)) and driver.extra_value_components == 3
        self.adv_adaptive = bool(train_config.get("adv_adaptive_weight_reg", False)) and bc_anchor is not None
        joint = driver.reg_mode == RegMode.KL_JOINT_ANCHOR
        self.prior_weights = torch.tensor(
            [float(driver.lambda_kl_bc_value) if joint else 1.0, float(driver.lambda_kl_pid_value) if joint else 1.0]
        )
        self.gamma = float(train_config["gamma"])
        self.gae_lambda = float(train_config["gae_lambda"])
        self.adv_temperature = float(train_config.get("adv_adaptive_temperature", 1.0))
        self.adv_ratio_clip = float(train_config.get("adv_adaptive_ratio_clip", 10.0))
        if self.adaptive:
            self.weight_source = "adaptive_weight_reg"
        elif self.adv_adaptive:
            self.weight_source = "adv_adaptive_weight_reg"
        else:
            self.weight_source = "fixed"
        self.start()

    def start(self):
        self.steps = defaultdict(list)

    @torch.no_grad()
    def record(self, obs, logits, values, action):
        """Record one step. obs is the raw observation tensor (including PID targets)."""
        n = obs.shape[0]
        nan = torch.full((n,), float("nan"), device=obs.device)
        row = {name: col for name, col in zip(self.diag_names, self.driver.get_navi_pid_diagnostics().T)}
        row["value"] = values[..., 0].reshape(n).float()
        row["lambda_reg"] = obs[:, self.driver.lambda_obs_idx].float()

        discrete = not isinstance(logits, torch.distributions.Normal)
        heads = list(logits) if isinstance(logits, (list, tuple)) else [logits]
        actions = action.reshape(n, -1).long() if discrete else None
        if discrete:
            log_p = [torch.log_softmax(h.reshape(n, -1).float(), dim=-1) for h in heads]
            logprob = sum(lp.gather(1, actions[:, i : i + 1]).squeeze(1) for i, lp in enumerate(log_p))
            row["logprob"] = logprob
            row["policy_entropy"] = sum(pufferlib.pytorch.entropy(lp) for lp in log_p)
            for i in range(actions.shape[1]):
                row[f"action_{i}"] = actions[:, i]

        pid_valid = torch.zeros(n, dtype=torch.bool, device=obs.device)
        row["kl_pid"] = row["pid_logratio"] = nan
        if self.pid_slice is not None and discrete:
            from pufferlib.pufferl import _pid_action_logprob

            targets = obs[:, self.pid_slice].long()
            pid_valid = (targets >= 0).all(dim=-1)
            safe_targets = targets.masked_fill(~pid_valid[:, None], 0)
            kl_pid = torch.zeros(n, device=obs.device)
            for h, lp in enumerate(log_p):
                if h in self.pid_masked_heads:
                    continue
                q = F.one_hot(safe_targets[:, h], num_classes=lp.shape[-1]).float()
                q = pufferlib.pytorch.smear_categorical_targets(q, self.smearing)
                kl_pid += (torch.special.xlogy(q, q) - q * lp).sum(-1)  # KL(q_pid || p), as in training
            row["kl_pid"] = kl_pid.masked_fill(~pid_valid, float("nan"))
            pid_logprob = _pid_action_logprob(
                targets,
                pid_valid,
                actions,
                [lp.shape[-1] for lp in log_p],
                self.smearing,
                self.pid_masked_heads,
                torch.stack([lp.gather(1, actions[:, h : h + 1]).squeeze(1) for h, lp in enumerate(log_p)], dim=-1),
            )
            row["pid_logratio"] = (pid_logprob - logprob).masked_fill(~pid_valid, float("nan"))
            row["pid_agree"] = (actions == targets).all(dim=-1) & pid_valid
            for i in range(targets.shape[1]):
                row[f"pid_target_{i}"] = targets[:, i]
        row["pid_valid"] = pid_valid

        row["kl_bc"] = row["bc_logratio"] = nan
        if self.bc_anchor is not None and discrete:
            driver = self.driver
            bc_obs = obs.clone()
            bc_obs[:, driver.lambda_obs_idx] = 0.0
            bc_obs[:, driver.reward_veh_obs_idx] = -1.0
            bc_obs[:, driver.reward_offroad_obs_idx] = -1.0
            bc_obs[:, driver.reward_goal_obs_idx] = 1.0
            anchor_logits = self.bc_anchor.get_action_dist_logits(driver._prepare_bc_anchor_observations(bc_obs))
            kl_bc = torch.zeros(n, device=obs.device)
            bc_logprob = torch.zeros(n, device=obs.device)
            for h, lp in enumerate(log_p):
                if h in self.bc_masked_heads:  # masked heads drop out of the KL and the log-ratio
                    bc_logprob += lp.gather(1, actions[:, h : h + 1]).squeeze(1)
                    continue
                anchor_lp = torch.log_softmax(anchor_logits[h].float(), dim=-1)
                kl_bc += F.kl_div(lp, anchor_lp, reduction="none", log_target=True).sum(-1)  # KL(anchor || p)
                bc_logprob += anchor_lp.gather(1, actions[:, h : h + 1]).squeeze(1)
            row["kl_bc"] = kl_bc
            row["bc_logratio"] = bc_logprob - logprob

        if self.adaptive:
            from pufferlib.pufferl import _adaptive_regularization_weights

            weights = _adaptive_regularization_weights(values[..., 1:4].float(), pid_valid)
            row["w_bc"], row["w_pid"], row["w_stab"] = weights[:, 0], weights[:, 1], weights[:, 2]
        elif not self.adv_adaptive:  # adv-adaptive weights need advantages; computed in finalize
            row["w_bc"] = torch.full_like(nan, self.prior_weights[0].item()) if self.bc_anchor is not None else nan
            row["w_pid"] = torch.full_like(nan, self.prior_weights[1].item()).masked_fill(~pid_valid, float("nan"))

        for key, value in row.items():
            self.steps[key].append(value.cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value))

    def record_outcome(self, rewards, terminals, truncations):
        self.steps["reward"].append(np.asarray(rewards, dtype=np.float32).reshape(-1).copy())
        self.steps["terminal"].append(np.asarray(terminals).reshape(-1).astype(bool))
        self.steps["truncated"].append(np.asarray(truncations).reshape(-1).astype(bool))

    def _advantage_adaptive_weights(self, cols, alive):
        """Post-hoc adv_adaptive_weight_reg weights. Advantages use full-episode GAE (ratio = 1 on-policy) with
        training's reward clamp, normalised over alive samples; training instead uses bptt-horizon segments and
        per-minibatch normalisation, so this is an approximation."""
        from pufferlib.pufferl import _advantage_adaptive_regularization_weights

        values, rewards = cols["value"], np.clip(cols["reward"], -1, 1)
        dones = (cols["terminal"] | cols["truncated"]).astype(np.float32)
        adv = np.zeros_like(values)
        last = np.zeros(values.shape[1], dtype=np.float32)
        for t in range(values.shape[0] - 2, -1, -1):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * values[t + 1] * nonterminal - values[t]
            last = delta + self.gamma * self.gae_lambda * last * nonterminal
            adv[t] = last
        valid = adv[alive]
        adv = (adv - valid.mean()) / (valid.std() + 1e-8) if valid.size else adv
        pid_valid = torch.as_tensor(cols["pid_valid"].reshape(-1))
        weights = _advantage_adaptive_regularization_weights(
            torch.as_tensor(adv.reshape(-1)),
            torch.as_tensor(cols["bc_logratio"].reshape(-1)),
            torch.as_tensor(np.nan_to_num(cols["pid_logratio"]).reshape(-1)),
            pid_valid,
            self.prior_weights,
            self.adv_temperature,
            self.adv_ratio_clip,
        ).numpy()
        cols["advantage"] = adv
        cols["w_bc"] = weights[:, 0].reshape(values.shape)
        cols["w_pid"] = np.where(pid_valid.numpy(), weights[:, 1], np.nan).reshape(values.shape)

    def finalize(self, scene_offset=0):
        """Return the recorded rollout as flat column arrays (one entry per alive step/agent) and reset."""
        if not self.steps:
            return {}
        cols = {key: np.stack(value) for key, value in self.steps.items()}  # [T, N]
        num_steps, num_agents = cols["value"].shape
        done = cols["terminal"] | cols["truncated"]
        alive = np.ones_like(done)
        alive[1:] = ~np.logical_or.accumulate(done, axis=0)[:-1]
        if self.adv_adaptive:
            self._advantage_adaptive_weights(cols, alive)

        offsets = np.asarray(self.driver.agent_offsets)
        env_idx = np.searchsorted(offsets, np.arange(num_agents), side="right") - 1
        cols["step"] = np.broadcast_to(np.arange(num_steps, dtype=np.int16)[:, None], (num_steps, num_agents))
        cols["agent"] = np.broadcast_to(np.arange(num_agents, dtype=np.int32), (num_steps, num_agents))
        cols["scene_idx"] = np.broadcast_to((scene_offset + env_idx).astype(np.int32), (num_steps, num_agents))
        cols["agent_in_scene"] = np.broadcast_to(
            (np.arange(num_agents) - offsets[env_idx]).astype(np.int16), (num_steps, num_agents)
        )
        out = {}
        for key, value in cols.items():
            value = value[alive]
            if value.dtype == np.float64:
                value = value.astype(np.float32)
            elif value.dtype == np.int64:
                value = value.astype(np.int16)
            out[key] = value
        self.start()
        return out


class CheckpointEvaluator:
    """Runs policy rollouts in a puffer environment.

    The caller is responsible for constructing the config and environment
    with the desired control_mode, goal_behavior, etc. This class just
    handles the rollout loop.
    """

    def __init__(self, configs):
        self.configs = configs

    def rollout(self, env, policy=None, render_env_idx=None, view_mode=None, deterministic=False, recorder=None):
        """Run a single rollout and return the per-env info logs.

        Args:
            policy: The policy to evaluate.
            env: A puffer vecenv, already configured.
            render_env_idx: If not None, render this env index each step.
                The env's render_mode should be set to 1 (headless/ffmpeg)
                or 0 (window) accordingly.
            view_mode: RenderView enum value. Defaults to FULL_SIM_STATE.
            recorder: Optional StepRecorder; receives every step (requires a policy).
        """
        from pufferlib.ocean.drive.drive import RenderView

        if view_mode is None:
            view_mode = RenderView.FULL_SIM_STATE

        driver = env.driver_env
        num_agents = env.observation_space.shape[0]
        device = self.configs["train"]["device"]

        obs, info = env.reset()
        terminals = np.zeros((num_agents, 1), dtype=bool)

        if policy:
            state = {}
            if self.configs["train"]["use_rnn"]:
                state = dict(
                    lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                    lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
                )

        if recorder is not None:
            if policy is None:
                raise ValueError("StepRecorder requires a policy")
            recorder.start()
        raw_policy = getattr(policy, "module", policy)
        # Mirror training: policies that do not consume the PID targets never see them.
        hide_pid_targets = driver.pid_target_slice is not None and not getattr(raw_policy, "uses_pid_targets", False)
        # forward_eval drops extra value components on feed-forward policies; the recorder needs them.
        full_values = recorder is not None and driver.extra_value_components > 0 and not state

        info_list = []
        for time_idx in range(env.episode_length):
            if render_env_idx is not None:
                cur = driver.agent_offsets[render_env_idx]
                nxt = driver.agent_offsets[render_env_idx + 1]
                render_env_done = terminals[cur:nxt].all()
                if not render_env_done:
                    driver.render(view_mode=view_mode, env_idx=render_env_idx)

            with torch.no_grad():
                ob_tensor = torch.as_tensor(obs).to(device)
                if policy:
                    policy_obs = ob_tensor
                    if hide_pid_targets:
                        policy_obs = ob_tensor.clone()
                        policy_obs[..., driver.pid_target_slice] = 0
                    if full_values:
                        logits, value = policy.decode_actions(policy.encode_observations(policy_obs))
                    else:
                        logits, value = policy.forward_eval(policy_obs, state)

                    if deterministic:
                        # Greedy: pick highest-probability action per head
                        if isinstance(logits, torch.Tensor):
                            action = logits.argmax(dim=-1, keepdim=True).int()
                        elif isinstance(logits, torch.distributions.Normal):
                            action = logits.loc  # mean of the distribution
                        else:  # multi-discrete (list of logit tensors)
                            action = torch.stack([l.argmax(dim=-1) for l in logits], dim=-1).int()
                    else:
                        action, logprob, _ = pufferlib.pytorch.sample_logits(logits)

                    if isinstance(logits, torch.distributions.Normal):
                        action = np.clip(action, driver.action_space.low, driver.action_space.high)

                    action_np = action.cpu().numpy().reshape(env.action_space.shape)
                else:  # Take random actions
                    if driver._action_type_flag == 1:  # Continuous
                        action_np = np.random.uniform(low=-1.0, high=1.0, size=env.action_space.shape).astype(
                            env.action_space.dtype
                        )
                    else:  # Discrete
                        action_np = np.random.randint(
                            low=0,
                            high=env.action_space.shape[0],
                            size=env.action_space.shape,
                            dtype=env.action_space.dtype,
                        )

                if recorder is not None:
                    recorder.record(ob_tensor, logits, value, action)

            obs, rewards, terminals, truncated, info_list = env.step(action_np, per_env_logs=True)
            if recorder is not None:
                recorder.record_outcome(rewards, terminals, truncated)

            if truncated.all():
                break

        return info_list
