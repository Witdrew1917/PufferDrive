"""PufferDrive config for nuPlan co-simulation: checkpoint config loading and the forced co-sim contract."""

import ast
import configparser
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Optional


REPO_DIR = Path(__file__).resolve().parents[4]
NUPLAN_EVAL_INI = Path(__file__).with_name("nuplan_eval.ini")

# Not tunable: pufferlib/ocean/drive/drive_cosim.h requires a single policy-driven SDC whose episode never ends,
# resets, stops or removes it while nuPlan is still simulating; the other objects are partner slots written by
# the planner. goal_behavior = GENERATE_NEW keeps the ego driving past the route-end goal.
COSIM_ENV_OVERRIDES = {
    "control_mode": "control_sdc_only",
    "init_mode": "create_all_valid",  # create_only_controlled would drop the partner slots
    "max_controlled_agents": 1,
    "num_agents": 1,
    "sdc_controller": "policy",
    "non_sdc_controller": "static",
    "non_vehicle_controller": "static",
    "termination_mode": 0,
    "goal_behavior": 1,
    "collision_behavior": 0,
    "offroad_behavior": 0,
    "num_maps": 1,
    "resample_frequency": 0,
    "async_resets": False,
    "init_steps": 0,
}
GOAL_STOP = 2  # goal_visible_mode = 2 (goal from the navigation route) forbids GENERATE_NEW
EPISODE_MARGIN_STEPS = 5


def _literal(value: str):
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def _apply_ini(args: dict, ini_path) -> None:
    """Layer an .ini onto pufferl's nested args ([base] keys are top level, other sections nested)."""
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    if not parser.read(str(ini_path)):
        raise FileNotFoundError(ini_path)
    for section in parser.sections():
        target = args if section == "base" else args.setdefault(section, {})
        for key, value in parser[section].items():
            target[key] = _literal(value)


def apply_override(args: dict, override: str) -> None:
    """`section.key=value` (or `key=value` for [base]) onto the nested args."""
    if "=" not in override:
        raise ValueError(f"invalid override {override!r}; expected section.key=value")
    path, raw = override.split("=", 1)
    keys = path.strip().split(".")
    target = args
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = _literal(raw.strip())


def load_base_args(config_ini: str | None = None, overrides: Iterable[str] = ()) -> dict:
    """pufferl args the checkpoint was trained with: drive.ini defaults, then config_ini (the training run's
    overrides as an .ini), nuplan_eval.ini (observation noise / dropout off), then `overrides`."""
    from pufferlib.pufferl import load_config

    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        args = load_config("puffer_drive")
    finally:
        sys.argv = argv
    if config_ini:
        _apply_ini(args, config_ini)
    _apply_ini(args, NUPLAN_EVAL_INI)
    for override in overrides:
        apply_override(args, override)
    args["train"]["use_rnn"] = args["rnn_name"] is not None
    return args


def cosim_env_kwargs(args: dict, map_dir: str, num_iterations: int, rollout_steps: int, dt: float) -> dict:
    """Drive(**kwargs) for one co-sim scenario (map_dir holds map_000.bin)."""
    env = dict(args["env"])
    if abs(float(env.get("dt", dt)) - dt) > 1e-6:
        raise ValueError(f"the checkpoint config has dt={env['dt']} but the nuPlan scenario steps at {dt}")
    env.update(COSIM_ENV_OVERRIDES)
    if int(env.get("goal_visible_mode", 0)) == 2:
        env["goal_behavior"] = GOAL_STOP
    env["dt"] = dt
    env["map_dir"] = str(map_dir)
    env["episode_length"] = int(num_iterations) + int(rollout_steps) + EPISODE_MARGIN_STEPS
    return env
