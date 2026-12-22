import copy
import struct

from pufferlib import pufferl


def _write_fake_map(path, scenario_id):
    """Write a minimal .bin file whose only relevant content is the 16-byte scenario_id header."""
    with open(path, "wb") as f:
        f.write(struct.pack("16s", scenario_id.encode("utf-8")))


def test_find_map_index_for_scenario(tmp_path):
    from pufferlib.ocean.benchmark.evaluator import find_map_index_for_scenario

    _write_fake_map(tmp_path / "map_000.bin", "scene_a")
    _write_fake_map(tmp_path / "map_001.bin", "scene_b")
    _write_fake_map(tmp_path / "map_002.bin", "scene_c")

    assert find_map_index_for_scenario(str(tmp_path), "scene_b") == 1
    assert find_map_index_for_scenario(str(tmp_path), "missing_scene") is None


def test_stage_single_scenario_map_dir(tmp_path):
    from pufferlib.ocean.benchmark.evaluator import stage_single_scenario_map_dir

    _write_fake_map(tmp_path / "map_000.bin", "scene_a")
    _write_fake_map(tmp_path / "map_001.bin", "scene_b")

    stage_dir = stage_single_scenario_map_dir(str(tmp_path), 1)
    staged_file = pufferl.os.path.join(stage_dir.name, "map_000.bin")

    assert pufferl.os.path.exists(staged_file)
    with open(staged_file, "rb") as f:
        header = f.read(16).rstrip(b"\x00")
    assert header == b"scene_b"


def test_eval_render_loop_resolves_scenario_id_and_stages_single_map(monkeypatch, tmp_path):
    """pufferl.eval() should locate the target scenario on disk and stage a dedicated env for it,
    instead of relying on whatever subset of map_dir the normal eval pool happens to sample."""

    _write_fake_map(tmp_path / "map_000.bin", "scene_a")
    _write_fake_map(tmp_path / "map_001.bin", "target_scene")
    _write_fake_map(tmp_path / "map_002.bin", "scene_c")

    class FakeDriver:
        render_mode = 1
        num_envs = 3

        def __init__(self):
            self.rendered_env_idx = None

        def render(self, env_idx=0):
            self.rendered_env_idx = env_idx

    class FakeVecenv:
        def __init__(self):
            self.driver_env = FakeDriver()
            self.observation_space = type("Obs", (), {"shape": (1,)})()
            self.action_space = type("Act", (), {"shape": (1, 1)})()
            self.closed = False

        def reset(self):
            return [0.0], {}

        def step(self, action):
            import numpy as np

            # Terminate immediately so the render loop exits after one tick.
            return [0.0], [0.0], np.array([True]), np.array([False]), {}

        def close(self):
            self.closed = True

    class FakePolicy:
        hidden_size = 1

        def forward_eval(self, ob, state):
            import torch

            return torch.zeros(1, 2), None

    load_env_calls = []

    def fake_load_env(name, config):
        load_env_calls.append(copy.deepcopy(config))
        # Verify the staged file exists and contains the target scenario's header while the
        # staging temp dir is still alive (it is cleaned up once eval() returns and closes env).
        staged_file = pufferl.os.path.join(config["env"]["map_dir"], "map_000.bin")
        with open(staged_file, "rb") as f:
            header = f.read(16).rstrip(b"\x00")
        assert header == b"target_scene"
        return FakeVecenv()

    monkeypatch.setattr(pufferl, "load_env", fake_load_env)
    monkeypatch.setattr(pufferl, "load_policy", lambda args, vecenv, name: FakePolicy())

    args = {
        "env": {"map_dir": str(tmp_path)},
        "vec": {"backend": "PufferEnv"},
        "train": {"device": "cpu", "use_rnn": False},
        "eval": {
            "render_select_mode": "scenario_id",
            "render_target_scenario_id": "target_scene",
        },
    }

    pufferl.eval("puffer_drive", args=args)

    staged_config = load_env_calls[0]
    assert staged_config["env"]["num_maps"] == 1
    assert staged_config["env"]["map_dir"] != str(tmp_path)


def test_hr_mask_goal_overrides_environment_dropout():
    from pufferlib.ocean.benchmark.evaluator import Evaluator

    configs = {
        "env": {"lambda_value": 0.0, "goal_obs_dropout_prob": 0.6},
        "eval": {
            "map_dir": "validation",
            "num_eval_agents": 1,
            "render_select_mode": "first",
            "render_self_play_eval": False,
            "render_human_replay_eval": False,
            "hr_mask_goal": True,
        },
    }
    evaluator = Evaluator(configs)

    assert evaluator.hr_eval_config["env"]["goal_obs_dropout_prob"] == 1.0
    assert evaluator.sp_eval_config["env"]["goal_obs_dropout_prob"] == 0.6

    configs["eval"]["hr_mask_goal"] = False
    evaluator = Evaluator(configs)
    assert evaluator.hr_eval_config["env"]["goal_obs_dropout_prob"] == 0.0


def test_num_eval_maps_overrides_default_and_falls_back():
    from pufferlib.ocean.benchmark.evaluator import Evaluator

    base_configs = {
        "env": {"lambda_value": 0.0},
        "eval": {
            "map_dir": "validation",
            "num_eval_agents": 1,
            "render_select_mode": "first",
            "render_self_play_eval": False,
            "render_human_replay_eval": False,
        },
    }

    default_evaluator = Evaluator(base_configs)
    assert default_evaluator.sp_eval_config["env"]["num_maps"] == 200
    assert default_evaluator.hr_eval_config["env"]["num_maps"] == 200

    override_configs = copy.deepcopy(base_configs)
    override_configs["eval"]["num_eval_maps"] = 10000
    override_evaluator = Evaluator(override_configs)
    assert override_evaluator.sp_eval_config["env"]["num_maps"] == 10000
    assert override_evaluator.hr_eval_config["env"]["num_maps"] == 10000


def _make_evaluator(render_select_mode, render_target_scenario_id=""):
    from pufferlib.ocean.benchmark.evaluator import Evaluator

    configs = {
        "env": {"lambda_value": 0.0},
        "eval": {
            "map_dir": "validation",
            "num_eval_agents": 1,
            "render_select_mode": render_select_mode,
            "render_target_scenario_id": render_target_scenario_id,
            "render_self_play_eval": False,
            "render_human_replay_eval": False,
        },
    }
    return Evaluator(configs)


def test_select_render_env_scenario_id_mode_finds_matching_env():
    evaluator = _make_evaluator("scenario_id", render_target_scenario_id="scene_b")
    env_logs = [{}, {}, {}]
    scenario_ids = ["scene_a", "scene_b", "scene_c"]

    assert evaluator.select_render_env(env_logs, scenario_ids=scenario_ids) == 1


def test_select_render_env_scenario_id_mode_falls_back_when_not_found(capsys):
    evaluator = _make_evaluator("scenario_id", render_target_scenario_id="missing_scene")
    env_logs = [{}, {}, {}]
    scenario_ids = ["scene_a", "scene_b", "scene_c"]

    assert evaluator.select_render_env(env_logs, scenario_ids=scenario_ids) == 0
    assert "not found" in capsys.readouterr().out


def test_select_render_env_scenario_id_mode_falls_back_when_unset():
    evaluator = _make_evaluator("scenario_id")
    env_logs = [{}, {}, {}]
    scenario_ids = ["scene_a", "scene_b", "scene_c"]

    assert evaluator.select_render_env(env_logs, scenario_ids=scenario_ids) == 0
