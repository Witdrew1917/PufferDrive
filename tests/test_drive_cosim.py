"""Co-simulation hooks of the Drive env (pufferlib/ocean/drive/drive_cosim.h)."""

import math

import numpy as np
import pytest

from pufferlib.ocean.drive.drive import Drive, save_map_binary


T = 91
NUM_PLACEHOLDERS = 4


def _object(obj_id, x, y, heading=0.0, speed=0.0, goal=(0.0, 0.0)):
    return {
        "id": obj_id,
        "type": "vehicle",
        "position": [{"x": x + speed * 0.1 * t * math.cos(heading), "y": y, "z": 0.0} for t in range(T)],
        "velocity": [{"x": speed * math.cos(heading), "y": speed * math.sin(heading)} for _ in range(T)],
        "heading": [heading] * T,
        "valid": [1] * T,
        "width": 1.9,
        "length": 4.5,
        "height": 1.5,
        "goalPosition": {"x": goal[0], "y": goal[1], "z": 0.0},
        "mark_as_expert": 0,
    }


def _polyline(road_id, kind, y, x0=-150.0, x1=250.0):
    xs = np.linspace(x0, x1, 81)
    return {"id": road_id, "type": kind, "geometry": [{"x": float(x), "y": y, "z": 0.0} for x in xs]}


def _scenario():
    objects = [_object(1, 0.0, 0.0, speed=5.0, goal=(150.0, 0.0))]
    objects += [_object(100000 + k, -40.0 - 8.0 * k, 0.0) for k in range(NUM_PLACEHOLDERS)]
    roads = [
        _polyline(1, "lane", 0.0),
        _polyline(2, "lane", 3.5),
        _polyline(3, "road_edge", -1.75),
        _polyline(4, "road_edge", 5.25),
    ]
    return {
        "scenario_id": "cosim_test",
        "objects": objects,
        "roads": roads,
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": []},
    }


def _make_env(map_dir, **overrides):
    kwargs = dict(
        map_dir=str(map_dir),
        num_maps=1,
        num_agents=1,
        control_mode="control_sdc_only",
        init_mode="create_all_valid",
        sdc_controller="policy",
        non_sdc_controller="static",
        non_vehicle_controller="static",
        max_controlled_agents=1,
        termination_mode=0,
        collision_behavior=0,
        offroad_behavior=0,
        goal_behavior=1,
        episode_length=300,
        resample_frequency=0,
        async_resets=False,
    )
    kwargs.update(overrides)
    return Drive(**kwargs)


@pytest.fixture(params=["delta_local", "classic", "jerk"])
def env(request, tmp_path):
    save_map_binary(_scenario(), str(tmp_path / "map_000.bin"), 0)
    env = _make_env(tmp_path, dynamics_model=request.param)
    env.reset(seed=0)
    env.cosim_enable()
    yield env
    env.close()


def _partner_block(env):
    start = env.ego_features
    return env.observations[0, start : start + env.max_partner_objects * env.partner_features].reshape(
        env.max_partner_objects, env.partner_features
    )


def _visible_partners(env):
    return int(np.any(_partner_block(env) != 0.0, axis=1).sum())


def test_enable_requires_sdc_only(tmp_path):
    save_map_binary(_scenario(), str(tmp_path / "map_000.bin"), 0)
    env = _make_env(tmp_path, async_resets=True)
    try:
        with pytest.raises(RuntimeError, match="async_resets"):
            env.cosim_enable()
    finally:
        env.close()


def test_partners_appear_and_erase(env):
    assert env.cosim_num_partner_slots() == NUM_PLACEHOLDERS
    ego = env.cosim_ego_state()
    env.cosim_set_partners(np.zeros((0, 7)), np.zeros(0))
    env.cosim_publish_observations()
    assert _visible_partners(env) == 0

    states = [
        [ego["x"] + 12.0, ego["y"], 0.0, 3.0, 0.0, 4.5, 1.9],
        [ego["x"] - 15.0, ego["y"] + 3.5, 0.0, 0.0, 0.0, 0.8, 0.8],
    ]
    env.cosim_set_partners(states, [1, 2])
    env.cosim_publish_observations()
    assert _visible_partners(env) == 2
    first = env.observations.copy()
    env.cosim_publish_observations()
    np.testing.assert_array_equal(env.observations, first)

    env.cosim_set_partners(states[:1], [1])
    env.cosim_publish_observations()
    assert _visible_partners(env) == 1


def test_rejects_bad_inputs(env):
    with pytest.raises(RuntimeError, match="partner slots"):
        env.cosim_set_partners(np.ones((NUM_PLACEHOLDERS + 1, 7)), np.ones(NUM_PLACEHOLDERS + 1))
    with pytest.raises(RuntimeError, match="finite"):
        env.cosim_set_partners([[np.nan, 0, 0, 0, 0, 4.5, 1.9]], [1])
    with pytest.raises(RuntimeError, match="type"):
        env.cosim_set_partners([[0, 0, 0, 0, 0, 4.5, 1.9]], [7])
    with pytest.raises(RuntimeError, match="finite"):
        env.cosim_set_ego(np.inf, 0, 0, 0, 0)
    with pytest.raises(ValueError):
        env.cosim_set_partners(np.ones((1, 6)), [1])


def test_set_ego_round_trip(env):
    ego = env.cosim_ego_state()
    env.cosim_set_ego(
        ego["x"] + 2.0, ego["y"] + 0.5, 0.1, 6.0 * math.cos(0.1), 6.0 * math.sin(0.1), 0.05, 0.5, 0.2, 0.01
    )
    env.cosim_publish_observations()
    out = env.cosim_ego_state()
    assert out["x"] == pytest.approx(ego["x"] + 2.0, abs=1e-4)
    assert out["y"] == pytest.approx(ego["y"] + 0.5, abs=1e-4)
    assert out["heading"] == pytest.approx(0.1, abs=1e-6)
    assert math.hypot(out["vx"], out["vy"]) == pytest.approx(6.0, abs=1e-5)
    if env.dynamics_model == "jerk":
        assert (out["a_long"], out["a_lat"], out["steering_angle"]) == pytest.approx((0.5, 0.2, 0.01), abs=1e-6)


def test_snapshot_restore_is_exact(env):
    env.cosim_set_partners([[env.cosim_ego_state()["x"] + 20.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.9]], [1])
    env.cosim_publish_observations()

    def run(n, seed):
        env.action_space.seed(seed)
        trace = []
        for _ in range(n):
            env.step(env.action_space.sample())
            trace.append((env.observations.copy(), tuple(env.cosim_ego_state().values())))
        return trace

    run(1, 0)
    env.cosim_snapshot()
    obs_before = env.observations.copy()
    ego_before = env.cosim_ego_state()
    run(10, 0)
    assert env.cosim_ego_state() != ego_before
    env.cosim_restore()
    assert env.cosim_ego_state() == ego_before
    env.cosim_publish_observations()
    np.testing.assert_array_equal(env.observations, obs_before)

    first = run(10, 1)
    env.cosim_restore()
    second = run(10, 1)
    for (obs_a, ego_a), (obs_b, ego_b) in zip(first, second):
        np.testing.assert_array_equal(obs_a, obs_b)
        assert ego_a == ego_b


def test_long_episode_without_reset(env):
    zero = np.zeros_like(env.actions)
    for _ in range(250):
        _, _, terminals, truncations, _ = env.step(zero)
        assert not truncations.any()
        assert np.all(np.isfinite(env.observations))
