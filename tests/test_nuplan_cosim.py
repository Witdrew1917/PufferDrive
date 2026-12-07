"""nuPlan co-simulation (pufferlib/ocean/cosim/nuplan): scenario build contract, config contract and closed loop.

No nuPlan data needed: the map is a synthetic straight 3-lane road at nuPlan-scale UTM coordinates, so these tests
cover everything between the devkit map API and the policy (build -> save_map_binary -> co-sim Drive env -> policy
rollout -> trajectory -> nuPlan's LQR two-stage controller), but not extract_map / route_centerline on real maps.
"""

import functools
import pickle
import types

import numpy as np
import pytest
import torch

from pufferlib.ocean.cosim.nuplan import config as cosim_config
from pufferlib.ocean.cosim.nuplan.route import map_center, select_goal
from pufferlib.ocean.cosim.nuplan.scenario_builder import (
    BuiltScenario,
    EgoInit,
    MapPolylines,
    build_scenario_dict,
    compile_scenario,
    read_sdc_goal_index,
)
from pufferlib.ocean.cosim.nuplan.transform import LocalFrame


# Far from 0 so float32 world coordinates would visibly lose precision without the local frame.
ORIGIN = (664000.0, 3997000.0)
LANE_Y = (0.0, 3.5, 7.0)
DT = 0.1
ROLLOUT_STEPS = 10


def straight_road() -> MapPolylines:
    xs = np.linspace(-100.0, 400.0, 101)

    def line(y):
        return np.stack([ORIGIN[0] + xs, ORIGIN[1] + np.full_like(xs, y)], axis=1)

    return MapPolylines(
        lanes=[(line(y), 13.89) for y in LANE_Y],
        road_lines=[line(1.75), line(5.25)],
        road_edges=[line(-1.75), line(8.75)],
        crosswalks=[],
    )


def ego_at(x=0.0, y=0.0, speed=5.0) -> EgoInit:
    return EgoInit(
        x=ORIGIN[0] + x, y=ORIGIN[1] + y, heading=0.0, vx=speed, vy=0.0, length=5.18, width=2.30, height=1.78
    )


def test_compiled_scenario_routes_the_sdc_to_its_goal(tmp_path):
    ego = ego_at()
    frame = LocalFrame(ego.x, ego.y)
    scenario = build_scenario_dict(straight_road(), ego, (ORIGIN[0] + 150.0, ORIGIN[1]), frame, 8, "t")
    bin_path = compile_scenario(scenario, tmp_path)
    assert bin_path.is_file() and read_sdc_goal_index(bin_path) >= 0
    assert scenario["objects"][0]["position"][0] == {"x": 0.0, "y": 0.0, "z": 0.0}
    assert len(scenario["objects"]) == 9


def test_route_end_goal_stays_inside_the_map_disk():
    centerline = np.stack([np.arange(0.0, 500.0, 10.0), np.zeros(50)], axis=1)
    goal = select_goal("route_end", centerline, None, (0.0, 0.0), 195.0)
    assert goal.tolist() == [190.0, 0.0]


def test_far_interplan_goal_moves_the_map_disk_to_cover_ego_and_goal():
    center = map_center("mission_goal", (0.0, 0.0), (300.0, 0.0), 190.0)
    assert center == (150.0, 0.0)
    assert map_center("route_end", (0.0, 0.0), (300.0, 0.0), 190.0) == (0.0, 0.0)


def test_config_contract_overrides_the_training_config(tmp_path):
    ini = tmp_path / "train.ini"
    ini.write_text("[env]\nobs_partner_noise_pos = 0.5\ndynamics_model = jerk\ncontrol_mode = control_vehicles\n")
    args = cosim_config.load_base_args(str(ini), ["env.goal_visible_mode=2"])
    assert args["env"]["dynamics_model"] == "jerk"
    assert args["env"]["obs_partner_noise_pos"] == 0.0  # nuplan_eval.ini wins over the training config
    env = cosim_config.cosim_env_kwargs(args, str(tmp_path), num_iterations=150, rollout_steps=10, dt=0.1)
    assert env["control_mode"] == "control_sdc_only" and env["num_agents"] == 1
    assert env["termination_mode"] == 0 and env["episode_length"] == 165
    assert env["goal_behavior"] == cosim_config.GOAL_STOP
    with pytest.raises(ValueError, match="dt"):
        cosim_config.cosim_env_kwargs(args, str(tmp_path), num_iterations=150, rollout_steps=10, dt=0.05)


# --- closed loop through PufferDrivePlanner and nuPlan's two-stage (LQR) controller -------------------------------
@pytest.fixture
def dk():
    pytest.importorskip("geopandas", reason="nuplan-devkit dependencies not installed (see docs/nuplan_eval.md)")
    pytest.importorskip("nuplan")
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    return types.SimpleNamespace(**locals())


def _ego_state(dk, x, y, heading, speed, t_us):
    return dk.EgoState.build_from_center(
        center=dk.StateSE2(x, y, heading),
        center_velocity_2d=dk.StateVector2D(speed, 0.0),
        center_acceleration_2d=dk.StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=dk.TimePoint(t_us),
        vehicle_parameters=dk.get_pacifica_parameters(),
    )


def _vehicle(dk, token, x, y, speed, t_us):
    return dk.Agent(
        tracked_object_type=dk.TrackedObjectType.VEHICLE,
        oriented_box=dk.OrientedBox(dk.StateSE2(x, y, 0.0), 4.5, 1.9, 1.5),
        velocity=dk.StateVector2D(speed, 0.0),
        metadata=dk.SceneObjectMetadata(t_us, token, None, token),
    )


def _lqr_controller(dk, initial_state):
    # nuPlan's two_stage_controller with the lqr_tracker.yaml defaults.
    tracker = dk.LQRTracker(
        q_longitudinal=[10.0],
        r_longitudinal=[1.0],
        q_lateral=[1.0, 10.0, 0.0],
        r_lateral=[1.0],
        discretization_time=0.1,
        tracking_horizon=10,
        jerk_penalty=1e-4,
        curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5,
        stopping_velocity=0.2,
    )
    scenario = types.SimpleNamespace(initial_ego_state=initial_state)
    return dk.TwoStageController(scenario, tracker, dk.KinematicBicycleModel(dk.get_pacifica_parameters()))


def _planner(tmp_path, monkeypatch, overrides=(), num_iterations=60, slots=8):
    from pufferlib.ocean.cosim.nuplan import planner as planner_mod
    from pufferlib.ocean.cosim.nuplan.scenario_builder import ego_init_from_state

    def fake_build_scenario(ego_state, **_):
        ego = ego_init_from_state(ego_state)
        frame = LocalFrame(ego.x, ego.y)
        goal = (ORIGIN[0] + 150.0, ORIGIN[1])
        scenario = build_scenario_dict(straight_road(), ego, goal, frame, slots, "closed_loop")
        bin_path = compile_scenario(scenario, tmp_path / "bin")
        return BuiltScenario(str(bin_path), frame, goal, [], 200.0, slots, read_sdc_goal_index(bin_path))

    monkeypatch.setattr(planner_mod, "build_scenario", fake_build_scenario)
    scenario = types.SimpleNamespace(
        database_interval=DT,
        scenario_name="synthetic",
        token="tok",
        get_number_of_iterations=functools.partial(int, num_iterations),  # picklable, like a devkit scenario
    )
    planner = planner_mod.PufferDrivePlanner(
        scenario,
        cache_dir=str(tmp_path),
        overrides=list(overrides),
        num_partner_slots=slots,
        rollout_steps=ROLLOUT_STEPS,
    )
    planner.initialize(types.SimpleNamespace(map_api=None, route_roadblock_ids=[], mission_goal=None))
    return planner


def _tick(dk, planner, ego_state, objects):
    detections = dk.DetectionsTracks(dk.TrackedObjects(objects))
    return planner.compute_planner_trajectory(
        types.SimpleNamespace(history=types.SimpleNamespace(current_state=(ego_state, detections)))
    )


@pytest.mark.parametrize("dynamics_model", ["delta_local", "classic", "jerk"])
def test_closed_loop_with_lqr_controller(tmp_path, monkeypatch, dk, dynamics_model):
    torch.manual_seed(0)  # random-weight policy (no checkpoint)
    planner = _planner(tmp_path, monkeypatch, overrides=[f"env.dynamics_model={dynamics_model}"])
    t_us = 1_000_000
    ego_state = _ego_state(dk, ORIGIN[0], ORIGIN[1], 0.0, 5.0, t_us)
    controller = _lqr_controller(dk, ego_state)
    lead_x = ORIGIN[0] + 25.0
    errors = []
    try:
        for k in range(30):
            trajectory = _tick(dk, planner, ego_state, [_vehicle(dk, "lead", lead_x, ORIGIN[1], 3.0, t_us)])
            # current + rollout at 0.1 s + 0.5 s tail to 8 s
            times = [s.time_point.time_us - t_us for s in trajectory.get_sampled_trajectory()]
            assert times[: ROLLOUT_STEPS + 1] == [100_000 * j for j in range(ROLLOUT_STEPS + 1)]
            assert times[-1] == 8_000_000 and np.all(np.diff(times[ROLLOUT_STEPS:]) == 500_000)
            # The env persists the state after rollout step 1 (the rest of the rollout is undone).
            ego = planner._env.cosim_ego_state()
            first = trajectory.get_sampled_trajectory()[1]
            assert planner._frame.to_global(ego["x"], ego["y"])[0] == pytest.approx(first.center.x, abs=1e-3)

            current = dk.SimulationIteration(dk.TimePoint(t_us), k)
            nxt = dk.SimulationIteration(dk.TimePoint(t_us + 100_000), k + 1)
            controller.update_state(current, nxt, ego_state, trajectory)
            ego_state = controller.get_state()
            planned = trajectory.get_state_at_time(nxt.time_point)
            errors.append(np.hypot(ego_state.center.x - planned.center.x, ego_state.center.y - planned.center.y))
            t_us += 100_000
            lead_x += 0.3
        assert ego_state.center.x != ORIGIN[0]
        # LQR follows the rollout, not exactly (random weights command what a bicycle can't always follow): the
        # planner re-syncs to wherever it put the ego. Frame, unit or heading mistakes would be metres off and growing.
        assert 0.0 < max(errors) < 2.0

        # simulation_log_callback pickles the planner after the run; the copy must not own (or step) the env.
        copy = pickle.loads(pickle.dumps(planner))
        assert copy._env is None
        with pytest.raises(RuntimeError, match="closed"):
            _tick(dk, copy, ego_state, [])
    finally:
        planner.close()


def test_lstm_state_carries_over_from_rollout_step_one(tmp_path, monkeypatch, dk):
    planner = _planner(tmp_path, monkeypatch)
    ego_state = _ego_state(dk, ORIGIN[0], ORIGIN[1], 0.0, 5.0, 0)
    try:
        _tick(dk, planner, ego_state, [])  # builds the env and policy
        policy = planner._policy
        assert planner._state["lstm_h"].abs().sum() > 0  # advanced once from zeros on the first tick

        calls = []
        forward_eval = policy.forward_eval

        def spy(obs, state):
            before = {k: v.clone() for k, v in state.items()}
            out = forward_eval(obs, state)
            calls.append((state is planner._state, before, {k: v.clone() for k, v in state.items()}))
            return out

        monkeypatch.setattr(policy, "forward_eval", spy)
        persistent_before = {k: v.clone() for k, v in planner._state.items()}
        next_ego = _ego_state(dk, ego_state.center.x + 0.5, ego_state.center.y, 0.0, 5.0, 100_000)
        trajectory = _tick(dk, planner, next_ego, [])
        assert trajectory is not None and len(calls) == ROLLOUT_STEPS
        assert calls[0][0] and not any(is_persistent for is_persistent, _, _ in calls[1:])
        torch.testing.assert_close(calls[0][1]["lstm_h"], persistent_before["lstm_h"])
        torch.testing.assert_close(planner._state["lstm_h"], calls[0][2]["lstm_h"])
        torch.testing.assert_close(planner._state["lstm_c"], calls[0][2]["lstm_c"])
        assert not torch.equal(planner._state["lstm_h"], calls[-1][2]["lstm_h"])
    finally:
        planner.close()


def test_ego_is_resynced_to_where_nuplan_moved_it(tmp_path, monkeypatch, dk):
    planner = _planner(tmp_path, monkeypatch)
    try:
        _tick(dk, planner, _ego_state(dk, ORIGIN[0], ORIGIN[1], 0.0, 5.0, 0), [])
        # The LQR ego ends up elsewhere than the shadow ego: 1 m to the side and slower.
        moved = _ego_state(dk, ORIGIN[0] + 0.4, ORIGIN[1] + 1.0, 0.05, 3.0, 100_000)
        trajectory = _tick(dk, planner, moved, [])
        first = trajectory.get_sampled_trajectory()[1]
        assert first.center.y == pytest.approx(ORIGIN[1] + 1.0, abs=0.3)
        assert first.center.x - moved.center.x == pytest.approx(0.3, abs=0.2)  # ~3 m/s * 0.1 s
    finally:
        planner.close()


def test_partner_types_and_nearest_slots(tmp_path, monkeypatch, dk):
    planner = _planner(tmp_path, monkeypatch)
    ego_state = _ego_state(dk, ORIGIN[0], ORIGIN[1], 0.0, 5.0, 0)
    objects = [_vehicle(dk, f"v{k}", ORIGIN[0] + 10.0 * (12 - k), ORIGIN[1] + 3.5, 1.0, 0) for k in range(12)]
    try:
        _tick(dk, planner, ego_state, [])
        sent = []
        set_partners = planner._env.cosim_set_partners
        monkeypatch.setattr(planner._env, "cosim_set_partners", lambda s, t: (sent.append((s, t)), set_partners(s, t)))
        _tick(dk, planner, ego_state, objects)
        states, types_ = sent[0]
        xs = sorted(planner._frame.to_global(states[:, 0], states[:, 1])[0] - ORIGIN[0])
        assert xs == pytest.approx([10.0 * k for k in range(1, 9)], abs=1e-3)
        assert (types_ == 1).all() and states[:, 3] == pytest.approx(1.0)
    finally:
        planner.close()


def test_runner_surfaces_failed_scenarios_the_devkit_drops_from_the_score(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import importlib.util
    from pathlib import Path

    path = Path(cosim_config.REPO_DIR) / "scripts" / "eval_nuplan.py"
    spec = importlib.util.spec_from_file_location("eval_nuplan", path)
    eval_nuplan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_nuplan)

    pd.DataFrame(
        {"succeeded": [True, False, True], "scenario_name": ["a", "b", "c"], "error_message": [None, "boom", None]}
    ).to_parquet(tmp_path / "runner_report.parquet")
    (tmp_path / "aggregator_metric").mkdir()
    pd.DataFrame(
        {
            "scenario": ["a", "c", "final_score"],
            "log_name": ["l", "l", None],
            "num_scenarios": [1, 1, 2],
            "score": [1.0, 0.5, 0.75],
        }
    ).to_parquet(tmp_path / "aggregator_metric" / "agg.parquet")
    summary = eval_nuplan.summarize(tmp_path)
    assert summary["num_failed"] == 1 and summary["failed_scenarios"] == ["b"]
    assert summary["final_score"]["score"] == 0.75


@pytest.mark.parametrize(
    "suite_name,needs,split,builder,goal_source",
    [
        ("interplan10", "interplan", "test", "NuPlanModifiedScenarioBuilder", "mission_goal"),
        ("val14", "tuplan_garage", "val", "NuPlanScenarioBuilder", "route_end"),
    ],
)
def test_runner_overrides_compose_into_the_suite_contract(
    tmp_path, monkeypatch, suite_name, needs, split, builder, goal_source
):
    # Every challenge must move the ego with nuPlan's LQR two_stage_controller (official benchmark) and read the
    # DBs of the suite's split; interPlan's lane-change goals exist only in get_mission_goal().
    pytest.importorskip("hydra")
    pytest.importorskip("nuplan")
    pytest.importorskip(needs, reason=f"{needs} checkout not on PYTHONPATH")
    import importlib.util
    from pathlib import Path

    import pkg_resources
    from hydra import compose, initialize_config_dir

    from pufferlib.ocean.cosim.nuplan.suites import SUITES, split_dir

    spec = importlib.util.spec_from_file_location(
        "eval_nuplan", Path(cosim_config.REPO_DIR) / "scripts" / "eval_nuplan.py"
    )
    eval_nuplan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_nuplan)

    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    suite = SUITES[suite_name]
    config_dir = pkg_resources.resource_filename("nuplan.planning.script.config", "simulation")
    for challenge in suite.challenges:
        overrides = eval_nuplan.hydra_overrides(
            suite,
            challenge,
            config_ini=tmp_path / "my train.ini",
            config_overrides=["env.dynamics_model=jerk"],
            checkpoint=None,
            output_dir=tmp_path / challenge,
            db_dir=split_dir(suite, "/data"),
            worker="sequential",
            limit=None,
            goal_source=None,
            planner_kwargs={"num_partner_slots": 16, "rollout_steps": 20},
        )
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose("default_simulation", overrides=overrides, return_hydra_config=True)
        planner = cfg.planner.pufferdrive_planner
        assert planner._target_ == "pufferlib.ocean.cosim.nuplan.planner.PufferDrivePlanner"
        assert cfg.ego_controller._target_.endswith("TwoStageController")
        assert cfg.ego_controller.tracker._target_.endswith("LQRTracker")
        assert cfg.scenario_builder._target_.endswith(builder)
        assert cfg.scenario_builder.data_root == f"/data/nuplan-v1.1/splits/{split}"
        assert planner.goal_source == goal_source and planner.num_partner_slots == 16 and planner.rollout_steps == 20
        assert planner.config_ini == str(tmp_path / "my train.ini") and list(planner.overrides) == [
            "env.dynamics_model=jerk"
        ]
        assert planner.checkpoint is None and cfg.output_dir == str(tmp_path / challenge)


def test_nuboard_unpickles_logs_from_another_machine(tmp_path, monkeypatch):
    """A scenario pickled on the cluster: its map root and DB don't exist here (eval_nuplan.py --nuboard)."""
    pytest.importorskip("geopandas", reason="nuplan-devkit dependencies not installed (see docs/nuplan_eval.md)")
    pytest.importorskip("nuplan")
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario

    from pufferlib.ocean.cosim.nuplan import nuboard

    for cls in (NuPlanScenario, GPKGMapsDB):  # patch_scenarios patches the classes; restore them after the test
        for name in (
            "__init__",
            "get_expert_ego_trajectory",
            "get_mission_goal",
            "get_expert_goal_state",
            "get_route_roadblock_ids",
            "get_traffic_light_status_at_iteration",
        ):
            if hasattr(cls, name):
                monkeypatch.setattr(cls, name, getattr(cls, name))
    local_maps, local_dbs = tmp_path / "maps", tmp_path / "dbs"
    local_maps.mkdir()
    local_dbs.mkdir()

    def stored(log):
        state = (
            "/cluster/nuplan/splits/val",
            f"/cluster/nuplan/splits/val/{log}.db",
            "token",
            0,
            "type",
            "/cluster/nuplan/maps",
            "nuplan-maps-v1.0",
            "us-nv-las-vegas-strip",
            None,
            get_pacifica_parameters(),
            None,
        )
        return functools.partial(NuPlanScenario, *state)

    nuboard.patch_scenarios(str(local_maps), [str(local_dbs)])

    no_db = stored("2021.01.01.00.00.00_veh-1_0_1")()  # unpatched: os.makedirs("/cluster/...") + S3 download
    assert getattr(no_db, nuboard.NO_DB) and no_db.map_root == str(local_maps)
    assert list(no_db.get_expert_ego_trajectory()) == [] and no_db.get_route_roadblock_ids() == []
    assert no_db.get_mission_goal() is None and list(no_db.get_traffic_light_status_at_iteration(0)) == []
    assert pickle.loads(pickle.dumps(no_db)).map_root == str(local_maps)

    (local_dbs / "2021.01.01.00.00.00_veh-2_0_1.db").touch()
    copied = stored("2021.01.01.00.00.00_veh-2_0_1")()
    assert not getattr(copied, nuboard.NO_DB) and copied._log_file == str(
        local_dbs / "2021.01.01.00.00.00_veh-2_0_1.db"
    )
