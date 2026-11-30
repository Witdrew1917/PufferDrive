"""nuPlan AbstractPlanner driving a PufferDrive policy through a co-simulated ("shadow") Drive env.

nuPlan (devkit or interPlan) owns the world, moves the ego with its own controller (two_stage_controller: LQR
tracker + kinematic bicycle) and computes the metrics. Every tick this planner

1. re-syncs the shadow env to nuPlan: the ego state (Drive.cosim_set_ego) and the nearest tracked objects
   (Drive.cosim_set_partners), then publishes the observation of that state;
2. runs the policy for one step from its persistent LSTM state and steps the env; the LSTM state and the env
   after this first step persist (as in training: one LSTM step per 0.1 s of real observations);
3. rolls the policy out `rollout_steps - 1` more steps on a copy of the LSTM state with frozen partners, then
   rewinds the env to the state after step 1 (Drive.cosim_snapshot / cosim_restore);
4. returns [current ego, the rollout poses at 0.1 s, a constant velocity / yaw-rate tail] for nuPlan's
   controller to track. The LQR tracker reads the reference over its 1 s tracking horizon, so with
   rollout_steps >= 10 the tracked reference is pure policy output.
"""

import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Type

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from pufferlib.ocean.cosim.nuplan import config as cosim_config
from pufferlib.ocean.cosim.nuplan.scenario_builder import MAX_PARTNER_SLOTS, build_scenario
from pufferlib.ocean.cosim.nuplan.transform import LocalFrame


logger = logging.getLogger(__name__)

EGO_INIT_TOL_M = 0.05  # the scenario is built at nuPlan's t0 pose; float32 round-off only
EGO_INIT_TOL_RAD = 0.005
TRAJECTORY_TAIL_SPACING_S = 0.5
MAX_STEERING_RAD = 0.83

# nuPlan type -> PufferDrive type (drive.h). Static clutter is a stopped VEHICLE.
AGENT_TYPE = {
    TrackedObjectType.VEHICLE: 1,
    TrackedObjectType.PEDESTRIAN: 2,
    TrackedObjectType.BICYCLE: 3,
}
STATIC_TYPES = (
    TrackedObjectType.TRAFFIC_CONE,
    TrackedObjectType.BARRIER,
    TrackedObjectType.CZONE_SIGN,
    TrackedObjectType.GENERIC_OBJECT,
)

# At most one shadow env per process: the devkit runs scenarios sequentially per worker, and a finished
# scenario's planner is never closed by the devkit.
_active_planner = None


def _claim_process_env(planner) -> None:
    global _active_planner
    if _active_planner is not None and _active_planner is not planner:
        _active_planner.close()
    _active_planner = planner


def angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def steering_from(yaw_rate: float, speed: float, wheel_base: float) -> float:
    if abs(speed) < 0.1:
        return 0.0
    return float(np.clip(math.atan(yaw_rate * wheel_base / speed), -MAX_STEERING_RAD, MAX_STEERING_RAD))


def ego_to_scenario(ego_state: EgoState, frame: LocalFrame, pd_wheelbase: float) -> dict:
    """nuPlan EgoState -> Drive.cosim_set_ego kwargs (scenario frame, PufferDrive steering geometry)."""
    heading = float(ego_state.center.heading)
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    dyn = ego_state.dynamic_car_state
    v = dyn.center_velocity_2d  # ego frame
    a = dyn.center_acceleration_2d
    x, y = frame.to_local(ego_state.center.x, ego_state.center.y)
    curvature = math.tan(float(ego_state.tire_steering_angle)) / ego_state.car_footprint.vehicle_parameters.wheel_base
    return dict(
        x=float(x),
        y=float(y),
        heading=heading,
        vx=float(v.x * cos_h - v.y * sin_h),
        vy=float(v.x * sin_h + v.y * cos_h),
        yaw_rate=float(dyn.angular_velocity),
        a_long=float(a.x),
        a_lat=float(a.y),
        steering_angle=math.atan(curvature * pd_wheelbase),
    )


def build_trajectory(ego_state: EgoState, poses: list[tuple], dt: float, horizon_seconds: float) -> list[EgoState]:
    """[ego_state, rollout poses at dt, constant velocity / yaw-rate tail at TRAJECTORY_TAIL_SPACING_S to the
    horizon]. poses: (x, y, heading, vx, vy) in nuPlan map coordinates, world-frame velocity."""
    params = ego_state.car_footprint.vehicle_parameters
    t0_us = ego_state.time_point.time_us
    prev_heading = float(ego_state.center.heading)
    prev_speed = float(ego_state.dynamic_car_state.center_velocity_2d.x)
    rows = []  # (t, x, y, heading, v_long, v_lat, accel, yaw_rate)
    for k, (x, y, heading, vx, vy) in enumerate(poses, start=1):
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        v_long, v_lat = vx * cos_h + vy * sin_h, -vx * sin_h + vy * cos_h
        yaw_rate = angle_diff(heading, prev_heading) / dt
        rows.append([k * dt, x, y, heading, v_long, v_lat, (v_long - prev_speed) / dt, yaw_rate])
        prev_heading, prev_speed = heading, v_long

    if rows:
        t, x, y, heading, v_long, _, _, yaw_rate = rows[-1]
    else:
        t, x, y, heading, v_long, yaw_rate = 0.0, ego_state.center.x, ego_state.center.y, prev_heading, prev_speed, 0.0
    step = TRAJECTORY_TAIL_SPACING_S
    while t + 1e-9 < horizon_seconds:
        dt_tail = min(step, horizon_seconds - t)
        mid = heading + 0.5 * yaw_rate * dt_tail
        x, y = x + v_long * math.cos(mid) * dt_tail, y + v_long * math.sin(mid) * dt_tail
        heading, t = heading + yaw_rate * dt_tail, t + dt_tail
        rows.append([t, x, y, heading, v_long, 0.0, 0.0, yaw_rate])

    states = [ego_state]
    for t, x, y, heading, v_long, v_lat, accel, yaw_rate in rows:
        states.append(
            EgoState.build_from_center(
                center=StateSE2(x, y, heading),
                center_velocity_2d=StateVector2D(v_long, v_lat),
                center_acceleration_2d=StateVector2D(accel, 0.0),
                tire_steering_angle=steering_from(yaw_rate, v_long, params.wheel_base),
                time_point=TimePoint(t0_us + int(round(t * 1e6))),
                vehicle_parameters=params,
                angular_vel=yaw_rate,
            )
        )
    return states


def select_action(policy, obs, state: dict, deterministic: bool, action_shape, action_space):
    import torch

    import pufferlib.pytorch

    logits, _ = policy.forward_eval(obs, state)
    if not deterministic:
        action, _, _ = pufferlib.pytorch.sample_logits(logits)
    elif isinstance(logits, torch.distributions.Normal):
        action = logits.mean
    elif isinstance(logits, torch.Tensor):
        action = logits.argmax(dim=-1)
    else:
        action = torch.stack([head.argmax(dim=-1) for head in logits], dim=-1)
    action = action.detach().cpu().numpy().reshape(action_shape)
    if isinstance(logits, torch.distributions.Normal):
        action = np.clip(action, action_space.low, action_space.high)
    return action


class PufferDrivePlanner(AbstractPlanner):
    requires_scenario = True

    def __init__(
        self,
        scenario,
        cache_dir: str,
        checkpoint: str | None = None,
        config_ini: str | None = None,
        overrides: list[str] | None = None,
        device: str = "cpu",
        goal_source: str = "route_end",
        map_radius: float = 200.0,
        num_partner_slots: int = MAX_PARTNER_SLOTS,
        rollout_steps: int = 10,
        horizon_seconds: float = 8.0,
        deterministic: bool = True,
        correct_route: bool = True,
    ):
        if rollout_steps < 1:
            raise ValueError(f"rollout_steps must be >= 1, got {rollout_steps}")
        self._scenario = scenario
        self._cache_dir = cache_dir
        self._checkpoint = checkpoint
        self._config_ini = config_ini
        self._overrides = list(overrides or [])
        self._device = device
        self._goal_source = goal_source
        self._map_radius = float(map_radius)
        self._num_partner_slots = int(num_partner_slots)
        self._rollout_steps = int(rollout_steps)
        self._horizon_seconds = float(horizon_seconds)
        self._deterministic = bool(deterministic)
        self._correct_route = bool(correct_route)
        self._dt = float(scenario.database_interval)
        if self._rollout_steps * self._dt > self._horizon_seconds + 1e-9:
            raise ValueError("rollout_steps * dt exceeds horizon_seconds")

        self._initialization: PlannerInitialization | None = None
        self._env = None
        self._closed = False
        self._frame: LocalFrame | None = None
        self._static_on_lane: dict[str, bool] = {}
        if checkpoint is None:
            logger.warning("PufferDrivePlanner: no checkpoint, running a randomly initialised policy (wiring test)")

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._initialization = initialization

    def close(self) -> None:
        """Release the shadow env; this planner can't be stepped afterwards."""
        if self._env is not None:
            self._env.close()
            self._env = None
        self._closed = True

    _RUNTIME_ATTRS = ("_env", "_policy", "_state")

    def __getstate__(self) -> dict:
        # The devkit pickles the planner into the simulation log (and ships it to ray workers); the C env can't be
        # pickled. A copy of a built planner is closed: it has no env to step.
        state = self.__dict__.copy()
        if state.get("_env") is not None:
            state["_closed"] = True
        for attr in self._RUNTIME_ATTRS:
            state.pop(attr, None)
        state["_env"] = None
        return state

    def name(self) -> str:
        return self.__class__.__name__

    def observation_type(self) -> type[Observation]:
        return DetectionsTracks  # type: ignore

    # --- setup ----------------------------------------------------------------
    def _build(self, ego_state: EgoState) -> None:
        import torch

        from pufferlib.ocean.drive.drive import Drive
        from pufferlib.pufferl import load_policy

        init = self._initialization
        mission_goal = init.mission_goal
        built = build_scenario(
            map_api=init.map_api,
            ego_state=ego_state,
            route_roadblock_ids=init.route_roadblock_ids,
            mission_goal_xy=None if mission_goal is None else (mission_goal.x, mission_goal.y),
            scenario_name=f"{self._scenario.scenario_name}_{self._scenario.token}",
            cache_dir=self._cache_dir,
            goal_source=self._goal_source,
            radius=self._map_radius,
            num_partner_slots=self._num_partner_slots,
            correct_route=self._correct_route,
        )
        self._frame = built.frame
        args = cosim_config.load_base_args(self._config_ini, self._overrides)
        env_kwargs = cosim_config.cosim_env_kwargs(
            args,
            map_dir=str(Path(built.bin_path).parent),
            num_iterations=self._scenario.get_number_of_iterations(),
            rollout_steps=self._rollout_steps,
            dt=self._dt,
        )
        if int(env_kwargs.get("navigation", 0)) and built.sdc_goal_index < 0:
            raise ValueError(f"{self._scenario.scenario_name}: no lane route to the {self._goal_source} goal")
        args["load_model_path"] = self._checkpoint
        args["load_id"] = None
        args["train"]["device"] = self._device

        _claim_process_env(self)
        self._env = env = Drive(**env_kwargs)
        self._policy = load_policy(args, SimpleNamespace(driver_env=env), "puffer_drive").eval()
        env.reset(seed=int(args["train"].get("seed", 0)))
        env.cosim_enable()
        slots = env.cosim_num_partner_slots()
        if slots != self._num_partner_slots:
            raise RuntimeError(f"PufferDrive kept {slots} of {self._num_partner_slots} partner slots")
        self._pd_wheelbase = float(ego_state.car_footprint.vehicle_parameters.length)  # Drive: wheelbase = length

        # Zeroed once per scenario, never reset afterwards.
        if args["train"]["use_rnn"]:
            hidden = self._policy.hidden_size
            self._state = {
                "lstm_h": torch.zeros(1, hidden, device=self._device),
                "lstm_c": torch.zeros(1, hidden, device=self._device),
            }
        else:
            self._state = {}

        ego = env.cosim_ego_state()
        x, y = self._frame.to_global(ego["x"], ego["y"])
        if (
            math.hypot(x - ego_state.center.x, y - ego_state.center.y) > EGO_INIT_TOL_M
            or abs(angle_diff(ego["heading"], ego_state.center.heading)) > EGO_INIT_TOL_RAD
        ):
            raise RuntimeError(
                f"PufferDrive reset the ego to ({x:.3f}, {y:.3f}, {ego['heading']:.4f}), nuPlan starts it at "
                f"({ego_state.center.x:.3f}, {ego_state.center.y:.3f}, {ego_state.center.heading:.4f})"
            )

    # --- per tick -------------------------------------------------------------
    def _partner_objects(self, ego_state: EgoState, detections: DetectionsTracks):
        """Moving agents always; static clutter only inside lane / lane-connector polygons (curb-side barrier rows
        would otherwise fill the nearest slots); nearest num_partner_slots kept."""
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer

        map_api = self._initialization.map_api
        kept = []
        for obj in detections.tracked_objects.tracked_objects:
            if obj.tracked_object_type in AGENT_TYPE:
                kept.append(obj)
            elif obj.tracked_object_type in STATIC_TYPES:
                on_lane = self._static_on_lane.get(obj.track_token)
                if on_lane is None:
                    point = Point2D(obj.center.x, obj.center.y)
                    on_lane = bool(
                        map_api.is_in_layer(point, SemanticMapLayer.LANE)
                        or map_api.get_all_map_objects(point, SemanticMapLayer.LANE_CONNECTOR)
                    )
                    self._static_on_lane[obj.track_token] = on_lane
                if on_lane:
                    kept.append(obj)
        ox, oy = ego_state.center.x, ego_state.center.y
        kept.sort(key=lambda o: (o.center.x - ox) ** 2 + (o.center.y - oy) ** 2)
        return kept[: self._num_partner_slots]

    def _sync(self, ego_state: EgoState, detections: DetectionsTracks) -> None:
        objs = self._partner_objects(ego_state, detections)
        states = np.zeros((len(objs), 7), dtype=np.float32)
        types = np.zeros(len(objs), dtype=np.int32)
        for j, obj in enumerate(objs):
            x, y = self._frame.to_local(obj.center.x, obj.center.y)
            velocity = getattr(obj, "velocity", None)  # world frame; static objects have none
            states[j] = (
                x,
                y,
                float(obj.center.heading),
                velocity.x if velocity is not None else 0.0,
                velocity.y if velocity is not None else 0.0,
                obj.box.length,
                obj.box.width,
            )
            types[j] = AGENT_TYPE.get(obj.tracked_object_type, 1)
        self._env.cosim_set_partners(states, types)
        self._env.cosim_set_ego(**ego_to_scenario(ego_state, self._frame, self._pd_wheelbase))
        self._env.cosim_publish_observations()

    def _step(self, state: dict) -> tuple:
        import torch

        env = self._env
        with torch.no_grad():
            obs = torch.as_tensor(env.observations, device=self._device)
            action = select_action(
                self._policy, obs, state, self._deterministic, env.actions.shape, env.single_action_space
            )
        _, _, _, truncations, _ = env.step(action)
        if truncations[0]:
            raise RuntimeError("the PufferDrive co-sim episode ended while nuPlan is still simulating")
        ego = env.cosim_ego_state()
        x, y = self._frame.to_global(ego["x"], ego["y"])
        return float(x), float(y), ego["heading"], ego["vx"], ego["vy"]

    def rollout(self) -> list[tuple]:
        """Step 1 advances the persistent LSTM state and env; steps 2..rollout_steps run on copies and are undone."""
        poses = [self._step(self._state)]
        if self._rollout_steps > 1:
            self._env.cosim_snapshot()
            scratch = {k: v.clone() for k, v in self._state.items()}
            for _ in range(self._rollout_steps - 1):
                poses.append(self._step(scratch))
            self._env.cosim_restore()
        return poses

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        ego_state, detections = current_input.history.current_state
        if self._closed:
            raise RuntimeError("PufferDrivePlanner was closed (another scenario's planner took over the process)")
        if self._env is None:
            self._build(ego_state)
        self._sync(ego_state, detections)
        poses = self.rollout()
        return InterpolatedTrajectory(build_trajectory(ego_state, poses, self._dt, self._horizon_seconds))
