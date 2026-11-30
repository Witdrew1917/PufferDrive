"""Runtime nuPlan -> PufferDrive scenario (legacy .bin + .znavi) builder for co-simulation.

Builds a gpudrive-schema scenario dict straight from the devkit map API and the
initial ego state (no offline JSON conversion), then compiles it with the same
writer as the training maps (drive.save_map_binary) and builds its navigation
sidecar (drive.write_navigation_sidecar), so the SDC's route to whatever goal the
evaluation picks comes from the regular ZNavigation builder. Output is cached per
scenario + build inputs.

Scenario contents (frame: see transform.LocalFrame):
- roads: lane + lane-connector baselines (lanes), lane boundaries not on the
  drivable-area outline (broken road lines), the drivable-area outline
  (roadblocks + roadblock connectors + carparks) clipped to the map disk (road
  edges), crosswalk outlines;
- objects: the SDC (t0 state held for the whole log, goalPosition = mission goal)
  and `num_partner_slots` static placeholders that Drive.cosim_set_partners
  overwrites every tick (see pufferlib/ocean/drive/drive_cosim.h).

Known simplifications: every lane boundary is a broken line (no solid/double
lines), no stop lines / traffic lights / speed bumps.
"""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from pufferlib.ocean.cosim.nuplan import route as route_lib
from pufferlib.ocean.cosim.nuplan.transform import LocalFrame


BUILDER_VERSION = 1

# Waymo-style map_element_id codes understood by drive.save_map_binary.
LANE_ELEMENT_ID = 2  # surface street
BROKEN_LINE_ELEMENT_ID = 6  # broken single white
ROAD_EDGE_ELEMENT_ID = 15  # road edge boundary
CROSSWALK_ELEMENT_ID = 18

DEFAULT_SPEED_LIMIT_MPS = 13.89  # nuPlan lanes without a speed limit
EDGE_DEDUP_TOLERANCE_M = 0.3  # lane boundary within this of the drivable outline is that outline
SEGMENT_BUDGET = 5000  # road-graph size of the largest training maps; keeps navigation build and grid cheap
RADIUS_SHRINK = 0.8
MIN_RADIUS_M = 60.0

PLACEHOLDER_ID_BASE = 100000
PLACEHOLDER_LENGTH_M = 4.5
PLACEHOLDER_WIDTH_M = 1.9
PLACEHOLDER_SPACING_M = 10.0

# drive.save_map_binary's polyline simplification, so runtime maps match training maps.
POLYLINE_REDUCTION_THRESHOLD = 0.1
MAX_SEGMENT_LENGTH = 250.0
TRAJECTORY_LENGTH = 91  # drive.save_map_binary writes 91 samples per object
SCENARIO_ID_SIZE = 16  # drive.save_map_binary: struct "16s"
MAX_PARTNER_SLOTS = 31  # MAX_AGENTS (drive.h) - the SDC


@dataclass(frozen=True)
class EgoInit:
    """Initial ego box center state in nuPlan map coordinates."""

    x: float
    y: float
    heading: float
    vx: float
    vy: float
    length: float
    width: float
    height: float


@dataclass
class MapPolylines:
    """Map features in nuPlan map coordinates; each polyline is an (N, 2) array."""

    lanes: list[tuple[np.ndarray, float]]  # (centerline, speed limit m/s)
    road_lines: list[np.ndarray]
    road_edges: list[np.ndarray]
    crosswalks: list[np.ndarray]


@dataclass
class BuiltScenario:
    bin_path: str
    frame: LocalFrame
    goal_xy: tuple[float, float]  # nuPlan map coordinates
    route_lane_ids: list[str]
    radius: float
    num_partner_slots: int
    sdc_goal_index: int  # SDC's navigation goal in the .znavi sidecar; -1 when no lane route reaches the goal


def ego_init_from_state(ego_state) -> EgoInit:
    """devkit EgoState -> EgoInit (velocity rotated from the ego frame into the map frame)."""
    heading = float(ego_state.center.heading)
    v = ego_state.dynamic_car_state.center_velocity_2d
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    params = ego_state.car_footprint.vehicle_parameters
    return EgoInit(
        x=float(ego_state.center.x),
        y=float(ego_state.center.y),
        heading=heading,
        vx=float(v.x * cos_h - v.y * sin_h),
        vy=float(v.x * sin_h + v.y * cos_h),
        length=float(params.length),
        width=float(params.width),
        height=float(params.height),
    )


def _xy(points) -> np.ndarray:
    return np.array([[p.x, p.y] for p in points], dtype=np.float64).reshape(-1, 2)


def _lines_of(geometry) -> list[np.ndarray]:
    """shapely (multi)line/polygon boundary -> list of (N, 2) arrays with >= 2 points."""
    if geometry.is_empty:
        return []
    if geometry.geom_type in ("LineString", "LinearRing"):
        return [np.asarray(geometry.coords, dtype=np.float64)[:, :2]]
    if geometry.geom_type == "Polygon":
        return _lines_of(geometry.exterior) + [l for ring in geometry.interiors for l in _lines_of(ring)]
    if hasattr(geometry, "geoms"):
        return [line for part in geometry.geoms for line in _lines_of(part)]
    return []


def extract_map(map_api, center_xy, radius: float) -> MapPolylines:
    """Map features near center_xy (nuPlan map frame) from the devkit map API."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    layers = [L.LANE, L.LANE_CONNECTOR, L.ROADBLOCK, L.ROADBLOCK_CONNECTOR, L.CARPARK_AREA, L.CROSSWALK]
    objects = map_api.get_proximal_map_objects(Point2D(float(center_xy[0]), float(center_xy[1])), radius, layers)
    disk = Point(float(center_xy[0]), float(center_xy[1])).buffer(radius)

    lanes = []
    for lane in objects[L.LANE] + objects[L.LANE_CONNECTOR]:
        speed = lane.speed_limit_mps
        lanes.append((_xy(lane.baseline_path.discrete_path), float(speed) if speed else DEFAULT_SPEED_LIMIT_MPS))

    drivable = unary_union(
        [obj.polygon for layer in (L.ROADBLOCK, L.ROADBLOCK_CONNECTOR, L.CARPARK_AREA) for obj in objects[layer]]
    ).buffer(0)
    outline = drivable.boundary
    road_edges = _lines_of(outline.intersection(disk))

    road_lines, seen = [], set()
    for lane in objects[L.LANE]:
        for boundary in (lane.left_boundary, lane.right_boundary):
            if boundary.id in seen:
                continue
            seen.add(boundary.id)
            xy = _xy(boundary.discrete_path)
            if len(xy) < 2 or not LineString(xy).intersects(disk):
                continue
            if max(outline.distance(Point(*p)) for p in xy) <= EDGE_DEDUP_TOLERANCE_M:
                continue  # already a road edge
            road_lines.append(xy)

    crosswalks = [np.asarray(cw.polygon.exterior.coords, dtype=np.float64)[:, :2] for cw in objects[L.CROSSWALK]]
    return MapPolylines(lanes=lanes, road_lines=road_lines, road_edges=road_edges, crosswalks=crosswalks)


def _road(road_id: int, kind: str, element_id: int, xy: np.ndarray, frame: LocalFrame) -> dict:
    lx, ly = frame.to_local(xy[:, 0], xy[:, 1])
    return {
        "id": road_id,
        "type": kind,
        "map_element_id": element_id,
        "geometry": [{"x": float(x), "y": float(y), "z": 0.0} for x, y in zip(lx, ly)],
    }


def _held_object(obj_id: int, x: float, y: float, heading: float, vx: float, vy: float, **fields) -> dict:
    """Object holding one state for the whole log (valid at every sample, so the env creates it)."""
    return {
        "id": obj_id,
        "type": "vehicle",
        "mark_as_expert": 0,
        "position": [{"x": x, "y": y, "z": 0.0}] * TRAJECTORY_LENGTH,
        "heading": [heading] * TRAJECTORY_LENGTH,
        "velocity": [{"x": vx, "y": vy, "z": 0.0}] * TRAJECTORY_LENGTH,
        "valid": [1] * TRAJECTORY_LENGTH,
        **fields,
    }


def _placeholder(index: int, frame_x: float, frame_y: float, heading: float) -> dict:
    """Static partner slot parked behind the ego, rows of 10, never overlapping each other or the ego."""
    back, side = -(2 + index % 10) * PLACEHOLDER_SPACING_M, (index // 10) * PLACEHOLDER_SPACING_M
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    return _held_object(
        PLACEHOLDER_ID_BASE + index,
        frame_x + back * cos_h - side * sin_h,
        frame_y + back * sin_h + side * cos_h,
        heading,
        0.0,
        0.0,
        length=PLACEHOLDER_LENGTH_M,
        width=PLACEHOLDER_WIDTH_M,
        height=1.5,
    )


def build_scenario_dict(
    map_polylines: MapPolylines,
    ego: EgoInit,
    goal_xy,
    frame: LocalFrame,
    num_partner_slots: int,
    scenario_id: str,
) -> dict:
    """gpudrive-schema scenario dict (frame-local coordinates); object 0 is the SDC."""
    roads, road_id = [], 1
    for xy, _speed in map_polylines.lanes:
        roads.append(_road(road_id, "lane", LANE_ELEMENT_ID, xy, frame))
        road_id += 1
    for kind, element_id, polylines in (
        ("road_line", BROKEN_LINE_ELEMENT_ID, map_polylines.road_lines),
        ("road_edge", ROAD_EDGE_ELEMENT_ID, map_polylines.road_edges),
        ("crosswalk", CROSSWALK_ELEMENT_ID, map_polylines.crosswalks),
    ):
        for xy in polylines:
            roads.append(_road(road_id, kind, element_id, xy, frame))
            road_id += 1

    ex, ey = (float(v) for v in frame.to_local(ego.x, ego.y))
    gx, gy = (float(v) for v in frame.to_local(goal_xy[0], goal_xy[1]))
    sdc = _held_object(
        0,
        ex,
        ey,
        ego.heading,
        ego.vx,
        ego.vy,
        length=ego.length,
        width=ego.width,
        height=ego.height,
        goalPosition={"x": gx, "y": gy, "z": 0.0},
    )
    objects = [sdc] + [_placeholder(k, ex, ey, ego.heading) for k in range(num_partner_slots)]
    return {
        "scenario_id": scenario_id,
        "objects": objects,
        "roads": roads,
        "metadata": {"sdc_track_index": 0, "tracks_to_predict": []},
    }


def segment_count(scenario: dict) -> int:
    """Road-graph segments after drive.save_map_binary's polyline simplification."""
    from pufferlib.ocean.drive.drive import simplify_polyline

    total = 0
    for road in scenario["roads"]:
        geometry = road["geometry"]
        if len(geometry) < 2:
            continue
        if len(geometry) > 10 and road["map_element_id"] <= 16:
            geometry = simplify_polyline(geometry, POLYLINE_REDUCTION_THRESHOLD, MAX_SEGMENT_LENGTH)
        total += len(geometry) - 1
    return total


def read_sdc_goal_index(bin_path) -> int:
    """Navigation goal of object 0 (the SDC) from the map's .znavi sidecar (layout: zbin.h znavi_write_sidecar)."""
    import struct

    from pufferlib.ocean.drive.drive import navigation_sidecar_path

    data = Path(navigation_sidecar_path(str(bin_path))).read_bytes()
    if data[:4] != b"ZNAV":
        raise ValueError(f"{bin_path}: not a navigation sidecar")
    _num_roads, num_objects, num_lines, _num_goals, _samples = struct.unpack_from("5i", data, 20)
    if num_objects < 1:
        raise ValueError(f"{bin_path}: sidecar without objects")
    return struct.unpack_from("i", data, 40 + 12 * num_lines)[0]


def compile_scenario(scenario: dict, out_dir, bin_name: str = "map_000.bin") -> Path:
    """Write scenario.json, out_dir/bin_name (drive.save_map_binary) and its .znavi navigation sidecar."""
    from pufferlib.ocean.drive.drive import save_map_binary, write_navigation_sidecar

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scenario.json").write_text(json.dumps(scenario))
    bin_path = out_dir / bin_name
    save_map_binary(scenario, str(bin_path), 0)
    write_navigation_sidecar(str(bin_path), overwrite=True)
    return bin_path


def _cache_key(payload: dict) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_scenario(
    map_api,
    ego_state,
    route_roadblock_ids,
    mission_goal_xy: tuple[float, float] | None,
    scenario_name: str,
    cache_dir: str,
    goal_source: str = "route_end",
    radius: float = 200.0,
    num_partner_slots: int = MAX_PARTNER_SLOTS,
    goal_margin_m: float = 10.0,
    correct_route: bool = True,
) -> BuiltScenario:
    """devkit map + initial ego -> cached map_000.bin + .znavi (+ scenario.json / build_info.json beside it).

    The map radius shrinks by RADIUS_SHRINK until the road graph fits SEGMENT_BUDGET.
    route_end goals are taken goal_margin_m inside the map disk so the lane graph
    around the goal is complete.
    """
    if not 1 <= num_partner_slots <= MAX_PARTNER_SLOTS:
        raise ValueError(f"num_partner_slots must be in [1, {MAX_PARTNER_SLOTS}], got {num_partner_slots}")
    ego = ego_init_from_state(ego_state)
    route_ids = [str(r) for r in route_roadblock_ids]
    if correct_route:
        route_ids = route_lib.correct_route(ego_state, map_api, route_ids)

    key = _cache_key(
        {
            "version": BUILDER_VERSION,
            "scenario": scenario_name,
            "ego": [round(v, 3) for v in asdict(ego).values()],
            "route": route_ids,
            "mission_goal": None if mission_goal_xy is None else [round(float(v), 3) for v in mission_goal_xy],
            "goal_source": goal_source,
            "radius": radius,
            "slots": num_partner_slots,
            "margin": goal_margin_m,
        }
    )
    out_dir = Path(cache_dir) / re.sub(r"[^A-Za-z0-9_.-]", "_", scenario_name) / key
    bin_path, info_path = out_dir / "map_000.bin", out_dir / "build_info.json"
    if bin_path.exists() and info_path.exists():
        info = json.loads(info_path.read_text())
        return BuiltScenario(
            bin_path=str(bin_path),
            frame=LocalFrame(**info["frame"]),
            goal_xy=tuple(info["goal_xy"]),
            route_lane_ids=info["route_lane_ids"],
            radius=info["radius"],
            num_partner_slots=info["num_partner_slots"],
            sdc_goal_index=info["sdc_goal_index"],
        )

    centerline, lane_ids = route_lib.route_centerline(map_api, route_ids, ego.x, ego.y, ego.heading)
    frame = LocalFrame(ego.x, ego.y)
    scenario_id = key  # SCENARIO_ID_SIZE bytes; the scenario name is in build_info.json
    current_radius = radius
    while True:
        goal_radius = current_radius - goal_margin_m
        center = route_lib.map_center(goal_source, (ego.x, ego.y), mission_goal_xy, goal_radius)
        if np.hypot(center[0] - ego.x, center[1] - ego.y) > goal_radius:
            raise ValueError(
                f"{scenario_name}: mission goal {list(mission_goal_xy)} too far from the ego for a "
                f"{current_radius:.0f} m map (radius shrinks to fit {SEGMENT_BUDGET} road segments)"
            )
        goal_xy = route_lib.select_goal(goal_source, centerline, mission_goal_xy, center, goal_radius)
        polylines = extract_map(map_api, center, current_radius)
        scenario = build_scenario_dict(polylines, ego, goal_xy, frame, num_partner_slots, scenario_id)
        segments = segment_count(scenario)
        if segments <= SEGMENT_BUDGET:
            break
        if current_radius * RADIUS_SHRINK < MIN_RADIUS_M:
            raise ValueError(
                f"{scenario_name}: {segments} road segments > {SEGMENT_BUDGET} even at {current_radius:.0f} m radius"
            )
        current_radius *= RADIUS_SHRINK

    tmp_dir = out_dir / f"tmp{os.getpid()}"
    tmp_bin = compile_scenario(scenario, tmp_dir)
    sdc_goal_index = read_sdc_goal_index(tmp_bin)
    built = BuiltScenario(
        bin_path=str(bin_path),
        frame=frame,
        goal_xy=(float(goal_xy[0]), float(goal_xy[1])),
        route_lane_ids=lane_ids,
        radius=current_radius,
        num_partner_slots=num_partner_slots,
        sdc_goal_index=int(sdc_goal_index),
    )
    info = asdict(built)
    info["frame"] = asdict(frame)
    info["route_roadblock_ids"] = route_ids
    info["segments"] = segments
    info["map_center"] = [float(center[0]), float(center[1])]
    info["scenario_name"] = scenario_name
    # The sidecar is bound to the map bytes (CRC + size), so both move unchanged; build_info.json last marks it done.
    from pufferlib.ocean.drive.drive import navigation_sidecar_path

    os.replace(tmp_dir / "scenario.json", out_dir / "scenario.json")
    os.replace(navigation_sidecar_path(str(tmp_bin)), navigation_sidecar_path(str(bin_path)))
    os.replace(tmp_bin, bin_path)
    tmp_dir.rmdir()
    info_path.write_text(json.dumps(info, indent=2))
    return built
