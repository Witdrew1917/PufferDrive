"""Ego route and mission goal from nuPlan's PlannerInitialization.

The route is a lane-level path through the (PDM-corrected) route roadblocks; the
mission goal handed to PufferDrive is a single point on it: the SDC's goalPosition in
the runtime scenario, which drives the goal observation and the goal-directed
navigation route built from the map.
"""

from typing import Tuple

import numpy as np


GOAL_SOURCES = ("route_end", "mission_goal")


def route_blocks(map_api, route_roadblock_ids):
    """Route roadblock ids -> [roadblock or roadblock connector] (dedup, order kept, unknown ids dropped)."""
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    blocks = []
    for rid in dict.fromkeys(str(r) for r in route_roadblock_ids):
        block = map_api.get_map_object(rid, SemanticMapLayer.ROADBLOCK) or map_api.get_map_object(
            rid, SemanticMapLayer.ROADBLOCK_CONNECTOR
        )
        if block is not None and block.interior_edges:
            blocks.append(block)
    return blocks


def correct_route(ego_state, map_api, route_roadblock_ids):
    """PDM route correction (tuplan_garage): fixes routes that don't start under the ego or contain loops."""
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.route_utils import route_roadblock_correction

    blocks = {block.id: block for block in route_blocks(map_api, route_roadblock_ids)}
    return [str(rid) for rid in route_roadblock_correction(ego_state, map_api, blocks)]


def _lane_xy(lane) -> np.ndarray:
    return np.array([[p.x, p.y] for p in lane.baseline_path.discrete_path], dtype=np.float64)


def _wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def route_centerline(map_api, route_roadblock_ids, x: float, y: float, heading: float):
    """Lane path through the route roadblocks -> ((N, 2) centerline in nuPlan map coordinates, [lane ids]).

    PDM-style (ported from PufferDrive's nuplan_bridge.route_centerline): start at the
    on-route lane containing the ego with the smallest heading error, else a sibling lane
    of that roadblock, nearest first; Dijkstra over the route lanes to the last roadblock.
    The first lane is trimmed to the point nearest the ego.
    """
    from nuplan.common.actor_state.state_representation import Point2D
    from tuplan_garage.planning.simulation.planner.pdm_planner.utils.graph_search.dijkstra import Dijkstra

    blocks = route_blocks(map_api, route_roadblock_ids)
    if not blocks:
        return np.zeros((0, 2)), []
    route_lanes = {lane.id: lane for block in blocks for lane in block.interior_edges}
    ego_xy = np.array([x, y])

    def heading_error(lane):
        path = lane.baseline_path.discrete_path
        nearest = int(np.argmin(np.hypot(*(_lane_xy(lane) - ego_xy).T)))
        return abs(_wrap(path[nearest].heading - heading))

    def distance(lane):
        return float(np.min(np.hypot(*(_lane_xy(lane) - ego_xy).T)))

    containing = sorted((ln for ln in route_lanes.values() if ln.contains_point(Point2D(x, y))), key=heading_error)
    block_ids = [block.id for block in blocks]
    start_block = block_ids.index(containing[0].get_roadblock_id()) if containing else 0
    siblings = sorted((ln for ln in blocks[start_block].interior_edges if ln not in containing), key=distance)
    candidates = containing + siblings or sorted(route_lanes.values(), key=distance)[:1]

    path = []
    for start_lane in candidates:
        candidate_path, found = Dijkstra(start_lane, list(route_lanes.keys())).search(blocks[-1])
        if found:
            path = candidate_path
            break
        if len(candidate_path) > len(path):
            path = candidate_path

    lane_points = [_lane_xy(lane) for lane in path]
    start_idx = int(np.argmin(np.hypot(*(lane_points[0] - ego_xy).T)))
    lane_points[0] = lane_points[0][start_idx:]
    return np.concatenate(lane_points, axis=0), [str(lane.id) for lane in path]


def clip_polyline_to_disk(polyline: np.ndarray, cx: float, cy: float, radius: float) -> np.ndarray:
    """Prefix of `polyline` up to (excluding) its first vertex outside the disk."""
    polyline = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    outside = np.hypot(polyline[:, 0] - cx, polyline[:, 1] - cy) > radius
    end = int(np.argmax(outside)) if outside.any() else len(polyline)
    return polyline[:end]


def map_center(goal_source: str, ego_xy, mission_goal_xy, radius: float) -> tuple[float, float]:
    """Center of the scenario map disk: the ego, or - for a mission goal farther than `radius` - the
    ego/goal midpoint, so both fit (interPlan's lane-specific goals sit ~200-300 m ahead)."""
    ex, ey = float(ego_xy[0]), float(ego_xy[1])
    if goal_source != "mission_goal" or mission_goal_xy is None:
        return ex, ey
    gx, gy = float(mission_goal_xy[0]), float(mission_goal_xy[1])
    if np.hypot(gx - ex, gy - ey) <= radius:
        return ex, ey
    return 0.5 * (ex + gx), 0.5 * (ey + gy)


def select_goal(
    goal_source: str,
    centerline: np.ndarray,
    mission_goal_xy,
    center_xy,
    radius: float,
) -> np.ndarray:
    """Mission goal (2,) in nuPlan map coordinates; must lie inside the map disk (center_xy, radius).

    route_end: last route-centerline vertex before the route leaves the map disk (val14: nuPlan's DB
        mission goal can be far beyond the scenario).
    mission_goal: PlannerInitialization.mission_goal as is (interPlan: its "goal" modifications put the
        lane-change target only there; the route roadblocks don't pin the lane).
    """
    if goal_source not in GOAL_SOURCES:
        raise ValueError(f"goal_source must be one of {GOAL_SOURCES}, got {goal_source!r}")
    cx, cy = float(center_xy[0]), float(center_xy[1])
    if goal_source == "route_end":
        inside = clip_polyline_to_disk(centerline, cx, cy, radius)
        if len(inside) == 0:
            raise ValueError("route centerline starts outside the map disk; no route_end goal")
        return inside[-1].copy()
    if mission_goal_xy is None:
        raise ValueError("goal_source=mission_goal but the scenario has no mission goal; use route_end")
    goal = np.asarray(mission_goal_xy, dtype=np.float64).reshape(2)
    if np.hypot(goal[0] - cx, goal[1] - cy) > radius:
        raise ValueError(
            f"mission goal {goal.tolist()} is {np.hypot(goal[0] - cx, goal[1] - cy):.0f} m from the ego, "
            f"outside the {radius:.0f} m scenario map; use goal_source=route_end or a larger map radius"
        )
    return goal
