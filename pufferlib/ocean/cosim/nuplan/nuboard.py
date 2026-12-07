"""nuBoard on a machine without the nuPlan DBs: only the maps are needed.

The simulation logs pickle each scenario with the paths of the machine that ran it. Unpickling re-runs the
scenario's __init__, which opens (or tries to download) the scenario's .db. The logs already hold everything nuBoard
plays back (ego, agents, planned trajectories); the DB only adds the expert trajectory, mission goal, route and
traffic lights. This launcher patches the scenario classes, then runs the devkit's run_nuboard.py:

- a stored map root that doesn't exist here is replaced by $NUPLAN_MAPS_ROOT;
- a missing .db is looked up by file name in $PUFFERDRIVE_NUBOARD_DB_DIRS (os.pathsep-separated);
- if it isn't found, the DB-only overlays are left out (no expert trajectory, goal, route or traffic lights).

    python -m pufferlib.ocean.cosim.nuplan.nuboard <run_nuboard.py> [hydra overrides]   # see eval_nuplan.py --nuboard
"""

import inspect
import os
import runpy
import sys
from pathlib import Path
from typing import Optional, Sequence

NO_DB = "_pufferdrive_no_db"


def find_db(stored_path: str, db_dirs: Sequence[str]) -> Optional[str]:
    for d in db_dirs:
        candidate = Path(d) / Path(stored_path).name
        if candidate.is_file():
            return str(candidate)
    return None


def _resolve(args: dict, maps_root: Optional[str], db_dirs: Sequence[str]) -> bool:
    """Rewrite the stored map / DB paths in bound __init__ arguments to local ones; returns whether the DB exists."""
    if maps_root and not os.path.isdir(args["map_root"]):
        args["map_root"] = maps_root
    if not os.path.exists(args["log_file_load_path"]):
        local = find_db(args["log_file_load_path"], db_dirs)
        if local:
            args["log_file_load_path"] = local
            args["data_root"] = str(Path(local).parent)
    return os.path.exists(args["log_file_load_path"])


def _without_db(cls, name: str, fallback) -> None:
    original = getattr(cls, name)

    def method(self, *args, **kwargs):
        if getattr(self, NO_DB, False):
            return fallback()
        return original(self, *args, **kwargs)

    setattr(cls, name, method)


def patch_maps_db(maps_root: Optional[str]) -> None:
    """The simulation history pickles the map API's GPKGMapsDB, which reopens the stored map root on unpickling."""
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB

    init = GPKGMapsDB.__init__

    def __init__(self, map_version: str, map_root: str) -> None:
        if maps_root and not os.path.isdir(map_root):
            map_root = maps_root
        init(self, map_version, map_root)

    GPKGMapsDB.__init__ = __init__


def patch_scenarios(maps_root: Optional[str], db_dirs: Sequence[str]) -> None:
    from nuplan.planning.scenario_builder.nuplan_db import nuplan_scenario

    patch_maps_db(maps_root)
    scenario_cls = nuplan_scenario.NuPlanScenario
    init = scenario_cls.__init__
    signature = inspect.signature(init)
    download = nuplan_scenario.download_file_if_necessary

    def __init__(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        has_db = _resolve(bound.arguments, maps_root, db_dirs)
        if has_db:
            init(*bound.args, **bound.kwargs)
        else:
            # keep the stored path (log name / token stay valid) instead of creating its data_root and downloading
            nuplan_scenario.download_file_if_necessary = lambda data_root, path, verbose=False: path
            try:
                init(*bound.args, **bound.kwargs)
            finally:
                nuplan_scenario.download_file_if_necessary = download
        setattr(self, NO_DB, not has_db)

    scenario_cls.__init__ = __init__
    fallbacks = {
        "get_expert_ego_trajectory": list,
        "get_mission_goal": lambda: None,
        "get_expert_goal_state": lambda: None,
        "get_route_roadblock_ids": list,
        "get_traffic_light_status_at_iteration": lambda: iter(()),
    }
    classes = [scenario_cls]

    try:
        from interplan.planning.scenario_builder.nuplan_db import modified_nuplan_scenario
    except ImportError:
        modified_nuplan_scenario = None
    if modified_nuplan_scenario is not None:
        modified_cls = modified_nuplan_scenario.ModifiedNuPlanScenario
        modified_init = modified_cls.__init__
        modified_signature = inspect.signature(modified_init)

        def modified__init__(self, *args, **kwargs):
            bound = modified_signature.bind(self, *args, **kwargs)
            if _resolve(bound.arguments, maps_root, db_dirs):
                modified_init(*bound.args, **bound.kwargs)
                return
            # interPlan's __init__ reads the DB (initial ego lane, agent modifications, expert route): skip it
            base = {k: v for k, v in bound.arguments.items() if k not in ("self", "modification")}
            scenario_cls.__init__(self, **base)
            modification = bound.arguments.get("modification")
            self.modification = dict(getattr(modification, "dictionary", modification) or {})
            self.mod_details = None
            self.goal_location = None
            self.agents_modifier = None
            self.modified_initial_ego_speed = None
            self.expert_route_roadblock_ids = []
            self.expert_route_lane_sequence = []

        modified_cls.__init__ = modified__init__
        classes.append(modified_cls)

    for cls in classes:
        for name, fallback in fallbacks.items():
            if cls is scenario_cls or name in vars(cls):
                _without_db(cls, name, fallback)


def main(argv: Sequence[str]) -> None:
    script, *overrides = argv
    db_dirs = [d for d in os.environ.get("PUFFERDRIVE_NUBOARD_DB_DIRS", "").split(os.pathsep) if d]
    patch_scenarios(os.environ.get("NUPLAN_MAPS_ROOT"), db_dirs)
    sys.argv = [script, *overrides]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
