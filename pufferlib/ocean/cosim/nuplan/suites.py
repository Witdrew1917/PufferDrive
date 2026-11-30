"""Benchmark suites for scripts/eval_nuplan.py: simulator entry point, hydra config, data split."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from pufferlib.ocean.cosim.nuplan.config import REPO_DIR


NUPLAN_SEARCHPATH = (
    "pkg://pufferlib.ocean.cosim.nuplan.hydra_config",
    "pkg://tuplan_garage.planning.script.config.common",
    "pkg://tuplan_garage.planning.script.config.simulation",
    "pkg://nuplan.planning.script.config.common",
    "pkg://nuplan.planning.script.config.simulation",
    "pkg://nuplan.planning.script.experiments",
)
INTERPLAN_SEARCHPATH = (
    "pkg://interplan.planning.script.config.common",
    "pkg://interplan.planning.script.config.simulation",
    "pkg://interplan.planning.script.experiments",
) + NUPLAN_SEARCHPATH


@dataclass(frozen=True)
class Suite:
    simulator: (
        str  # "nuplan" (devkit run_simulation.py) | "interplan" (interPlan's, applies its scenario modifications)
    )
    challenges: tuple[str, ...]  # +simulation=<challenge> presets in hydra_config/simulation
    scenario_filter: str
    split: str  # nuPlan v1.1 DB split holding the suite's logs ($NUPLAN_DATA_ROOT/nuplan-v1.1/splits/<split>)

    @property
    def searchpath(self) -> tuple[str, ...]:
        return INTERPLAN_SEARCHPATH if self.simulator == "interplan" else NUPLAN_SEARCHPATH


SUITES: dict[str, Suite] = {
    # interPlan paper benchmark: 10 scenarios per type, 80 total (modified nuPlan test-split scenarios).
    "interplan10": Suite("interplan", ("interplan_pufferdrive",), "interplan10", "test"),
    "interplan_all": Suite("interplan", ("interplan_pufferdrive",), "benchmark_scenarios", "test"),
    # PDM's Val14 (tuplan_garage), reported by interPlan for reference: CLS-NR and CLS-R.
    "val14": Suite(
        "nuplan",
        ("closed_loop_nonreactive_agents_pufferdrive", "closed_loop_reactive_agents_pufferdrive"),
        "val14_split",
        "val",
    ),
}


def external_roots() -> dict[str, Path]:
    """Source checkouts of nuplan-devkit, interPlan, tuplan_garage (env var or ~/Repositories/<name>)."""
    home = Path.home() / "Repositories"
    roots = {
        "NUPLAN_DEVKIT_ROOT": Path(os.environ.get("NUPLAN_DEVKIT_ROOT", home / "nuplan-devkit")),
        "INTERPLAN_ROOT": Path(os.environ.get("INTERPLAN_ROOT", home / "interPlan")),
        "TUPLAN_GARAGE_ROOT": Path(os.environ.get("TUPLAN_GARAGE_ROOT", home / "tuplan_garage")),
    }
    missing = [f"{k}={v}" for k, v in roots.items() if not v.is_dir()]
    if missing:
        raise FileNotFoundError(f"missing checkouts ({', '.join(missing)}); see docs/nuplan_eval.md")
    return roots


def pythonpath(roots: dict[str, Path]) -> str:
    compat = Path(__file__).parent / "py310_compat"  # sitecustomize shim for interPlan on Python >= 3.10
    entries: list[str] = [str(compat), str(REPO_DIR)] + [str(p) for p in roots.values()]
    if os.environ.get("PYTHONPATH"):
        entries.append(os.environ["PYTHONPATH"])
    return os.pathsep.join(entries)


def run_simulation_script(suite: Suite, roots: dict[str, Path]) -> Path:
    if suite.simulator == "interplan":
        return roots["INTERPLAN_ROOT"] / "interplan" / "planning" / "script" / "run_simulation.py"
    return roots["NUPLAN_DEVKIT_ROOT"] / "nuplan" / "planning" / "script" / "run_simulation.py"


def split_dir(suite: Suite, data_root: str) -> Path:
    return Path(data_root) / "nuplan-v1.1" / "splits" / suite.split


def required_logs(suite: Suite) -> list[str]:
    """Log (DB) names the suite's scenario filter draws from."""
    import sys

    sys.path[:0] = [p for p in pythonpath(external_roots()).split(os.pathsep) if p not in sys.path]
    import pkg_resources
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_dir = pkg_resources.resource_filename("nuplan.planning.script.config", "simulation")
    overrides = [
        f"+simulation={suite.challenges[0]}",
        f"scenario_filter={suite.scenario_filter}",
        "hydra.searchpath=[" + ",".join(suite.searchpath) + "]",
    ]
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose("default_simulation", overrides=overrides)
    return list(OmegaConf.to_container(cfg.scenario_filter, resolve=True)["log_names"])
