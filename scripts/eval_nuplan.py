"""Closed-loop nuPlan / interPlan evaluation of a PufferDrive checkpoint (co-simulation via PufferDrivePlanner).

nuplan-devkit (or interPlan's entry point, which applies its scenario modifications) runs the simulation, moves
the ego with its LQR two_stage_controller and scores it; pufferlib/ocean/cosim/nuplan/planner.py plans each tick
with a policy rollout in a co-simulated PufferDrive env.
See docs/nuplan_eval.md for setup and data.

Usage
─────
  python scripts/eval_nuplan.py --suite interplan10 --checkpoint path/to/model.pt \
      [--config-ini my_training_overrides.ini] [--override env.dynamics_model=jerk ...]
  python scripts/eval_nuplan.py --suite val14 --challenge closed_loop_nonreactive_agents_pufferdrive ...
  # extra hydra overrides after `--`:
  python scripts/eval_nuplan.py ... -- planner.pufferdrive_planner.rollout_steps=20
  # browse a finished run in nuBoard (http://localhost:5006; needs only NUPLAN_MAPS_ROOT):
  python scripts/eval_nuplan.py --nuboard $NUPLAN_EXP_ROOT/pufferdrive_eval/<suite>/<timestamp>

Writes <out-dir>/<challenge>/ (devkit outputs) and <out-dir>/summary.json; exits 1 if any scenario failed
(the devkit drops failed scenarios from the score instead of scoring them 0).
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Dict, List, Optional


REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from pufferlib.ocean.cosim.nuplan.suites import (  # noqa: E402
    SUITES,
    Suite,
    external_roots,
    pythonpath,
    run_simulation_script,
    split_dir,
)


# metric_summary_callback (PDF histograms) is left out: crashes on pyarrow-backed read-only arrays
# summary.json is built from the aggregator parquet instead.
MAIN_CALLBACKS = "[time_callback,metric_file_callback,metric_aggregator_callback]"


def _quote(value) -> str:
    """Hydra override value: quoted string, so paths with special characters parse verbatim."""
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def hydra_overrides(
    suite: Suite,
    challenge: str,
    *,
    config_ini,
    config_overrides: Sequence[str],
    checkpoint,
    output_dir: Path,
    db_dir: Path,
    worker: str,
    limit,
    goal_source,
    planner_kwargs: dict[str, object],
    extra: Sequence[str] = (),
) -> list[str]:
    planner = "planner.pufferdrive_planner"
    overrides = [
        f"+simulation={challenge}",
        f"scenario_filter={suite.scenario_filter}",
        f"scenario_builder.data_root={_quote(db_dir)}",
        "planner=pufferdrive_planner",
        f"{planner}.config_ini={_quote(config_ini) if config_ini else 'null'}",
        f"{planner}.overrides=[" + ",".join(_quote(o) for o in config_overrides) + "]",
        f"{planner}.checkpoint={_quote(checkpoint) if checkpoint else 'null'}",
        f"worker={worker}",
        f"main_callback={MAIN_CALLBACKS}",
        f"experiment_name=pufferdrive_{suite.scenario_filter}",
        f"output_dir={_quote(output_dir)}",
        "hydra.searchpath=[" + ",".join(suite.searchpath) + "]",
        # devkit's legacy @hydra.main chdirs into output_dir; keep relative checkpoint / ini paths valid
        "hydra.job.chdir=False",
    ]
    if suite.simulator == "nuplan":
        # Presets keep the devkit default builder; interplan_pufferdrive selects interPlan's own.
        overrides.insert(2, "scenario_builder=nuplan")
    if goal_source:
        overrides.append(f"{planner}.goal_source={goal_source}")
    for key, value in planner_kwargs.items():
        if value is not None:
            overrides.append(f"{planner}.{key}={value}")
    if limit:
        overrides.append(f"scenario_filter.limit_total_scenarios={int(limit)}")
    return overrides + list(extra)


def _final_score(aggregator_dir: Path) -> dict[str, object] | None:
    import pandas as pd

    files = sorted(aggregator_dir.glob("*.parquet"))
    if not files:  # devkit writes none when every simulation failed
        return None
    if len(files) != 1:
        raise RuntimeError(f"expected one aggregator parquet in {aggregator_dir}, found {files}")
    df = pd.read_parquet(files[0])
    rows = df[df["scenario"] == "final_score"]
    if len(rows) != 1:
        raise RuntimeError(f"{files[0]}: no unique final_score row")
    row = rows.iloc[0].to_dict()
    return {k: (None if pd.isna(v) else v) for k, v in row.items() if k not in ("scenario", "log_name")}


def summarize(output_dir: Path) -> dict[str, object]:
    """Score + failure accounting of one devkit simulation output dir."""
    import pandas as pd

    reports = pd.read_parquet(output_dir / "runner_report.parquet")
    failed = reports[~reports["succeeded"]]
    summary = {
        "output_dir": str(output_dir),
        "num_simulations": int(len(reports)),
        "num_failed": int(len(failed)),
        "failed_scenarios": sorted(failed["scenario_name"].astype(str)),
        # distinct tracebacks -> count; one planner bug usually fails every scenario
        "errors": failed["error_message"].fillna("<no message>").astype(str).value_counts().to_dict(),
    }
    aggregator_dir = output_dir / "aggregator_metric"
    summary["final_score"] = _final_score(aggregator_dir) if aggregator_dir.is_dir() else None
    return summary


def nuboard_command(run_dir: Path, devkit_root: Path, port: int) -> list[str]:
    """run_nuboard.py over every challenge of a finished run (or a single challenge dir), through the launcher that
    lets the logs be viewed without their .db files (pufferlib/ocean/cosim/nuplan/nuboard.py)."""
    files = sorted(Path(run_dir).rglob("nuboard_*.nuboard"))
    if not files:
        raise FileNotFoundError(f"no nuboard_*.nuboard under {run_dir}")
    unused = _quote(Path(run_dir).resolve())  # data/sensor roots: never read, the logs carry the scenarios
    return [
        sys.executable,
        "-m",
        "pufferlib.ocean.cosim.nuplan.nuboard",
        str(devkit_root / "nuplan/planning/script/run_nuboard.py"),
        "simulation_path=[" + ",".join(_quote(f.resolve()) for f in files) + "]",
        "scenario_builder.db_files=[]",  # only the map factory is used; don't scan a split's .db files
        f"scenario_builder.data_root={unused}",
        f"scenario_builder.sensor_root={unused}",
        f"port_number={port}",
    ]


def nuboard_db_dirs(split_dir: Optional[str], data_root: Optional[str]) -> list[str]:
    """Local dirs searched for the logs' .db files: --split-dir, else every <data-root>/nuplan-v1.1/splits/<split>."""
    if split_dir:
        return [split_dir]
    if not data_root:
        return []
    return sorted(str(d) for d in (Path(data_root) / "nuplan-v1.1" / "splits").glob("*") if d.is_dir())


def missing_dbs(run_dir: Path, db_dirs: Sequence[str]) -> list[str]:
    """Logs of a run (simulation_log/<planner>/<scenario type>/<log>/<token>/) without a local <log>.db."""
    logs = {p.parent.parent.name for p in Path(run_dir).rglob("simulation_log/*/*/*/*/*.msgpack.xz")}
    return sorted(log for log in logs if not any((Path(d) / f"{log}.db").is_file() for d in db_dirs))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=sorted(SUITES), help="required unless --nuboard")
    parser.add_argument("--config-ini", help=".ini layered onto drive.ini: the checkpoint's training config")
    parser.add_argument(
        "--override", action="append", default=[], help="section.key=value config override (repeatable)"
    )
    parser.add_argument("--nuboard", metavar="RUN_DIR", help="view a finished run in nuBoard instead of evaluating")
    parser.add_argument("--port", type=int, default=5006, help="nuBoard port")
    parser.add_argument("--checkpoint", help="policy weights; omit for random weights (wiring test)")
    parser.add_argument("--challenge", action="append", help="subset of the suite's challenges (repeatable)")
    parser.add_argument("--worker", default="sequential", choices=("sequential", "ray_distributed"))
    parser.add_argument("--limit", type=int, help="limit_total_scenarios (smoke runs)")
    parser.add_argument("--goal-source", choices=("route_end", "mission_goal"), help="default: per suite preset")
    parser.add_argument("--map-radius", type=float)
    parser.add_argument("--num-partner-slots", type=int)
    parser.add_argument("--rollout-steps", type=int, help="policy rollout steps per tick (default 10)")
    parser.add_argument("--device", help="policy device (default cpu)")
    parser.add_argument("--out-dir", help="default: $NUPLAN_EXP_ROOT/pufferdrive_eval/<suite>/<timestamp>")
    parser.add_argument("--data-root", default=os.environ.get("NUPLAN_DATA_ROOT"))
    parser.add_argument(
        "--split-dir", help="dir holding the suite's <log>.db files; default: <data-root>/nuplan-v1.1/splits/<split>"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    args = parser.parse_args(argv)

    if args.nuboard:
        if not os.environ.get("NUPLAN_MAPS_ROOT"):
            parser.error("NUPLAN_MAPS_ROOT is not set (nuBoard draws the maps)")
        roots = external_roots()
        # The logs pickle interPlan scenarios and PufferDrivePlanner: unpickling needs the eval's PYTHONPATH.
        cmd = nuboard_command(Path(args.nuboard), roots["NUPLAN_DEVKIT_ROOT"], args.port)
        print(" \\\n  ".join(cmd), flush=True)
        db_dirs = nuboard_db_dirs(args.split_dir, args.data_root)
        missing = missing_dbs(Path(args.nuboard), db_dirs)
        if missing:
            print(
                f"{len(missing)} log(s) have no local .db (searched: {', '.join(db_dirs) or 'nothing'}; set "
                "--split-dir or --data-root): their scenarios are shown without expert trajectory, mission goal, "
                "route and traffic lights.",
                flush=True,
            )
        if args.dry_run:
            return 0
        print(
            f"nuBoard: http://localhost:{args.port} (from a laptop: ssh -L {args.port}:{socket.gethostname()}:{args.port} <login node>)"
        )
        env = dict(os.environ, PYTHONPATH=pythonpath(roots), PUFFERDRIVE_NUBOARD_DB_DIRS=os.pathsep.join(db_dirs))
        return subprocess.run(cmd, env=env, cwd=REPO_DIR).returncode
    if args.suite is None:
        parser.error("--suite is required")

    for var in ("NUPLAN_DATA_ROOT", "NUPLAN_MAPS_ROOT", "NUPLAN_EXP_ROOT"):
        if not os.environ.get(var) and not args.dry_run:
            parser.error(f"{var} is not set (see docs/nuplan_eval.md)")
    suite = SUITES[args.suite]
    challenges = args.challenge or list(suite.challenges)
    unknown = set(challenges) - set(suite.challenges)
    if unknown:
        parser.error(f"{sorted(unknown)} not in suite {args.suite}: {suite.challenges}")

    config_ini = Path(args.config_ini).resolve() if args.config_ini else None
    if config_ini and not config_ini.is_file():
        parser.error(f"config ini not found: {config_ini}")
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else None
    if checkpoint and not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    exp_root = os.environ.get("NUPLAN_EXP_ROOT", "/tmp/nuplan_exp")
    out_dir = Path(
        args.out_dir or Path(exp_root) / "pufferdrive_eval" / args.suite / time.strftime("%Y.%m.%d.%H.%M.%S")
    )
    data_root = args.data_root or "${NUPLAN_DATA_ROOT}"
    db_dir = Path(args.split_dir).resolve() if args.split_dir else split_dir(suite, data_root)
    if not args.dry_run:
        maps_index = Path(os.environ["NUPLAN_MAPS_ROOT"]) / "nuplan-maps-v1.0.json"
        for required in (maps_index, db_dir):
            if not required.exists():
                parser.error(f"{required} missing; see docs/nuplan_eval.md")

    roots = external_roots()
    env = dict(os.environ, PYTHONPATH=pythonpath(roots))
    script = run_simulation_script(suite, roots)
    planner_kwargs = {
        "map_radius": args.map_radius,
        "num_partner_slots": args.num_partner_slots,
        "rollout_steps": args.rollout_steps,
        "device": args.device,
    }

    summaries = {}
    for challenge in challenges:
        overrides = hydra_overrides(
            suite,
            challenge,
            config_ini=config_ini,
            config_overrides=args.override,
            checkpoint=checkpoint,
            output_dir=out_dir / challenge,
            db_dir=db_dir,
            worker=args.worker,
            limit=args.limit,
            goal_source=args.goal_source,
            planner_kwargs=planner_kwargs,
            extra=extra,
        )
        cmd = [sys.executable, str(script), *overrides]
        print(" \\\n  ".join(cmd), flush=True)
        if args.dry_run:
            continue
        subprocess.run(cmd, env=env, cwd=REPO_DIR, check=True)
        summaries[challenge] = summarize(out_dir / challenge)
    if args.dry_run:
        return 0

    summary = {
        "suite": args.suite,
        "config_ini": str(config_ini) if config_ini else None,
        "overrides": args.override,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "challenges": summaries,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    for challenge, s in summaries.items():
        score = (s["final_score"] or {}).get("score")
        print(f"{challenge}: score={score} simulations={s['num_simulations']} failed={s['num_failed']}")
    print(f"summary: {out_dir / 'summary.json'}")
    if any(s["num_failed"] for s in summaries.values()):
        for s in summaries.values():
            for error, count in s["errors"].items():
                print(f"--- {count} simulation(s) failed with:\n{error}", file=sys.stderr)
        print("FAILED scenarios are excluded from the devkit score; see summary.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
