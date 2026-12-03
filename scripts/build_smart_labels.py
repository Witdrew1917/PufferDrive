"""Precompute SMART teacher labels (receding-horizon, SDC only) for soft-label BC distillation.

For every catk cached scenario (``<scenario_id>.pkl``), runs 5 phase-shifted teacher-forced SMART passes
and writes ``<out_dir>/<puffer_scenario_id>.npz`` with the SDC's top-K next-token logits for every 10 Hz
step. See ``pufferlib/ocean/smart/distill.py``.

Usage:
    python scripts/build_smart_labels.py --catk-dir /scratch/cache/SMART/training \
        --ckpt path/to/smart.ckpt --out-dir resources/drive/smart_labels/training

    # Optional explicit mapping (CSV with header ``puffer_scenario_id,catk_scenario_id``);
    # default: identical ids, all scenarios in --catk-dir.
    python scripts/build_smart_labels.py ... --mapping mapping.csv
"""

import argparse
import csv
import os

import torch
from tqdm import tqdm

from pufferlib.ocean.smart import distill


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catk-dir", required=True, help="Directory of catk cached scenario .pkl files")
    parser.add_argument("--ckpt", required=True, help="SMART Lightning checkpoint")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mapping", default=None, help="CSV: puffer_scenario_id,catk_scenario_id")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--t-min", type=int, default=distill.DEFAULT_T_MIN)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.mapping is not None:
        with open(args.mapping) as f:
            pairs = [(r["puffer_scenario_id"], r["catk_scenario_id"]) for r in csv.DictReader(f)]
    else:
        pairs = [(p[:-4], p[:-4]) for p in sorted(os.listdir(args.catk_dir)) if p.endswith(".pkl")]

    if not args.overwrite:
        pairs = [(p, c) for p, c in pairs if not os.path.exists(os.path.join(args.out_dir, f"{p}.npz"))]
    print(f"Labelling {len(pairs)} scenarios on {args.device}")

    teacher = distill.load_smart_teacher(args.ckpt, device=args.device)
    skipped = 0
    for start in tqdm(range(0, len(pairs), args.batch_size)):
        chunk = pairs[start : start + args.batch_size]
        scenarios, puffer_ids = [], []
        for puffer_id, catk_id in chunk:
            path = os.path.join(args.catk_dir, f"{catk_id}.pkl")
            if not os.path.exists(path):
                skipped += 1
                continue
            sc = distill.load_catk_scenario(path)
            sdc = torch.where(sc["agent"]["role"][:, 0])[0]
            if len(sdc) != 1 or int(sc["agent"]["type"][sdc[0]]) != 0:  # SDC must be a vehicle
                skipped += 1
                continue
            scenarios.append(sc)
            puffer_ids.append(puffer_id)
        if not scenarios:
            continue

        labels = distill.label_scenarios(teacher, scenarios, topk=args.topk, t_min=args.t_min, device=args.device)
        for puffer_id, lab in zip(puffer_ids, labels):
            lab["scenario_id"] = puffer_id
            distill.save_labels(args.out_dir, lab)

    print(f"Done. Skipped {skipped} scenarios (missing or non-vehicle SDC).")


if __name__ == "__main__":
    main()
