"""Precompute SMART teacher labels (receding-horizon, SDC only) for soft-label BC distillation.

The PufferDrive map folders (``--map-dirs``, e.g. the training and validation folders) define which
scenarios are labelled. Each map binary's scenario id is read from its header and matched to the catk cached
scenario ``<scenario_id>.pkl`` in ``--catk-dir`` (several catk splits may be given). For every match, 5
phase-shifted teacher-forced SMART passes are run and ``<out_dir>/<puffer_scenario_id>.npz`` is written
with the SDC's top-K next-token logits for every 10 Hz step (see ``pufferlib/ocean/smart/distill.py``).

The mapping is saved to ``<out_dir>/mapping.csv`` (``puffer_scenario_id,catk_scenario_id,catk_path,map_file``)
and can be passed to ``scripts/analyze/analyze_smart_wosac.py --mapping``. Since labels are keyed by
scenario id, one label directory serves both ``--teacher-labels`` and ``--teacher-val-labels``.

Usage:
    python scripts/build_smart_labels.py --ckpt path/to/smart.ckpt \
        --map-dirs resources/drive/binaries/training resources/drive/binaries/validation \
        --catk-dir /scratch/cache/SMART/training /scratch/cache/SMART/validation \
        --out-dir resources/drive/smart_labels

    # Only build / inspect the mapping:
    python scripts/build_smart_labels.py ... --mapping-only

    # Alternatives to --map-dirs: an existing mapping CSV (--mapping), or neither (every scenario in
    # --catk-dir, puffer id = catk id).
"""

import argparse
import os
from collections import Counter

import torch
from tqdm import tqdm

from pufferlib.ocean.smart import distill


def resolve_pairs(args):
    """``[(puffer_scenario_id, catk_pkl_path)]`` from --map-dirs, --mapping, or the catk directory listing."""
    if args.map_dirs:
        matched, unmatched = distill.build_scenario_mapping(args.map_dirs, args.catk_dir)
        mapping_path = args.mapping_out or os.path.join(args.out_dir, "mapping.csv")
        distill.save_mapping(mapping_path, matched)
        total = Counter(os.path.dirname(r["map_file"]) for r in matched + unmatched)
        missing = Counter(os.path.dirname(r["map_file"]) for r in unmatched)
        for d in args.map_dirs:
            print(
                f"{d}: {total[d] - missing[d]}/{total[d]} scenarios matched to catk (duplicates of earlier dirs not counted)"
            )
        if unmatched:
            examples = ", ".join(r["puffer_scenario_id"] for r in unmatched[:5])
            print(f"No catk scenario for {len(unmatched)} maps (e.g. {examples})")
        print(f"Mapping written to {mapping_path}")
        return [(r["puffer_scenario_id"], r["catk_path"]) for r in matched]
    if args.mapping:
        return sorted(distill.load_mapping(args.mapping, args.catk_dir[0]).items())
    return sorted((sid, path) for sid, path in distill.index_catk_dirs(args.catk_dir).items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catk-dir", required=True, nargs="+", help="catk cached scenario dir(s) (<id>.pkl)")
    parser.add_argument("--ckpt", default=None, help="SMART Lightning checkpoint (not needed with --mapping-only)")
    parser.add_argument("--out-dir", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--map-dirs", nargs="+", default=None, help="PufferDrive map folders (*.bin)")
    source.add_argument("--mapping", default=None, help="Existing mapping CSV (puffer_scenario_id,catk_...)")
    parser.add_argument("--mapping-out", default=None, help="Default: <out-dir>/mapping.csv")
    parser.add_argument("--mapping-only", action="store_true", help="Build the mapping, skip labelling")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--t-min", type=int, default=distill.DEFAULT_T_MIN)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.mapping_only and not args.map_dirs:
        parser.error("--mapping-only requires --map-dirs")
    if not args.mapping_only and args.ckpt is None:
        parser.error("--ckpt is required unless --mapping-only")
    if not args.mapping_only:
        distill.require_smart_deps()  # fail before the (slow) mapping step

    pairs = resolve_pairs(args)
    if args.mapping_only:
        return
    if not args.overwrite:
        pairs = [(p, c) for p, c in pairs if not os.path.exists(os.path.join(args.out_dir, f"{p}.npz"))]
    print(f"Labelling {len(pairs)} scenarios on {args.device}")

    teacher = distill.load_smart_teacher(args.ckpt, device=args.device)
    skipped = 0
    for start in tqdm(range(0, len(pairs), args.batch_size)):
        chunk = pairs[start : start + args.batch_size]
        scenarios, puffer_ids = [], []
        for puffer_id, path in chunk:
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
