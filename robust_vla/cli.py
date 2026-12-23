import argparse
from pathlib import Path

import numpy as np

from .checkpoints import (export_checkpoint, extract_adapter, paired_vectors,
                          read_json, save_vector, write_json)
from .core import merge
from .selection import candidate_grid, shortlist, select, read_candidates
from .evaluation import summarize, adaptation_check, validation_scores


def parser():
    root = argparse.ArgumentParser(prog="robust_vla")
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    for name in ("base", "adapter", "output"):
        p.add_argument("--"+name, required=True)
    p = sub.add_parser("grid")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("merge")
    for name in ("cam", "blur", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--method", choices=["average", "ta", "ties", "masked_ta", "masked_ties"])
    p.add_argument("--alpha", type=float, default=1)
    p.add_argument("--density", type=float, default=1)
    p.add_argument("--threshold", type=float)
    p.add_argument("--random-mask-seed", type=int)
    p.add_argument("--candidates")
    p.add_argument("--candidate-id")
    p = sub.add_parser("export")
    for name in ("base", "delta", "output"):
        p.add_argument("--"+name, required=True)
    p = sub.add_parser("shortlist")
    for name in ("grid", "offline", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--top-k", type=int, default=3)
    p = sub.add_parser("validation-scores")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("select")
    for name in ("shortlist", "rollouts", "output"):
        p.add_argument("--"+name, required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--baseline", default="B3")
    p.add_argument("--best")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("adaptation-check")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--expert", default="B2-Camera")
    p.add_argument("--baseline", default="B1")
    p.add_argument("--seed", type=int, default=42)
    return root


def main():
    args = parser().parse_args()
    if args.command == "extract":
        extract_adapter(args.base, args.adapter, args.output)
    elif args.command == "grid":
        write_json(args.output, candidate_grid(read_json(args.config)))
    elif args.command == "merge":
        if args.candidates:
            if not args.candidate_id:
                raise ValueError("Supply --candidate-id")
            cfg = read_candidates(args.candidates)[args.candidate_id]
        else:
            if not args.method:
                raise ValueError("Supply --method or candidate grid")
            cfg = {"method": args.method, "alpha": args.alpha, "density": args.density, "threshold": args.threshold}
        vectors, metadata = paired_vectors([args.cam, args.blur])
        delta, mask, report = merge(vectors, cfg["method"], cfg["alpha"], cfg["density"],
                                    cfg["threshold"], args.random_mask_seed)
        save_vector(args.output, delta, {"base_id": metadata[0]["base_id"], "config": cfg,
                                        "random_mask_seed": args.random_mask_seed,
                                        "expert_sources": metadata, "diagnostics": report})
        if mask is not None:
            np.savez(Path(args.output).with_suffix(".mask.npz"), **mask)
    elif args.command == "export":
        export_checkpoint(args.base, args.delta, args.output)
    elif args.command == "shortlist":
        shortlist(args.grid, args.offline, args.output, args.top_k)
    elif args.command == "validation-scores":
        validation_scores(args.rollouts, args.output)
    elif args.command == "select":
        select(args.shortlist, args.rollouts, args.output)
    elif args.command == "evaluate":
        summarize(args.rollouts, args.output, args.baseline, args.best, args.seed)
    elif args.command == "adaptation-check":
        adaptation_check(args.rollouts, args.output, args.expert, args.baseline, args.seed)


if __name__ == "__main__":
    main()
