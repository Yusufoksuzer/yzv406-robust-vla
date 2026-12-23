import argparse


def main():
    p = argparse.ArgumentParser(description="LIBERO-Spatial dataset generation")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="Replay raw demonstrations into resumable per-episode files")
    g.add_argument("--raw-dir", required=True)
    g.add_argument("--staging", required=True)
    g.add_argument("--config", default="configs/perturbations.json")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--limit", type=int, help="Maximum demonstrations per task/split in pilot mode")
    g.add_argument("--task-ids", nargs="+", type=int)
    g.add_argument("--plan-only", action="store_true")
    e = sub.add_parser("export", help="Build TFDS RLDS datasets from successful replays")
    e.add_argument("--staging", required=True)
    e.add_argument("--output", required=True)
    v = sub.add_parser("validate", help="Check exported TFDS datasets and split integrity")
    v.add_argument("--output", required=True)
    v.add_argument("--quick", action="store_true", help="Read one trajectory per dataset/split")
    args = p.parse_args()
    if args.command == "generate":
        from .generate import generate
        generate(args.raw_dir, args.staging, args.config, args.pilot, args.limit,
                 args.task_ids, args.plan_only)
    elif args.command == "export":
        from .export_rlds import export
        export(args.staging, args.output)
    else:
        from .export_rlds import verify_export
        verify_export(args.output, full=not args.quick)


if __name__ == "__main__":
    main()
