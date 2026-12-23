import argparse
import csv
from pathlib import Path

from .checkpoints import apply_delta_to_module, paired_vectors, read_json, sha256, write_json
from .core import merge
from .vla_runtime import action_loss, batches, load_policy, load_upstream, seed_all


def main():
    p = argparse.ArgumentParser()
    for name in ("upstream", "base", "data-root", "dataset-manifest", "cam", "blur", "grid", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--candidate-id")
    p.add_argument("--pro", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_batches < 0:
        p.error("Invalid batch limits")
    upstream = load_upstream(args.upstream)
    torch = upstream.torch
    policy = load_policy(upstream, args.base, args.pro, args.seed)
    vectors, meta = paired_vectors([args.cam, args.blur])
    if meta[0]["base_id"] != policy.base_id:
        raise ValueError("Base mismatch")
    for m in meta:
        if bool(m["training_manifest"]["pro"]) != args.pro:
            raise ValueError("Policy variant mismatch")
    candidates = read_json(args.grid)
    if args.candidate_id:
        candidates = [c for c in candidates if c["id"] == args.candidate_id]
    if not candidates:
        raise ValueError("No matching candidates")
    manifest = read_json(args.dataset_manifest)
    params = dict(policy.model.named_parameters())
    original = {k: params[k].detach().cpu().clone() for k in vectors[0]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = {"base_id": policy.base_id, "grid_hash": sha256(args.grid),
                "cam_hash": sha256(args.cam), "blur_hash": sha256(args.blur),
                "data_manifest_hash": sha256(args.dataset_manifest), "seed": args.seed,
                "batch_size": args.batch_size, "max_batches": args.max_batches, "pro": args.pro}
    sidecar = output.with_suffix(".json")
    existing = set()
    new_output = not output.exists()
    if not new_output:
        if read_json(sidecar) != settings:
            raise ValueError("Existing screening scores use different settings")
        with output.open(newline="") as fp:
            existing = {(r["candidate_id"], r["condition"]) for r in csv.DictReader(fp)}
    else:
        write_json(sidecar, settings)
    with output.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        if new_output:
            writer.writerow(["candidate_id", "split", "condition", "l1", "elements"])
        for cfg in candidates:
            if all((cfg["id"], name) in existing for name in ("cam", "blur")):
                continue
            with torch.no_grad():
                for k, value in original.items():
                    params[k].copy_(value)
            delta, _, _ = merge(vectors, cfg["method"], cfg["alpha"], cfg["density"], cfg["threshold"], collect_diagnostics=False)
            apply_delta_to_module(policy.model, delta)
            for name in ("cam", "blur"):
                if (cfg["id"], name) in existing:
                    continue
                seed_all(args.seed)
                stream = batches(policy, upstream, args.data_root, manifest, name, False,
                                 args.batch_size, args.seed)
                total, count = 0.0, 0
                with torch.inference_mode():
                    for i, batch in enumerate(stream):
                        if args.max_batches and i >= args.max_batches:
                            break
                        weight = batch["actions"].numel()
                        loss = action_loss(upstream, policy, batch).item()
                        total += loss * weight
                        count += weight
                if not count:
                    raise RuntimeError("Empty validation split")
                writer.writerow([cfg["id"], "validation", name, total/count, count])
                fp.flush()
                print(cfg["id"], name, total/count, flush=True)


if __name__ == "__main__":
    main()
