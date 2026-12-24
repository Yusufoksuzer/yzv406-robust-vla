import argparse
import csv
import os
from pathlib import Path

from .checkpoints import read_json, write_json, base_identity
from .vla_runtime import action_loss, batches, load_policy, load_upstream, seed_all


def main():
    p = argparse.ArgumentParser()
    for x in ("upstream", "base", "data-root", "dataset-manifest", "output"):
        p.add_argument("--"+x, required=True)
    p.add_argument("--role", choices=("cam", "blur", "joint"), required=True)
    p.add_argument("--expert-steps", type=int, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--lora-alpha", type=float, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-buffer", type=int, default=1024)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--pro", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Continue from OUTPUT/resume.pt if it exists (same settings required)")
    p.add_argument("--resume-every", type=int, default=200)
    args = p.parse_args()
    if min(args.expert_steps, args.rank, args.batch_size, args.grad_accum, args.shuffle_buffer) <= 0 or args.lr <= 0 or args.lora_alpha <= 0:
        p.error("Training budgets and hyperparameters must be positive")
    if not args.lora_alpha.is_integer():
        p.error("PEFT 0.11.1 expects an integer LoRA alpha")
    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError(output)
    if (output / "lora_adapter" / "training_manifest.json").exists():
        print("Training already finished:", output / "lora_adapter")
        return
    upstream = load_upstream(args.upstream)
    torch = upstream.torch
    policy = load_policy(upstream, args.base, args.pro, args.seed)
    targets = [name for name, module in policy.model.named_modules()
               if name.startswith("language_model.model.layers.") and isinstance(module, torch.nn.Linear)]
    if not targets:
        raise RuntimeError("Could not locate the Qwen language-model linear layers")
    policy.model = upstream.get_peft_model(policy.model, upstream.LoraConfig(
        r=args.rank, lora_alpha=int(args.lora_alpha), lora_dropout=0.0,
        target_modules=targets, bias="none"))
    trainable = [(name, param) for name, param in policy.model.named_parameters() if param.requires_grad]
    if not trainable or any("language_model.model.layers." not in name or
                            (".lora_A." not in name and ".lora_B." not in name) for name, _ in trainable):
        raise RuntimeError("Unexpected trainable parameters")
    policy.model.eval()
    optimizer = torch.optim.AdamW([param for _, param in trainable], lr=args.lr)
    manifest = read_json(args.dataset_manifest)
    steps = args.expert_steps * (2 if args.role == "joint" else 1)
    output.mkdir(parents=True, exist_ok=True)
    meta = {"base_id": policy.base_id, "role": args.role, "expert_steps": args.expert_steps,
            "optimizer_steps": steps, "rank": args.rank, "lora_alpha": int(args.lora_alpha),
            "lr": args.lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "seed": args.seed, "pro": args.pro, "dataset_manifest": manifest,
            "trainable_parameters": sum(param.numel() for _, param in trainable),
            "trainable_names": [name for name, _ in trainable], "phase": "Inference",
            "normalization": "base LIBERO-Spatial statistics"}

    # Everything that must match for a resumed run to be the same experiment.
    identity = {k: v for k, v in meta.items() if k != "trainable_names"}
    state_path, start = output / "resume.pt", 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError(f"Settings differ from the saved run in {output}")
        with torch.no_grad():
            saved = state["weights"]
            if set(saved) != {name for name, _ in trainable}:
                raise ValueError("Saved LoRA weights do not match the model")
            for name, param in trainable:
                param.copy_(saved[name])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        print(f"Resuming after step {start}/{steps}", flush=True)
    meta["resumed_after_steps"] = (state["resumed_after_steps"] + [start]) if start else []
    # The data stream cannot be rewound; a resumed run continues with a new shuffle order.
    data_seed = args.seed + start
    seed_all(data_seed)
    stream = batches(policy, upstream, args.data_root, manifest, args.role, True,
                     args.batch_size, data_seed, args.shuffle_buffer)

    def save_state(step):
        tmp = output / "resume.pt.tmp"
        torch.save({"identity": identity, "step": step, "optimizer": optimizer.state_dict(),
                    "weights": {name: param.detach().cpu() for name, param in trainable},
                    "resumed_after_steps": meta["resumed_after_steps"]}, tmp)
        os.replace(tmp, state_path)

    def save(path, step):
        policy.model.save_pretrained(path, safe_serialization=True)
        write_json(path / "training_manifest.json", {**meta, "completed_steps": step})

    optimizer.zero_grad(set_to_none=True)
    log_path = output / "training.csv"
    kept = []
    if start:
        with log_path.open(newline="", encoding="utf-8") as fp:
            kept = [row for row in list(csv.reader(fp))[1:] if len(row) == 2 and int(row[0]) <= start]
    with log_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["optimizer_step", "l1"])
        writer.writerows(kept)
        for step in range(start + 1, steps + 1):
            losses = []
            for _ in range(args.grad_accum):
                loss = action_loss(upstream, policy, next(stream))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at optimizer step {step}")
                (loss / args.grad_accum).backward()
                losses.append(loss.detach().item())
            torch.nn.utils.clip_grad_norm_([param for _, param in trainable], max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            mean = sum(losses)/len(losses)
            writer.writerow([step, mean])
            fp.flush()
            print(f"{step}/{steps} l1={mean:.6f}", flush=True)
            if args.save_every and step % args.save_every == 0 and step != steps:
                save(output / f"step_{step}" / "lora_adapter", step)
            if args.resume and step % args.resume_every == 0 and step != steps:
                save_state(step)
    if base_identity(args.base) != policy.base_id:
        raise RuntimeError("Base checkpoint changed during training")
    save(output / "lora_adapter", steps)


if __name__ == "__main__":
    main()
