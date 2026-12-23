import argparse
import csv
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
    args = p.parse_args()
    if min(args.expert_steps, args.rank, args.batch_size, args.grad_accum, args.shuffle_buffer) <= 0 or args.lr <= 0 or args.lora_alpha <= 0:
        p.error("Training budgets and hyperparameters must be positive")
    if not args.lora_alpha.is_integer():
        p.error("PEFT 0.11.1 expects an integer LoRA alpha")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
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
    seed_all(args.seed)
    stream = batches(policy, upstream, args.data_root, manifest, args.role, True,
                     args.batch_size, args.seed, args.shuffle_buffer)
    steps = args.expert_steps * (2 if args.role == "joint" else 1)
    output.mkdir(parents=True)
    meta = {"base_id": policy.base_id, "role": args.role, "expert_steps": args.expert_steps,
            "optimizer_steps": steps, "rank": args.rank, "lora_alpha": int(args.lora_alpha),
            "lr": args.lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "seed": args.seed, "pro": args.pro, "dataset_manifest": manifest,
            "trainable_parameters": sum(param.numel() for _, param in trainable),
            "trainable_names": [name for name, _ in trainable], "phase": "Inference",
            "normalization": "base LIBERO-Spatial statistics"}

    def save(path, step):
        policy.model.save_pretrained(path, safe_serialization=True)
        write_json(path / "training_manifest.json", {**meta, "completed_steps": step})

    optimizer.zero_grad(set_to_none=True)
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["optimizer_step", "l1"])
        for step in range(1, steps + 1):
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
    if base_identity(args.base) != policy.base_id:
        raise RuntimeError("Base checkpoint changed during training")
    save(output / "lora_adapter", steps)


if __name__ == "__main__":
    main()
