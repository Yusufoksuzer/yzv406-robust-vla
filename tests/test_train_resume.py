import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
    import peft
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch and peft are required")
class ResumeTest(unittest.TestCase):
    def run_training(self, output, fail_at=None):
        from robust_vla import train

        def load_policy(*_):
            torch.manual_seed(0)
            layer = torch.nn.Module()
            layer.proj = torch.nn.Linear(4, 4, bias=False)
            model = torch.nn.Module()
            model.language_model = torch.nn.Module()
            model.language_model.model = torch.nn.Module()
            model.language_model.model.layers = torch.nn.ModuleList([layer])
            model.requires_grad_(False)
            return SimpleNamespace(model=model, base_id="base")

        calls = {"n": 0}

        def action_loss(_, policy, batch):
            calls["n"] += 1
            if fail_at and calls["n"] > fail_at:
                raise KeyboardInterrupt
            layer = policy.model.base_model.model.language_model.model.layers[0]
            return (layer.proj(batch) - 1).abs().mean()

        def batches(*_):
            while True:
                yield torch.ones(1, 4)

        argv = ["train", "--upstream", "u", "--base", "b", "--data-root", "d",
                "--dataset-manifest", "m", "--output", str(output), "--role", "cam",
                "--expert-steps", "10", "--rank", "2", "--lora-alpha", "4", "--lr", "0.01",
                "--grad-accum", "1", "--resume", "--resume-every", "4"]
        upstream = SimpleNamespace(torch=torch, get_peft_model=peft.get_peft_model,
                                   LoraConfig=peft.LoraConfig)
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.multiple(train, load_upstream=lambda _: upstream, load_policy=load_policy,
                                    action_loss=action_loss, batches=batches, seed_all=lambda _: None,
                                    read_json=lambda _: {}, base_identity=lambda _: "base"):
            train.main()

    def test_interrupted_run_matches_uninterrupted_run(self):
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as tmp:
            full, cut = Path(tmp) / "full", Path(tmp) / "cut"
            self.run_training(full)
            with self.assertRaises(KeyboardInterrupt):
                self.run_training(cut, fail_at=6)
            self.run_training(cut)
            a, b = (load_file(d / "lora_adapter/adapter_model.safetensors") for d in (full, cut))
            self.assertEqual(set(a), set(b))
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            steps = [int(r["optimizer_step"]) for r in csv.DictReader((cut / "training.csv").open())]
            self.assertEqual(steps, list(range(1, 11)))


if __name__ == "__main__":
    unittest.main()
