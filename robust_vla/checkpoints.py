import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .core import lora_delta, validate_vectors

BASE_KEY = "libero_spatial_no_noops"
PREFIX = "base_model.model."
A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def component(base, name):
    paths = sorted(Path(base).glob(f"{name}--*checkpoint.pt"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {name} checkpoint in {base}, found {len(paths)}")
    return paths[0]


def base_identity(base):
    base = Path(base)
    critical = [base / "model.safetensors", base / "config.json",
                base / "dataset_statistics.json", component(base, "action_head"),
                component(base, "proprio_projector")]
    preprocessing = [p for p in base.iterdir() if p.is_file() and (p.name.endswith((".json", ".py", ".txt", ".model")) and not ".back." in p.name)]
    critical = sorted(set(critical + preprocessing))
    files = {p.name: sha256(p) for p in critical}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def save_vector(path, vector, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".npz":
        raise ValueError("Task vectors use .npz")
    validate_vectors([vector])
    np.savez(path, **vector)
    write_json(path.with_suffix(".json"), metadata)


def load_vector(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as file:
        vector = {k: file[k].astype(np.float32, copy=False) for k in file.files}
    validate_vectors([vector])
    return vector, read_json(path.with_suffix(".json"))


def paired_vectors(paths):
    loaded = [load_vector(p) for p in paths]
    vectors, metadata = zip(*loaded)
    validate_vectors(vectors)
    ids = {m.get("base_id") for m in metadata}
    if len(ids) != 1 or None in ids:
        raise ValueError("Expert vectors must have an identical verified base_id")
    if [m.get("role") for m in metadata] != ["cam", "blur"]:
        raise ValueError("Expected camera vector followed by blur vector")
    manifests = [m.get("training_manifest") for m in metadata]
    if any(m is not None for m in manifests):
        if any(m is None for m in manifests):
            raise ValueError("Both experts need training manifests")
        shared = ("expert_steps", "completed_steps", "rank", "lora_alpha", "lr", "batch_size", "grad_accum", "pro", "normalization", "dataset_manifest", "phase")
        if any(manifests[0].get(k) != manifests[1].get(k) for k in shared):
            raise ValueError("Expert training configurations differ")
    return list(vectors), list(metadata)


def parse_adapter_arrays(arrays, config, base_shapes):
    if config.get("peft_type", "LORA") != "LORA":
        raise ValueError("Only standard LoRA is supported")
    unsupported = ("use_dora", "use_rslora", "fan_in_fan_out", "rank_pattern", "alpha_pattern", "modules_to_save", "loftq_config")
    if any(config.get(k) for k in unsupported) or config.get("bias", "none") != "none":
        raise ValueError("Unsupported LoRA configuration: use ordinary linear LoRA with bias=none")
    r, alpha = int(config["r"]), float(config["lora_alpha"])
    factors = {}
    for key, value in arrays.items():
        if not key.startswith(PREFIX) or not key.endswith((A_SUFFIX, B_SUFFIX)):
            raise ValueError(f"Unexpected adapter parameter: {key}")
        suffix = A_SUFFIX if key.endswith(A_SUFFIX) else B_SUFFIX
        name = key[len(PREFIX):-len(suffix)] + ".weight"
        if not name.startswith("language_model.") or name not in base_shapes:
            raise ValueError(f"Parameter is not an approved Qwen base weight: {name}")
        factors.setdefault(name, {})[suffix] = value
    result = {}
    for name, f in factors.items():
        if set(f) != {A_SUFFIX, B_SUFFIX}:
            raise ValueError(f"Unpaired LoRA factors: {name}")
        result[name] = lora_delta(f[A_SUFFIX], f[B_SUFFIX], alpha, r)
        if result[name].shape != tuple(base_shapes[name]):
            raise ValueError(f"Base/adapter shape mismatch: {name}")
    validate_vectors([result])
    return result


def extract_adapter(base, adapter, output):
    from safetensors import safe_open
    base, adapter = Path(base), Path(adapter)
    if (adapter / "lora_adapter").is_dir():
        adapter = adapter / "lora_adapter"
    manifest_path = adapter / "training_manifest.json"
    manifest = read_json(manifest_path)
    if manifest["base_id"] != base_identity(base):
        raise ValueError("Adapter was not trained on the specified base checkpoint")
    if manifest.get("completed_steps") != manifest.get("optimizer_steps"):
        raise ValueError("Use the final expert adapter, not an intermediate checkpoint")
    if manifest.get("role") not in {"cam", "blur", "joint"}:
        raise ValueError("Missing expert role")
    with safe_open(str(base / "model.safetensors"), framework="pt", device="cpu") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        arrays = {k: f.get_tensor(k).float().numpy() for k in f.keys()}
    config = read_json(adapter / "adapter_config.json")
    vector = parse_adapter_arrays(arrays, config, shapes)
    save_vector(output, vector, {"base_id": manifest["base_id"], "role": manifest["role"],
                                "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
                                "training_manifest": manifest, "lora_config": config})
    return vector


def apply_delta_to_module(model, delta):
    import torch
    params = dict(model.named_parameters())
    with torch.no_grad():
        for key, value in delta.items():
            if key not in params or tuple(params[key].shape) != value.shape:
                raise ValueError(f"Model parameter mismatch: {key}")
            param = params[key]
            param.copy_((param.float() + torch.from_numpy(value).to(param.device)).to(param.dtype))


def export_checkpoint(base, delta_path, output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    base, output = Path(base).resolve(), Path(output).resolve()
    if output.exists() or output == base or base in output.parents:
        raise ValueError("Output must be a new directory outside the immutable base checkpoint")
    delta, meta = load_vector(delta_path)
    if meta["base_id"] != base_identity(base):
        raise ValueError("Delta/base checkpoint mismatch")
    state = {}
    with safe_open(str(base / "model.safetensors"), framework="pt", device="cpu") as f:
        if not set(delta) <= set(f.keys()):
            raise ValueError("Delta contains unknown base keys")
        for key in f.keys():
            tensor = f.get_tensor(key)
            if key in delta:
                if not key.startswith("language_model.") or tuple(tensor.shape) != delta[key].shape:
                    raise ValueError(f"Invalid delta key or shape: {key}")
                tensor = (tensor.float() + torch.from_numpy(delta[key])).to(tensor.dtype)
            state[key] = tensor.contiguous()
    output.mkdir(parents=True)
    try:
        for item in base.iterdir():
            if item.is_file() and item.name != "model.safetensors" and not item.name.startswith(".") and not item.name.endswith(".log"):
                shutil.copy2(item, output / item.name)
        save_file(state, str(output / "model.safetensors"), metadata={"format": "pt"})
        write_json(output / "merge_manifest.json", meta)
    except Exception:
        shutil.rmtree(output)
        raise
