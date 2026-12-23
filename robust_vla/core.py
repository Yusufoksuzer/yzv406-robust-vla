from math import isfinite

import numpy as np


def validate_vectors(vectors):
    if not vectors or not vectors[0]:
        raise ValueError("Expected at least one nonempty task vector")
    keys = sorted(vectors[0])
    for vector in vectors:
        if set(vector) != set(keys):
            raise ValueError("Task vector keys do not match")
        for key in keys:
            arr = vector[key]
            if arr.shape != vectors[0][key].shape or not arr.size:
                raise ValueError(f"Invalid shape: {key}")
            if arr.dtype.kind != "f" or not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite or nonfloating tensor: {key}")
    return keys


def lora_delta(a, b, alpha, rank):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if rank <= 0 or a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
        raise ValueError("Invalid LoRA factor shapes or rank")
    if not isfinite(alpha):
        raise ValueError("Invalid LoRA alpha")
    delta = (b @ a) * np.float32(alpha / rank)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite LoRA update")
    return delta


def task_arithmetic(vectors):
    keys = validate_vectors(vectors)
    result = {}
    for key in keys:
        value = np.zeros(vectors[0][key].shape, dtype=np.float32)
        for vector in vectors:
            value += vector[key]
        result[key] = value
    return result


def uniform_average(vectors):
    return {k: v / np.float32(len(vectors)) for k, v in task_arithmetic(vectors).items()}


def trim(vector, density):
    if not 0 < density <= 1:
        raise ValueError("Density must be in (0, 1]")
    keys = sorted(vector)
    if density == 1:
        return {k: vector[k].astype(np.float32, copy=True) for k in keys}
    flat = np.concatenate([np.abs(vector[k].ravel()) for k in keys]).astype(np.float32, copy=False)
    count = max(1, int(flat.size * density))
    threshold = np.partition(flat, flat.size - count)[flat.size - count]
    strict_count = int(np.count_nonzero(flat > threshold))
    remaining = count - strict_count
    del flat
    result = {}
    for key in keys:
        raw = vector[key].ravel()
        keep = np.abs(raw) > threshold
        if remaining:
            equal = np.flatnonzero(np.abs(raw) == threshold)
            take = min(remaining, equal.size)
            keep[equal[:take]] = True
            remaining -= take
        result[key] = np.where(keep, raw, 0).astype(np.float32).reshape(vector[key].shape)
    return result


def ties_merge(vectors, density):
    keys = validate_vectors(vectors)
    trimmed = [trim(v, density) for v in vectors]
    signs = {k: np.sign(sum(v[k] for v in trimmed)) for k in keys}
    majority = np.sign(sum(np.count_nonzero(s > 0) - np.count_nonzero(s < 0) for s in signs.values()))
    result = {}
    for key in keys:
        sign = np.where(signs[key] == 0, majority, signs[key])
        total = np.zeros(sign.shape, dtype=np.float32)
        count = np.zeros(sign.shape, dtype=np.int32)
        for vector in trimmed:
            v = vector[key]
            keep = (sign != 0) & (np.sign(v) == sign)
            total += np.where(keep, v, 0)
            count += keep
        result[key] = total / np.maximum(count, 1).astype(np.float32)
    return result


def ownership_masks(vectors, merged, threshold):
    keys = validate_vectors([*vectors, merged])
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("Lambda must be finite and nonnegative")
    return [{k: np.abs(v[k]) > threshold * np.abs(merged[k] - v[k]) for k in keys} for v in vectors]


def union_mask(masks):
    if not masks:
        raise ValueError("No masks")
    result = {k: np.zeros_like(v, dtype=bool) for k, v in masks[0].items()}
    for mask in masks:
        if set(mask) != set(result):
            raise ValueError("Mask keys differ")
        for key in result:
            if mask[key].shape != result[key].shape or mask[key].dtype != bool:
                raise ValueError("Mask shape or dtype differs")
            result[key] |= mask[key]
    return result


def random_matched_mask(mask, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for key in sorted(mask):
        n = int(mask[key].sum())
        flat = np.zeros(mask[key].size, dtype=bool)
        if n:
            flat[rng.choice(flat.size, n, replace=False)] = True
        result[key] = flat.reshape(mask[key].shape)
    return result


def diagnostics(vectors, masks=None):
    keys = validate_vectors(vectors)
    if len(vectors) != 2:
        raise ValueError("Diagnostics expect camera and blur vectors")
    a, b = vectors
    per_tensor = {}
    sums = np.zeros(6, dtype=np.float64)
    for key in keys:
        x, y = a[key].ravel().astype(np.float64), b[key].ravel().astype(np.float64)
        joint = (x != 0) & (y != 0)
        conflict = joint & (np.sign(x) != np.sign(y))
        values = np.array([x @ y, x @ x, y @ y, joint.sum(), conflict.sum(), x.size])
        sums += values
        per_tensor[key] = summary(values)
    out = {"global": summary(sums), "per_tensor": per_tensor}
    if masks is not None:
        both = sum(int((masks[0][k] & masks[1][k]).sum()) for k in keys)
        either = sum(int((masks[0][k] | masks[1][k]).sum()) for k in keys)
        out["ownership"] = {"intersection": both, "union": either,
                            "jaccard": both / either if either else None}
    return out


def summary(values):
    dot, a2, b2, joint, conflict, size = values
    return {"cosine": float(dot / np.sqrt(a2 * b2)) if a2 and b2 else None,
            "joint_nonzero": int(joint), "sign_conflicts": int(conflict),
            "sign_conflict_rate": float(conflict / joint) if joint else None,
            "parameters": int(size)}


def merge(vectors, method, alpha=1.0, density=1.0, threshold=None, random_seed=None, collect_diagnostics=True):
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("Alpha must be finite and nonnegative")
    if method == "average":
        if alpha != 1 or threshold is not None or random_seed is not None:
            raise ValueError("Uniform averaging has no scaling or mask")
        return uniform_average(vectors), None, diagnostics(vectors) if collect_diagnostics else {}
    if method not in {"ta", "ties", "masked_ta", "masked_ties"}:
        raise ValueError(f"Unknown method: {method}")
    if method.endswith("ties"):
        merged = ties_merge(vectors, density)
    else:
        merged = task_arithmetic(vectors)
    masks = mask = None
    if method.startswith("masked_"):
        if threshold is None or threshold <= 1:
            raise ValueError("Proposal uses lambda > 1 for masked candidates")
        masks = ownership_masks(vectors, merged, threshold)
        mask = union_mask(masks)
        if random_seed is not None:
            mask = random_matched_mask(mask, random_seed)
    elif threshold is not None or random_seed is not None:
        raise ValueError("Mask parameters supplied to unmasked method")
    report = diagnostics(vectors, masks) if collect_diagnostics else {}
    if mask is not None and collect_diagnostics:
        report["mask_density"] = sum(int(v.sum()) for v in mask.values()) / sum(v.size for v in mask.values())
        report["per_tensor_density"] = {k: float(v.mean()) for k, v in mask.items()}
    result = {k: (v * alpha if mask is None else v * mask[k] * alpha).astype(np.float32) for k, v in merged.items()}
    return result, mask, report
