import csv
import itertools
from pathlib import Path

import numpy as np

from .checkpoints import read_json, write_json


def candidate_grid(config):
    result = []
    for name in ("average", "ta", "ties", "masked_ta", "masked_ties"):
        alphas = [1.0] if name == "average" else config["alpha"]
        densities = config["density"] if name.endswith("ties") else [1.0]
        thresholds = config["lambda"] if name.startswith("masked_") else [None]
        for a, d, t in itertools.product(alphas, densities, thresholds):
            result.append({"id": f"{name}-{len(result):03d}", "method": name,
                           "alpha": float(a), "density": float(d), "threshold": t})
    if len({c["id"] for c in result}) != len(result):
        raise ValueError("Duplicate candidate identifiers")
    return result


def read_candidates(path):
    candidates = read_json(path)
    if isinstance(candidates, dict):
        candidates = list(candidates.values())
    by_id = {c["id"]: c for c in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("Duplicate candidate IDs")
    return by_id


def read_scores(path, field):
    with open(path, newline="", encoding="utf-8") as fp:
        records = list(csv.DictReader(fp))
    scores = {}
    for record in records:
        if record["split"] != "validation":
            raise ValueError("Selection accepts validation data only")
        condition = record["condition"]
        if condition not in ("cam", "blur"):
            raise ValueError("Selection accepts only single perturbations")
        key = (record["candidate_id"], condition)
        value = float(record[field])
        if key in scores or not np.isfinite(value) or value < 0 or (field == "sr" and value > 1):
            raise ValueError(f"Invalid or duplicate score: {key}")
        scores[key] = value
    return scores


def rank_candidates(candidates, scores, *, descending, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    ranked = {}
    for cid, config in candidates.items():
        keys = [(cid, condition) for condition in ("cam", "blur")]
        if not all(k in scores for k in keys):
            raise ValueError(f"Missing single-condition scores for {cid}")
        mean = sum(scores[k] for k in keys) / 2
        ranked.setdefault(config["method"], []).append({**config, "mean": mean})
    return {method: sorted(values, key=lambda c: ((-1 if descending else 1) * c["mean"], c["id"]))[:top_k]
            for method, values in ranked.items()}


def shortlist(grid, offline, output, top_k):
    candidates = read_candidates(grid)
    scores = read_scores(offline, "l1")
    if set(scores) != {(c, cond) for c in candidates for cond in ("cam", "blur")}:
        raise ValueError("Offline scores must cover the complete candidate grid")
    chosen = rank_candidates(candidates, scores, descending=False, top_k=top_k)
    write_json(output, [c for group in chosen.values() for c in group])


def select(shortlist_path, rollout_scores, output):
    candidates = read_candidates(shortlist_path)
    scores = read_scores(rollout_scores, "sr")
    if set(scores) != {(c, cond) for c in candidates for cond in ("cam", "blur")}:
        raise ValueError("Rollout scores must cover the complete shortlist")
    chosen = rank_candidates(candidates, scores, descending=True, top_k=1)
    write_json(output, {method: values[0] for method, values in chosen.items()})
