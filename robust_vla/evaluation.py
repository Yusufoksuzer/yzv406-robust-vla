import csv
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, norm

from .checkpoints import write_json

CONDITIONS = ("clean", "cam", "blur", "cam+blur")


def wilson(successes, n, confidence=.95):
    if not n or not 0 <= successes <= n:
        raise ValueError("Invalid trial counts")
    z = norm.ppf((1 + confidence) / 2)
    p = successes / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    margin = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return {"sr": p, "successes": successes, "n": n, "ci": [max(0, center-margin), min(1, center+margin)]}


def gaps(rates):
    clean, cam, blur, both = (rates[k] for k in CONDITIONS)
    total = sum(rates.values())
    return {"G": both - cam*blur/clean if clean else None,
            "delta": (clean*both-cam*blur)/total**2 if total else None}


def paired_stats(candidate, baseline, trials=10000, seed=42, margin=.05):
    if set(candidate) != set(baseline) or not candidate:
        raise ValueError("Paired comparisons require exactly matched trial identifiers")
    keys = sorted(candidate)
    differences = np.array([candidate[k] - baseline[k] for k in keys], dtype=np.int8)
    gains, losses = int((differences == 1).sum()), int((differences == -1).sum())
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for key, value in zip(keys, differences):
        groups[key[0]].append(value)
    sampled_sums = np.zeros(trials)
    for values in groups.values():
        values = np.asarray(values)
        sampled_sums += values[rng.integers(0, len(values), (trials, len(values)))].sum(axis=1)
    lo, hi = map(float, np.quantile(sampled_sums / len(keys), [.025, .975]))
    ci_method = "task-stratified paired bootstrap"
    if lo == hi:
        from scipy.stats import beta
        def exact_interval(k):
            n = len(keys)
            return (float(beta.ppf(.0125, k, n-k+1)) if k else 0.0,
                    float(beta.ppf(.9875, k+1, n-k)) if k < n else 1.0)
        gl, gu = exact_interval(gains)
        ll, lu = exact_interval(losses)
        lo, hi = gl-lu, gu-ll
        ci_method = "conservative exact discordance bounds (degenerate bootstrap)"
    return {"difference": float(differences.mean()), "n": len(keys), "ci": [lo, hi], "ci_method": ci_method,
            "gains": gains, "losses": losses,
            "mcnemar_p": float(binomtest(gains, gains+losses, .5).pvalue) if gains+losses else 1.0,
            "equivalence_margin": margin, "comparable": lo >= -margin and hi <= margin}


def load_rollouts(path, split):
    data = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["split"] != split or row["condition"] not in CONDITIONS:
                raise ValueError("Unexpected split or condition")
            key = (row["task_id"], row["trial_id"], row["seed"], row["initial_state_id"])
            model_condition = row["model"], row["condition"]
            success = int(row["success"])
            if success not in (0, 1) or key in data[model_condition]:
                raise ValueError(f"Invalid or duplicate trial: {model_condition}, {key}")
            data[model_condition][key] = success
    return data


def summarize(path, output, baseline="B3", best=None, seed=42):
    data = load_rollouts(path, "test")
    if not data:
        raise ValueError("Empty rollout file")
    models = {}
    for model, condition in sorted(data):
        values = data[model, condition]
        models.setdefault(model, {})[condition] = wilson(sum(values.values()), len(values))
    if best is not None and ((best, "cam+blur") not in data or (baseline, "cam+blur") not in data):
        raise ValueError("Missing specified primary comparison")
    result = {"models": models, "gaps": {}, "paired_vs_b3": {}, "paired_vs_experts": {}, "retention": {}}
    for model, conditions in models.items():
        if set(conditions) == set(CONDITIONS):
            lengths = [set(data[model, cond]) for cond in CONDITIONS]
            common = set.intersection(*lengths)
            if not common:
                raise ValueError(f"No matched trials for compositional gaps: {model}")
            rates = {cond: sum(data[model, cond][k] for k in common)/len(common) for cond in CONDITIONS}
            result["gaps"][model] = {**gaps(rates), "matched_n_per_condition": len(common), "matched_sr": rates}
        if model == baseline or (best is not None and model != best):
            continue
        a, b = data.get((model, "cam+blur")), data.get((baseline, "cam+blur"))
        if a and b:
            common = set(a) & set(b)
            if common:
                result["paired_vs_b3"][model] = paired_stats({k:a[k] for k in common}, {k:b[k] for k in common}, seed=seed)
                result["paired_vs_b3"][model]["unmatched_candidate"] = len(a) - len(common)
                result["paired_vs_b3"][model]["unmatched_baseline"] = len(b) - len(common)
                if set(a) != set(b):
                    result["paired_vs_b3"][model]["comparable"] = False
                    if best == model:
                        raise ValueError("Primary comparison requires identical matched trials")
        comparisons = {}
        for ref in ("B2-Camera", "B2-Blur"):
            other = data.get((ref, "cam+blur"))
            if model != ref and a and other:
                common = set(a) & set(other)
                if common:
                    comparisons[ref] = paired_stats({k:a[k] for k in common}, {k:other[k] for k in common}, seed=seed)
                    comparisons[ref]["unmatched_candidate"] = len(a)-len(common)
                    comparisons[ref]["unmatched_expert"] = len(other)-len(common)
        if comparisons:
            result["paired_vs_experts"][model] = comparisons
    for model, conditions in models.items():
        retention = {}
        for cond, ref in (("cam", "B2-Camera"), ("blur", "B2-Blur"), ("clean", "B1")):
            a, b = data.get((model, cond)), data.get((ref, cond))
            if a and b:
                common = set(a) & set(b)
                denominator = sum(b[k] for k in common)
                retention[cond] = sum(a[k] for k in common) / denominator if denominator else None
        if retention:
            result["retention"][model] = retention
    write_json(output, result)
    return result


def adaptation_check(path, output, expert="B2-Camera", baseline="B1", seed=42):
    data = load_rollouts(path, "validation")
    a, b = data.get((expert, "cam")), data.get((baseline, "cam"))
    if a is None or b is None:
        raise ValueError("Missing base or camera-expert validation rollouts")
    stats = paired_stats(a, b, seed=seed)
    stats["passed"] = stats["difference"] >= 0.1 - 1e-12 and stats["mcnemar_p"] < 0.05
    write_json(output, stats)
    return stats



def validation_scores(path, output):
    data = load_rollouts(path, "validation")
    if not data or any(condition not in ("cam", "blur") for _, condition in data):
        raise ValueError("Validation selection requires only camera and blur trials")
    reference = {}
    rows = []
    for (model, condition), values in sorted(data.items()):
        if condition not in reference:
            reference[condition] = set(values)
        if reference[condition] != set(values):
            raise ValueError("Candidates must use matched validation trials")
        rows.append([model, "validation", condition, sum(values.values()) / len(values), len(values)])
    if any((model, condition) not in data for model, _ in data for condition in ("cam", "blur")):
        raise ValueError("Every candidate needs both single-condition scores")
    from pathlib import Path
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["candidate_id", "split", "condition", "sr", "n"])
        writer.writerows(rows)
