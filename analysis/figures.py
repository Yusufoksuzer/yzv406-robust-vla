# Rapordaki tüm grafik ve sayıları CSV'lerden üretir. Repo kökünden çalıştırın.
import csv, json, math, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, F = "results/analysis/", "analysis/figs/"
os.makedirs(F, exist_ok=True)
FINAL = "../merging_selection/final_test/"
C = ["clean", "cam", "blur", "cam+blur"]

def load(path, model=None):
    rows = [r for r in csv.DictReader(open(R + path)) if model is None or r["model"] == model]
    return {(r["condition"], int(r["task_id"]), int(r["trial_id"])): r for r in rows}

def ok(r): return int(r["success"] in ("1", "True"))

M = {  # ad: veri
    "Base": load("b1_test/rollouts.csv"),
    "Cam expert": load("b2cam_test/rollouts.csv"),
    "Blur expert": load("b2blur_test/rollouts.csv"),
    "Masked TA": load(FINAL + "masked_ta-015/test_rollouts.csv", "masked_ta-015"),
    "Average": load("b4average_test/rollouts.csv"),
    "TIES": load(FINAL + "ties-006/test_rollouts.csv", "ties-006"),
    "Joint": load("b3joint_test/rollouts.csv"),
}
COL = dict(zip(M, ["#9e9e9e", "#8ecae6", "#219ebc", "#ffb703", "#fb8500", "#d62828", "#2b2d42"]))

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "axes.titlesize": 8, "legend.frameon": False})

def vals(m, c, task=None):
    return [ok(r) for k, r in M[m].items() if k[0] == c and (task is None or k[1] == task)]

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

def paired(a, b, c):
    ks = [k for k in M[a] if k[0] == c and k in M[b]]
    d = [ok(M[a][k]) - ok(M[b][k]) for k in ks]
    n, mu = len(d), sum(d) / len(d)
    se = st.stdev(d) / math.sqrt(n)
    x, y = d.count(1), d.count(-1)
    p = min(1, 2 * sum(math.comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y)) if x + y else 1
    return dict(n=n, diff=100 * mu, lo=100 * (mu - 1.96 * se), hi=100 * (mu + 1.96 * se), p=p, win=x, loss=y)

out = {"main": {}, "paired": {}}
for m in M:
    row = {}
    for c in C:
        v = vals(m, c)
        row[c] = dict(sr=100 * np.mean(v), n=len(v), ci=wilson(sum(v), len(v)))
    s = {c: row[c]["sr"] for c in C}
    row["G"] = s["cam+blur"] - s["cam"] * s["blur"] / s["clean"]
    # LIBERO-Plus Delta: koşullar eşit ağırlıkta
    y = sum(s.values())
    row["Delta"] = s["cam+blur"] / y - ((s["cam"] + s["cam+blur"]) / y) * ((s["blur"] + s["cam+blur"]) / y)
    out["main"][m] = row

# 1) ana sonuç
fig, ax = plt.subplots(figsize=(7.1, 2.35))
w = 0.125
for i, m in enumerate(M):
    x = np.arange(4) + (i - 3) * w
    y = [out["main"][m][c]["sr"] for c in C]
    err = [[max(0, v - out["main"][m][c]["ci"][0]) for v, c in zip(y, C)],
           [max(0, out["main"][m][c]["ci"][1] - v) for v, c in zip(y, C)]]
    ax.bar(x, y, w, color=COL[m], label=m, yerr=err, error_kw=dict(lw=0.6, capsize=1.2))
ax.set_xticks(range(4), C); ax.set_ylabel("success rate (%)"); ax.set_ylim(0, 105)
ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=7, handlelength=1, columnspacing=0.9)
fig.savefig(F + "main.pdf"); plt.close(fig)

# 2) eşleştirilmiş farklar
pairs = [("TIES", "Cam expert"), ("TIES", "Blur expert"), ("TIES", "Average"), ("TIES", "Masked TA"), ("TIES", "Joint")]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.7), sharey=True)
for ax, c in zip(axes, ["cam", "blur", "cam+blur"]):
    ax.axvspan(-5, 5, color="#e8e8e8"); ax.axvline(0, color="k", lw=0.6)
    for i, (a, b) in enumerate(pairs):
        d = paired(a, b, c); out["paired"][f"{a}|{b}|{c}"] = d
        ax.errorbar(d["diff"], i, xerr=[[d["diff"] - d["lo"]], [d["hi"] - d["diff"]]], fmt="o", ms=3,
                    color=COL[b], capsize=2, lw=1)
    ax.set_title(c); ax.set_xlabel("TIES minus other (points)")
axes[0].set_yticks(range(len(pairs)), [f"vs {b}" for _, b in pairs]); axes[0].invert_yaxis()
fig.savefig(F + "forest.pdf"); plt.close(fig)
for a, b in [("Joint", "Average"), ("Joint", "Masked TA"), ("Average", "Masked TA")]:
    for c in C: out["paired"][f"{a}|{b}|{c}"] = paired(a, b, c)
for b in ["Joint", "Average", "Masked TA"]:
    out["paired"][f"TIES|{b}|clean"] = paired("TIES", b, "clean")

# 3) görev bazında
tasks = ["between plate & ramekin", "next to ramekin", "table center", "on cookie box", "in top drawer",
         "on ramekin", "next to cookie box", "on stove", "next to plate", "on wooden cabinet"]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
for ax, c in zip(axes, ["cam", "cam+blur"]):
    H = np.array([[100 * np.mean(vals(m, c, t)) for m in M] for t in range(10)])
    ax.imshow(H, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    for t in range(10):
        for i in range(len(M)):
            ax.text(i, t, f"{H[t, i]:.0f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(len(M)), list(M), rotation=40, ha="right"); ax.set_title(c)
    ax.set_yticks(range(10), tasks)
fig.savefig(F + "tasks.pdf"); plt.close(fig)

# 4) bozulma şiddeti
sel = ["Base", "Cam expert", "Blur expert", "Average", "TIES", "Joint"]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.0))
bins = [(1, 4), (4, 7), (7, 10.01)]
for m in sel:
    y = []
    for lo, hi in bins:
        v = [ok(r) for k, r in M[m].items() if k[0] == "blur" and lo <= float(r["blur_sigma"]) < hi]
        y.append(100 * np.mean(v))
    axes[0].plot(range(3), y, "o-", ms=3, lw=1, color=COL[m], label=m)
axes[0].set_xticks(range(3), [r"$\sigma\in[1,4)$", "[4,7)", "[7,10]"]); axes[0].set_ylabel("blur SR (%)")
kinds = ["distance", "orbit", "orientation"]
for i, m in enumerate(sel):
    y = [100 * np.mean([ok(r) for k, r in M[m].items() if k[0] == "cam" and json.loads(r["camera"])["kind"] == kind])
         for kind in kinds]
    axes[1].bar(np.arange(3) + (i - 2.5) * 0.14, y, 0.14, color=COL[m])
axes[1].set_xticks(range(3), kinds); axes[1].set_ylabel("camera SR (%)")
for a in axes: a.set_ylim(0, 105)
axes[0].legend(ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.32))
fig.tight_layout(h_pad=0.6); fig.savefig(F + "severity.pdf"); plt.close(fig)

# 5) parametre teşhisi
D = json.load(open("results/analysis/diagnostics.json"))
L = [D["layers"][str(i)] for i in range(24)]
fig, axes = plt.subplots(3, 1, figsize=(3.45, 3.0), sharex=True)
axes[0].bar(range(24), [d["dot"] / math.sqrt(d["a2"] * d["b2"]) for d in L], color="#219ebc")
axes[0].set_ylabel("cosine")
axes[1].bar(range(24), [100 * d["conflict"] / d["both"] for d in L], color="#fb8500")
axes[1].axhline(50, color="k", lw=0.6, ls=":"); axes[1].set_ylabel("sign confl. %"); axes[1].set_ylim(0, 60)
axes[2].plot(range(24), [math.sqrt(d["a2"]) for d in L], label=r"$\|\tau_{cam}\|$", color="#219ebc")
axes[2].plot(range(24), [math.sqrt(d["b2"]) for d in L], label=r"$\|\tau_{blur}\|$", color="#d62828", ls="--")
axes[2].set_ylabel("norm"); axes[2].legend(fontsize=6); axes[2].set_xlabel("Qwen2.5 decoder layer")
fig.savefig(F + "diag.pdf"); plt.close(fig)

# 6) eğitim eğrisi + adım sayısına göre validation
def curve(p):
    x = np.array([[float(r["optimizer_step"]), float(r["l1"])] for r in csv.DictReader(open(R + p))])
    k = 400
    y = np.convolve(x[:, 1], np.ones(k) / k, mode="valid")
    return x[k - 1:, 0], y
fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.9))
for n, p, col in [("cam", "training/cam.csv", "#219ebc"), ("blur", "training/blur.csv", "#d62828"),
                  ("joint", "training/joint.csv", "#2b2d42")]:
    axes[0].plot(*curve(p), label=n, color=col, lw=0.9)
axes[0].set_ylabel("train L1 (400-step mean)"); axes[0].set_xlabel("optimizer step"); axes[0].legend(fontsize=6)
def sr(path, c):
    v = [ok(r) for k, r in load(path).items() if k[0] == c]
    return 100 * np.mean(v)
prog = {"cam": [(0, sr("b1_validation/rollouts.csv", "cam")), (500, sr("b2cam_pilot500_validation/rollouts.csv", "cam")),
                (2000, sr("b2cam_step2000_validation/rollouts.csv", "cam")), (10000, sr("b2cam_step10000_validation/rollouts.csv", "cam"))],
        "blur": [(0, sr("b1_blur_main_validation/rollouts.csv", "blur")), (2000, sr("b2blur_step2000_validation/rollouts.csv", "blur")),
                 (10000, sr("b2blur_step10000_validation/rollouts.csv", "blur"))]}
for n, col in [("cam", "#219ebc"), ("blur", "#d62828")]:
    axes[1].plot(*zip(*prog[n]), "o-", ms=3, color=col, label=f"{n} expert")
axes[1].set_xscale("symlog", linthresh=500); axes[1].set_xticks([0, 500, 2000, 10000], ["0", "500", "2k", "10k"])
axes[1].set_ylim(0, 100); axes[1].set_ylabel("validation SR (%)"); axes[1].set_xlabel("training steps"); axes[1].legend(fontsize=6)
fig.tight_layout(h_pad=0.5); fig.savefig(F + "training.pdf"); plt.close(fig)
out["progress"] = prog

# 7) maske ablasyonu (yerel koşular)
def e3(name, split, c):
    v = [ok(r) for k, r in load(f"mask_ablation/{split}_{name}/rollouts.csv").items() if k[0] == c]
    return 100 * np.mean(v)
out["e3"] = {}
for n in ["ta-003", "masked_ta-014", "masked_ta-015", "random015-s0", "random015-s1", "random015-s2",
          "masked_ties-021", "random021-s0"]:
    e = {}
    for split, c in [("validation", "cam"), ("validation", "blur"), ("test", "cam+blur")]:
        try: e[c] = e3(n, split, c)
        except FileNotFoundError: pass
    out["e3"][n] = e
E = out["e3"]
rnd = {c: [E[f"random015-s{i}"][c] for i in range(3)] for c in ["cam", "blur", "cam+blur"]}
fig, ax = plt.subplots(figsize=(3.45, 1.9))
groups = ["cam", "blur", "cam+blur"]
for i, (n, lab, col) in enumerate([("ta-003", "no mask", "#9e9e9e"), ("masked_ta-015", r"ownership $\lambda$=3", "#ffb703"), (None, "random (3 seeds)", "#219ebc")]):
    y = [np.mean(rnd[c]) if n is None else E[n][c] for c in groups]
    ax.bar(np.arange(3) + (i - 1) * 0.27, y, 0.27, color=col, label=lab)
    if n is None:
        for j, c in enumerate(groups): ax.plot([j + 0.27] * 3, rnd[c], "k.", ms=3)
ax.set_xticks(range(3), ["val cam", "val blur", "test cam+blur"]); ax.set_ylabel("SR (%)"); ax.set_ylim(0, 100)
ax.legend(ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.17))
fig.savefig(F + "ablation.pdf"); plt.close(fig)

json.dump(out, open("results/analysis/numbers.json", "w"), indent=1, default=float)
for m, r in out["main"].items():
    print(f"{m:12s}", " ".join(f"{r[c]['sr']:.1f}({r[c]['n']})" for c in C), f"G={r['G']:.1f} D={r['Delta']:.3f}")
for k, d in out["paired"].items():
    if k.endswith("cam+blur") or k.endswith("clean"):
        print(k, f"n={d['n']} {d['diff']:.1f} [{d['lo']:.1f},{d['hi']:.1f}] p={d['p']:.2g}")
print(json.dumps(out["e3"]))
print(prog)
