# Parametre teşhisleri: katman katman, az bellekle. Çıktı: results/analysis/diagnostics.json
# Kullanım (repo kökünden): python analysis/diagnostics.py <cam.npz ve blur.npz klasörü>
import json, re, sys
import numpy as np

cam, blur = (np.load(f"{sys.argv[1]}/{n}.npz") for n in ("cam", "blur"))
keys = sorted(cam.files)

def cuts(z, density=0.2):
    flat = np.concatenate([np.abs(z[k]).ravel() for k in keys]).astype(np.float32)
    n = int(flat.size * density); flat.partition(flat.size - n)
    return flat[flat.size - n]

tc, tb = cuts(cam), cuts(blur)
layers, total = {}, {}
for k in keys:
    a, b = cam[k].ravel().astype(np.float64), blur[k].ravel().astype(np.float64)
    m = re.search(r"layers\.(\d+)\.", k); layer = int(m.group(1)) if m else -1
    ka, kb = np.abs(a) > tc, np.abs(b) > tb
    v = dict(dot=a @ b, a2=a @ a, b2=b @ b, size=a.size,
             both=int(((a != 0) & (b != 0)).sum()), conflict=int(((a * b) < 0).sum()),
             top_c=int(ka.sum()), top_b=int(kb.sum()), top_i=int((ka & kb).sum()),
             top_conf=int((ka & kb & (a * b < 0)).sum()))
    for name, merged in (("ta", a + b),):
        for lam in (1.5, 3.0):
            sa = np.abs(a) > lam * np.abs(merged - a); sb = np.abs(b) > lam * np.abs(merged - b)
            v[f"own_c_{lam}"] = int(sa.sum()); v[f"own_b_{lam}"] = int(sb.sum())
            v[f"own_i_{lam}"] = int((sa & sb).sum()); v[f"own_u_{lam}"] = int((sa | sb).sum())
    for d in (layers.setdefault(layer, {}), total):
        for key, x in v.items():
            d[key] = d.get(key, 0) + x
json.dump({"tensors": len(keys), "global": total, "layers": layers},
          open("results/analysis/diagnostics.json", "w"), default=float)
g = total
print("tensors", len(keys), "params", g["size"], "cos", g["dot"] / (g["a2"] * g["b2"]) ** .5,
      "norm ratio", (g["a2"] / g["b2"]) ** .5, "conflict", g["conflict"] / g["both"],
      "top jaccard", g["top_i"] / (g["top_c"] + g["top_b"] - g["top_i"]), "top conf", g["top_conf"] / g["top_i"])
for lam in (1.5, 3.0):
    print(lam, "own cam", g[f"own_c_{lam}"] / g["size"], "blur", g[f"own_b_{lam}"] / g["size"],
          "inter", g[f"own_i_{lam}"], "union", g[f"own_u_{lam}"] / g["size"])
print(sorted(layers))
