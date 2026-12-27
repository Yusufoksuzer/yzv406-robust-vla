# Kullanım: CAM.npz BLUR.npz GRID.json ID OUT.npz [RANDOM_SEED]
import sys
import numpy as np
from robust_vla.checkpoints import read_json, save_vector
from lowmem_merge import merge

cam, blur, grid, cid, out, *seed = sys.argv[1:]
seed = int(seed[0]) if seed else None
cfg = next(c for c in read_json(grid) if c["id"] == cid)
metas = [read_json(p[:-4] + ".json") for p in (cam, blur)]
assert metas[0]["base_id"] == metas[1]["base_id"] and [m["role"] for m in metas] == ["cam", "blur"]
with np.load(cam) as a, np.load(blur) as b:
    delta, _, info = merge([a, b], cfg["method"], cfg["alpha"], cfg["density"], cfg["threshold"], seed)
print(cid, seed, info)
save_vector(out, delta, {"base_id": metas[0]["base_id"], "config": cfg, "random_seed": seed, "expert_sources": metas})
