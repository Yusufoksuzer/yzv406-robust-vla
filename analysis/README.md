# Analysis code

Run from the repository root.

| File | What it does |
|---|---|
| `figures.py` | Regenerates the report figures and numbers from the CSVs in `results/` (needs `numpy`, `matplotlib`). |
| `diagnostics.py <vector dir>` | Per-layer cosine, sign conflicts and mask overlap of the camera and blur task vectors. |
| `lowmem_merge.py`, `lowmem_merge_cli.py` | Layer-by-layer version of `robust_vla.core.merge` for low-memory machines, with the random-mask control. |
| `mask_ablation/*.sh` | Mask ablation: no mask, ownership mask, random mask. Needs `EVAL_ENV` and `VECTORS`. |
| `video/` | Side-by-side rollout video with the blurred policy input and the unblurred frames. |

Task vectors, checkpoints and videos are not stored in the repository.

Results used by these scripts are in `results/analysis/` and `results/merging_selection/final_test/`.
The mask ablation was run on a local GPU, separately from the cloud test runs.
