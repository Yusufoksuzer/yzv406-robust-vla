# Rollout results (LIBERO-Spatial, simulator)

`validation/`: 10 tasks x 20 scenes per condition. `test/`: 10 tasks x 10 scenes per condition.
Blur is applied to the main camera only, except `base_clean_cam_blurBothCameras.csv`, where the
`blur` rows also blur the wrist camera (do not use those rows as the blur baseline; use `base_blur.csv`).

Training of the camera expert: rank 16, alpha 32, lr 2e-4, batch 1 x accumulation 4, seed 42
(`cam_expert_step10000.csv` is the final adapter). The hyperparameters were not tuned.

| Model (validation) | clean | camera |
|---|---|---|
| Base | 189/200 | 70/200 |
| Camera expert, 500-step pilot | 147/200 | 87/200 |
| Camera expert, step 2000 | 167/200 | 133/200 |
| Camera expert, step 10000 | 187/200 | 150/200 |

| Base (test) | clean | camera | blur | camera+blur |
|---|---|---|---|---|
| success / 100 | 93 | 38 | 18 | 8 |
