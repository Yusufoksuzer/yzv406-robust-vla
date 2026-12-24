# LIBERO-Spatial data generation

The scripts implement demonstration replay, independent camera/blur perturbations, resumable episode staging and TFDS/RLDS export. They do not train a model. The existing expert and joint training CLI consumes the generated manifest.

## Source and protocol

- Raw LIBERO-Spatial HDF5 demonstrations: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets (the original 10 task files under `libero_spatial`, not the already-filtered OpenVLA RLDS dataset).
- Simulator: https://github.com/Lifelong-Robot-Learning/LIBERO; use vanilla LIBERO, not the LIBERO-Plus fork. Pin the simulator revision and environment in the generation notebook.
- Replay and image conventions: VLA-Adapter, `experiments/robot/libero/regenerate_libero_dataset.py` and `libero_utils.py`, https://github.com/StarCycle/VLA-Adapter .
- Perturbation ranges: LIBERO-Plus, arXiv:2510.13626, Appendix A.4 and Table 5, https://arxiv.org/abs/2510.13626 ; official benchmark https://github.com/sylvestf/LIBERO-plus .

Every task must have 50 demos numbered 0–49. The split is formed before perturbations: 0–44 train, 45–49 validation. Each demo has one physical replay and two configurations per perturbation by default. A failed replay rejects the clean episode and all its camera/blur variants together. Hence the planned counts before filtering are:

| Dataset | Train | Val |
|---|---:|---:|
| Clean | 450 | 50 |
| Camera | 900 | 100 |
| Blur | 900 | 100 |

These are planned attempts, not guaranteed successful counts. No camera+blur training examples are made. Joint training uses the camera and blur datasets with the existing `joint` role.

The camera implementation samples distance, spherical orbit, or local orientation. Distance (1.01–2x) and azimuth magnitude (15–75 degrees) retain the original candidate ranges. The orbit pivot is the intersection of the baseline optical axis with a detected horizontal tabletop geom, not a fixed arbitrary distance. Pose planning rejects final elevations outside 20–75 degrees, clearance less than 0.05 m, and elevation orbits crossing the overhead point. Elevation samples are drawn from the 15–75 degree magnitude range conditional on those constraints; both signs are proposed, so the feasible signed interval need not be symmetric. Orientation uses per-axis magnitude ranges: yaw/pitch 2–5 degrees, roll 2–10 degrees. The 0.8 m reference distance is retained only for legacy calibration comparisons. Task geometry and realized poses are recorded. Projected tabletop coverage is logged for inspection, not used as an absolute acceptance filter: the original view may cover less than half the geometric grid, and coverage is not an occlusion or task-object visibility measure. These are training/validation sampling decisions based on calibration, not changes to the official test benchmark.

The fixed world-body third-person camera alone is changed. At every retained observation, each camera variant is rendered by temporarily overriding only agentview's derived world-space camera position and rotation (cam_xpos/cam_xmat); the original values are restored before the next action. No model camera parameters are mutated and no forward calculation is performed during rendering. This avoids refreshing other derived kinematics between the observation and the camera variants. The all-task preflight compares repeated wrist rendering and separately logs the effect of an isolated forward calculation after its render checks. The baseline direct-render image convention is checked against the observation, the wrist view is checked during the first retained frame, and physics state and wrist pose must remain exactly unchanged by every variant render. Actions, proprioception and wrist RGB are shared from the clean replay, not reconstructed separately. Gaussian blur uses standard deviation 1–10 pixels, consistently across each episode, affecting both RGB views by default. It derives from a successful clean replay. On resume, if a clean or camera record is missing within a source group, all records for that group are invalidated and all variants are regenerated together. If only a blur record is missing, the blur is derived from the saved clean episode. Repeated RGB render checks allow at most one intensity level of difference and at most eight changed pixels per frame; saved paired camera/clean wrist RGB, actions and proprioception must still match exactly.

Training, validation, pilot, and reserved test namespaces use different seeds. The plan checks that exact perturbation configurations are unique and excludes any configurations listed in `excluded_test_configs`. Coordinate test configuration generation with the evaluation owner before a definitive full run. If the test owner uses official LIBERO-Plus tasks, establish a matching representation or reserve distinct perturbation ranges/configurations with the team. Different RNG seed namespaces alone do not prove distributional separation. The initially empty exclusion list is not evidence of final test disjointness.

Replay follows VLA-Adapter's preprocessing: seed the environment, initialize from the recorded state, settle for ten dummy actions, remove no-op actions, and record the observation immediately before each retained action. The raw 7D gripper convention is preserved for VLA-Adapter's downstream transform, without normalizing labels. RGB images are rotated 180 degrees, stored at 256x256, and decoded/resized by the existing training pipeline. State comprises 3D end-effector position, 3D axis-angle orientation, and two gripper coordinates. Only successful episodes are exported. Frame-by-frame state rendering is not silently substituted if replay fails.

The final RLDS step follows the original demonstration convention: it contains the last recorded action and is marked terminal. No extra dummy action is inserted.

## Dependencies and commands

Use Python 3.10, pinned LIBERO/robosuite (robosuite 1.4.1) and an offscreen renderer (EGL for Colab), plus `requirements-data.txt`. The generation notebook will establish the compatible simulator and TFDS environments. MuJoCo does the rendering. Verify the actual GL renderer, since EGL can fall back to Mesa llvmpipe even on a GPU runtime. The CPU performs Gaussian blur and serialization. The final full-generation notebook requires a verified NVIDIA T4 EGL backend and a completed GPU pilot; it restores the frozen source and rejects incompatible provenance. A base VLA checkpoint is not required for generation.

Before starting the pilot, run the geometry preflight across all ten tasks. It checks actual rendered images, camera restoration, and 64 sampled poses per task; contact sheets can be assembled from the saved views. It uses reset states, not evaluation rollouts.

Example commands from the repository root (replace the paths with your local/Colab paths):

```bash
python -m robust_vla.data_generation.camera_preflight --config configs/perturbations.json --output outputs/camera_preflight
python -m robust_vla.data_generation generate --raw-dir data/raw/libero_spatial --staging outputs/data_pilot --pilot --task-ids 0 --limit 1
python -m robust_vla.data_generation export --staging outputs/data_pilot --output data/rlds_pilot
python -m robust_vla.data_generation validate --output data/rlds_pilot
```

The pilot is separate from the full dataset. The validated Colab entry point is [notebooks/dataset_generation_full.ipynb](../notebooks/dataset_generation_full.ipynb). It requires the existing published GPU pilot, uses persistent Drive staging, and defaults to provisional generation pending the official LIBERO-Plus test-configuration audit. Review the notebook prerequisites before running. The CLI below is an alternative when the environment and protocol are already set up; freeze the chosen configuration first:

```bash
python -m robust_vla.data_generation generate --raw-dir data/raw/libero_spatial --staging outputs/data_full --config configs/perturbations.json
python -m robust_vla.data_generation export --staging outputs/data_full --output data/rlds_full
python -m robust_vla.data_generation validate --output data/rlds_full
```

Re-running the same generate command resumes completed episode records, checking file hashes. Records are written atomically after successful data serialization. Unsuccessful replays are logged without data; exceptions stop the process rather than being mistaken for failed episodes. A schema-v2 plan records source file hashes, code, settings, task geometry and dependency versions. Old v1 staging directories are not compatible. Changing them requires a new staging directory. Do not run concurrent writers against the same staging directory. Use persistent storage for staging or copy/checkpoint it before the Colab runtime is released.

`--plan-only` creates the plan without replay. `--quick` on validation verifies one episode per split/dataset; run full validation before release. Full validation reads every exported step and checks counts and shape, finite actions/state, instructions, split isolation and episode flags. Export requires matching success status, identical action labels, proprioception and camera wrist images, changed primary images, and consistent blur/clean labels and selected views. Nonzero camera state or wrist differences fail export. The report does not establish physical replay correctness or membership disjointness of an independently defined test benchmark.

## Output and sharing

```
data/rlds_full/
  libero_spatial_clean/1.0.0/
  libero_spatial_cam/1.0.0/
  libero_spatial_blur/1.0.0/
  generation_manifest.json
  generation_plan.json
  export_plan.json
  replay_records.json
  paired_replay_diagnostics.json
  data_validation_report.json
```

Use this directory as `--data-root` and `generation_manifest.json` as `--dataset-manifest` in the existing train/screen commands. Counts are measured from retained episodes and not guessed. The original base normalization statistics are used by the existing training scripts.

Upload the three versioned TFDS folders and the metadata files to Drive, keeping their directory names. Publish links and the generation notebook in Git, not the HDF5, staged NPZ files, raw images, or TFRecords. Staging can temporarily require substantial disk in addition to raw and exported data. The pilot should measure storage, replay time, and success rates before launching the full run.

CPU checks: `python -m unittest discover -s tests -v`. These do not replace a real LIBERO replay, RLDS roundtrip and training-loader smoke test on Colab.

## LIBERO-Plus protocol (`configs/perturbations.libero_plus.json`)

An alternative to the default config above that follows the official benchmark code (sylvestf/LIBERO-plus, commit 4976dc30) instead of the Appendix ranges:

- Camera: the official math (pivot (0,0,0.8), no physical-bounds rejection) and the four LIBERO-Spatial camera groups, weighted by their task counts: azimuth (1-75 degrees), azimuth with +15 degrees elevation, distance (1.15-2.0x), and joint yaw/pitch (2-10 degrees each). There is no roll.
- Blur: third-person view only, sigma 1-10, numerically equal to the official `skimage` Gaussian.
- Values are drawn continuously from those ranges with the train/val/pilot seeds, so training data does not copy the official integer test configurations.

Data and validation results from the two configs must be kept in separate directories.
