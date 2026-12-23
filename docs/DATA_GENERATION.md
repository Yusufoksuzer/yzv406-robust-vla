# LIBERO-Spatial data generation

The scripts implement demonstration replay, independent camera/blur perturbations, resumable episode staging and TFDS/RLDS export. They do not train a model. The existing expert and joint training CLI consumes the generated manifest.

## Source and protocol

- Raw LIBERO-Spatial HDF5 demonstrations: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets (the original 10 task files under `libero_spatial`, not the already-filtered OpenVLA RLDS dataset).
- Simulator: https://github.com/Lifelong-Robot-Learning/LIBERO; use vanilla LIBERO, not the LIBERO-Plus fork. Pin the simulator revision and environment in the generation notebook.
- Replay and image conventions: VLA-Adapter, `experiments/robot/libero/regenerate_libero_dataset.py` and `libero_utils.py`, https://github.com/StarCycle/VLA-Adapter .
- Perturbation ranges: LIBERO-Plus, arXiv:2510.13626, Appendix A.4 and Table 5, https://arxiv.org/abs/2510.13626 ; official benchmark https://github.com/sylvestf/LIBERO-plus .

Every task must have 50 demos numbered 0–49. The split is formed before perturbations: 0–44 train, 45–49 validation. Successful episodes are retained independently. Each demo has one clean replay and two configurations per perturbation by default. Hence the planned counts before filtering are:

| Dataset | Train | Val |
|---|---:|---:|
| Clean | 450 | 50 |
| Camera | 900 | 100 |
| Blur | 900 | 100 |

These are planned attempts, not guaranteed successful counts. No camera+blur training examples are made. Joint training uses the camera and blur datasets with the existing `joint` role.

The camera implementation samples one of distance, spherical orbit, or local orientation per configuration; the ranges come from the paper (1.01–2x distance, 15–75 degrees orbit, 2–10 degrees orientation). It changes only the fixed `agentview` MuJoCo camera. The optical-axis reference distance (0.8 m) is a configurable approximation of the scene center. This is our own continuous sampling and camera implementation, not an exact replication of the official benchmark's discrete task variants. Inspect sample images and settle these choices in the pilot. Gaussian blur uses a standard deviation of 1–10 pixels, applied consistently across the sequence after rendering to both RGB views by default; the affected views are configurable. Blur derives from the corresponding successful clean replay, so the actions, proprioception, and success are unchanged.

Training, validation, pilot, and reserved test namespaces use different seeds. The plan checks that exact perturbation configurations are unique and excludes any configurations listed in `excluded_test_configs`. Coordinate test configuration generation with the evaluation owner before a definitive full run. If the test owner uses official LIBERO-Plus tasks, establish a matching representation or reserve distinct perturbation ranges/configurations with the team. Different RNG seed namespaces alone do not prove distributional separation. The initially empty exclusion list is not evidence of final test disjointness.

Replay follows VLA-Adapter's preprocessing: seed the environment, initialize from the recorded state, settle for ten dummy actions, remove no-op actions, and record the observation immediately before each retained action. The raw 7D gripper convention is preserved for VLA-Adapter's downstream transform, without normalizing labels. RGB images are rotated 180 degrees, stored at 256x256, and decoded/resized by the existing training pipeline. State comprises 3D end-effector position, 3D axis-angle orientation, and two gripper coordinates. Only successful episodes are exported. Frame-by-frame state rendering is not silently substituted if replay fails.

The final RLDS step follows the original demonstration convention: it contains the last recorded action and is marked terminal. No extra dummy action is inserted.

## Dependencies and commands

Use Python 3.10, pinned LIBERO/robosuite (robosuite 1.4.1) and a GPU-enabled offscreen renderer (EGL for Colab), plus `requirements-data.txt`. The generation notebook will establish the compatible simulator and TFDS environments. MuJoCo does the rendering; the CPU can perform Gaussian blur and serialization. A base VLA checkpoint is not required for generation. 

Example commands from the repository root (replace the paths with your local/Colab paths):

```bash
python -m robust_vla.data_generation generate --raw-dir data/raw/libero_spatial --staging outputs/data_pilot --pilot --task-ids 0 --limit 1
python -m robust_vla.data_generation export --staging outputs/data_pilot --output data/rlds_pilot
python -m robust_vla.data_generation validate --output data/rlds_pilot
```

The pilot is separate from the full dataset. For the full run, freeze the chosen configuration first:

```bash
python -m robust_vla.data_generation generate --raw-dir data/raw/libero_spatial --staging outputs/data_full --config configs/perturbations.json
python -m robust_vla.data_generation export --staging outputs/data_full --output data/rlds_full
python -m robust_vla.data_generation validate --output data/rlds_full
```

Re-running the same generate command resumes completed episode records, checking file hashes. Records are written atomically after successful data serialization. Unsuccessful replays are logged without data; exceptions stop the process rather than being mistaken for failed episodes. A plan records source file hashes, code, settings, tasks and dependency versions. Changing them requires a new staging directory. Do not run concurrent writers against the same staging directory. Use persistent storage for staging or copy/checkpoint it before the Colab runtime is released.

`--plan-only` creates the plan without replay. `--quick` on validation verifies one episode per split/dataset; run full validation before release. Full validation reads every exported step and checks counts and shape, finite actions/state, instructions, split isolation and episode flags. Export checks paired successful camera/clean replays for identical action labels and changed primary images, checks blur/clean labels and affected views, and records camera proprioception and wrist differences for pilot inspection. The report does not establish physical replay correctness or membership disjointness of an independently defined test benchmark.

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
