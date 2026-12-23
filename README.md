# Robust VLA — merging experiments

Implementation for the revised YZV406 project, primarily E2 (combined perturbations), with shared training and merging utilities for E1/E3.

## Requirements and project layout

The original MergeVLA repository is a methodological reference. This package does not import it. GPU scripts use the supplied VLA-Adapter repository and its original dependencies. Set up the pinned revision of that repository on a Linux CUDA machine (Colab A100/L4 is an option), using the GPU environment instructions below. Use the official dense LIBERO-Spatial VLA-Adapter checkpoint, not an unfine-tuned Qwen checkpoint, and keep it immutable.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m robust_vla --help
```

CPU merging and statistics depend on NumPy and SciPy. Real checkpoint I/O additionally requires compatible PyTorch and safetensors; training and offline screening also require the VLA-Adapter environment. The package is invoked from its root. Do not extract it over the upstream repositories.

Suggested separate directories:

```text
project/
  VLA-Adapter-main/
  MergeVLA-main/
  yzv406_robust_vla/
  checkpoints/base/
  data/
  runs/
```

The base directory must contain a single dense model.safetensors, config.json, processor/tokenizer files, dataset_statistics.json, one action_head--*checkpoint.pt, and one proprio_projector--*checkpoint.pt. Copy the complete checkpoint snapshot, including its original metadata. The scripts expect the original (non-Pro) small VLA-Adapter policy unless --pro is explicitly passed to both training and screening. Confirm the actual checkpoint variant before training. Record the source revision with the group; the scripts hash the actual local checkpoint files.

## Reproducible checkpoint and environment

The validated base is the original non-Pro [VLA-Adapter/LIBERO-Spatial](https://huggingface.co/VLA-Adapter/LIBERO-Spatial/tree/a04fd50220eb09385b0a3bee3cc21d450fdb572c) at revision `a04fd50220eb09385b0a3bee3cc21d450fdb572c`. The exact upstream VLA-Adapter source revision is `23fa0c9c159e2aa04341cdd3e924f44061311060`. The complete file hashes, expected base identity, normalization key and target count are recorded in [configs/base_checkpoint.json](configs/base_checkpoint.json). All group members must use the same snapshot and shared training settings.

### Colab validation

1. Upload [artifacts/YZV406_Robust_VLA_Starter.zip](artifacts/YZV406_Robust_VLA_Starter.zip) directly to the root of Google Drive (MyDrive). This is the exact starter archive used by the already completed validation run, with the same Python source as this repository's initial version.
2. Open [notebooks/checkpoint_validation.ipynb](notebooks/checkpoint_validation.ipynb) in Colab, select an L4 or A100 runtime and run all cells.
3. The notebook mounts Drive, caches the official checkpoint, runs CPU tests and optionally creates a separate Python 3.10 GPU environment for the full-model smoke check. CPU or T4 runtimes skip the BF16 GPU phase.
4. The completed run with outputs is preserved unchanged in [notebooks/checkpoint_validation_executed.ipynb](notebooks/checkpoint_validation_executed.ipynb); the matching report is [results/validation_report.json](results/validation_report.json).

The archived ZIP is a frozen validation input, not the source of truth for future code changes. If the Python source changes, create an updated starter archive before rerunning the notebook against the new code. Do not mistake the historical report for validation of subsequent changes. Model snapshots, datasets, trained adapters and environments are kept outside Git.

### GPU environment for training or screening (Linux)

Use Python 3.10 in an isolated environment. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
git clone https://github.com/OpenHelix-Team/VLA-Adapter.git ../VLA-Adapter-main
git -C ../VLA-Adapter-main checkout 23fa0c9c159e2aa04341cdd3e924f44061311060
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0
python -m pip install -c constraints-gpu.txt -e ../VLA-Adapter-main -r requirements.txt tensorflow-metadata==1.17.3 protobuf==4.25.9 safetensors==0.8.0 setuptools==80.10.2 packaging ninja
python -c "import tensorflow as tf; import tensorflow_datasets as tfds; import tensorflow_metadata; import google.protobuf; import dlimp; import wandb; import torch; print(tf.__version__, tfds.__version__, google.protobuf.__version__, torch.__version__)"
python -m unittest discover -s tests -v
```

The GPU constraints file captures the main dependency versions observed in the successful Colab run. It is a compatibility constraint set, not a full transitive lockfile. The Colab notebook is the tested installation route; the shell instructions mirror its configuration but have not been separately executed. Use identical initialization/normalization for the experts and joint model.

The checkpoint can be taken from `MyDrive/YZV406_Robust_VLA/checkpoints/LIBERO-Spatial-a04fd50` after validation, or downloaded using the pinned revision:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('VLA-Adapter/LIBERO-Spatial', revision='a04fd50220eb09385b0a3bee3cc21d450fdb572c', local_dir='../checkpoints/base', allow_patterns=['*.json','*.py','*.pt','*.safetensors','*.txt','*.model','README.md'])"
python -c "from robust_vla.checkpoints import base_identity; import json; expected=json.load(open('configs/base_checkpoint.json'))['base_id']; actual=base_identity('../checkpoints/base'); print(actual); assert actual==expected, 'Base mismatch'"
```

## Dataset generation

The [dataset generation documentation](docs/DATA_GENERATION.md) describes the calibrated camera and Gaussian blur replay pipeline, original-demo split, RLDS export and resume behavior. Use [the full-generation Colab notebook](notebooks/dataset_generation_full.ipynb) with a verified NVIDIA EGL T4 and the completed GPU pilot. Full generation is provisional until exact official LIBERO-Plus test-configuration separation has been audited. The dataset and published manifests will be shared separately, not committed to Git.

## Inputs from the replay pipeline

The replay owner delivers two datasets in the upstream RLDS/TFDS LIBERO format, each with train and val splits. The default illustrative names are libero_spatial_cam and libero_spatial_blur. The schema must match the original LIBERO image, wrist_image, state, action and language fields. Keep base-frame action labels; training and validation use the original base policy's action/proprio normalization. Do not normalize the raw replayed action labels a second time.

Copy configs/datasets.example.json to configs/datasets.json. Replace every null with actual split transition and trajectory counts. Use the same finished manifest for both experts and the joint model. Each split must come from the planned original-demo split (last five demos per task held out); do not mix pilot, validation and test seeds/configurations. Combined images are never input to training or selection. The separate data-generation package handles replay and dataset validation.

## 1. Pilot and camera adaptation gate

The examples below use 500 expert optimizer steps, rank 16, LoRA alpha 32 and LR 0.0002 as a **pilot starting point**. They are not experimentally selected final hyperparameters. Each expert uses the same batch size, gradient accumulation, optimizer, rank, LoRA scaling, and budget once chosen. The joint model receives twice the expert optimizer-step budget and draws training items in proportion to each dataset's transition count. All three policies start from the same immutable base.

Examples are Linux shell one-line commands; replace the relative paths with your paths if necessary.

```bash
python -m robust_vla.train --upstream ../VLA-Adapter-main --base ../checkpoints/base --data-root ../data --dataset-manifest configs/datasets.json --role cam --expert-steps 500 --rank 16 --lora-alpha 32 --lr 0.0002 --output ../runs/cam
```

The wrapper freezes the vision backbone, projector, ActionQuery, action head and every non-LoRA parameter. Trainable adapters are restricted to Qwen language-model layer linear modules. The original frozen action head is used in inference phase, avoiding its training-phase injected noise; gradients still flow through the frozen policy to the LoRA weights. No image augmentation is added. The pilot must verify gradients, loss and rollout success.

Export the camera expert for validation:

```bash
python -m robust_vla extract --base ../checkpoints/base --adapter ../runs/cam --output ../runs/vectors/cam.npz
python -m robust_vla export --base ../checkpoints/base --delta ../runs/vectors/cam.npz --output ../runs/models/B2-Camera
```

Use the evaluation harness to run B1 and B2-Camera on identical camera validation trials. Save raw trials in the documented CSV format (split=validation). Then:

```bash
python -m robust_vla adaptation-check --rollouts ../runs/camera_validation.csv --output ../runs/adaptation.json
```

Proceed with the core LLM-only design only after the camera expert gains at least 10 percentage points and exact paired McNemar p < 0.05. If it fails, follow the revised proposal's fallback and revise the trainable scope for every model before training B3. The current code intentionally does not implement vision/policy fallback merging.

## 2. Blur and joint baseline B3

After the pilot and adaptation gate, use the final common hyperparameters (the numbers below remain examples).

```bash
python -m robust_vla.train --upstream ../VLA-Adapter-main --base ../checkpoints/base --data-root ../data --dataset-manifest configs/datasets.json --role blur --expert-steps 500 --rank 16 --lora-alpha 32 --lr 0.0002 --output ../runs/blur
python -m robust_vla.train --upstream ../VLA-Adapter-main --base ../checkpoints/base --data-root ../data --dataset-manifest configs/datasets.json --role joint --expert-steps 500 --rank 16 --lora-alpha 32 --lr 0.0002 --output ../runs/joint
python -m robust_vla extract --base ../checkpoints/base --adapter ../runs/blur --output ../runs/vectors/blur.npz
python -m robust_vla extract --base ../checkpoints/base --adapter ../runs/joint --output ../runs/vectors/joint.npz
python -m robust_vla export --base ../checkpoints/base --delta ../runs/vectors/blur.npz --output ../runs/models/B2-Blur
python -m robust_vla export --base ../checkpoints/base --delta ../runs/vectors/joint.npz --output ../runs/models/B3
```

Each adapter directory contains adapter_config.json, adapter_model.safetensors and training_manifest.json. The manifest verifies the common base and training settings. Retain training.csv. If another training pipeline is used, inspect its exact checkpoint compatibility and provenance instead of fabricating a manifest.

## 3. Task vectors and merges

Task vectors are dense FP32 updates, (LoRA alpha/rank) B @ A. The scales used in LoRA and in task arithmetic are independent. Model state keys and shapes are checked before merging. The original checkpoint is untouched. The export copies original frozen policy files, normalization and processor metadata.

Generate the pilot grid first; configs/merging.json is the wider 126-candidate grid, while configs/merging.pilot.json contains 28. These values are proposed search ranges, not selected hyperparameters; agree/freeze the final grid after profiling the pilot before examining test results.

```bash
python -m robust_vla grid --config configs/merging.pilot.json --output ../runs/grid.json
python -m robust_vla merge --cam ../runs/vectors/cam.npz --blur ../runs/vectors/blur.npz --method average --output ../runs/vectors/B4.npz
python -m robust_vla export --base ../checkpoints/base --delta ../runs/vectors/B4.npz --output ../runs/models/B4
```

The four additional rules are ta, ties, masked_ta, masked_ties. Explicit candidate examples (not chosen results):

```bash
python -m robust_vla merge --cam ../runs/vectors/cam.npz --blur ../runs/vectors/blur.npz --method masked_ties --alpha 1 --density 0.2 --threshold 1.5 --output ../runs/vectors/example.npz
python -m robust_vla export --base ../checkpoints/base --delta ../runs/vectors/example.npz --output ../runs/models/example
```

TIES trims globally across adapted weight entries for each expert (floor of density times total entries, at least one), votes by the signed magnitude sum, and averages sign-aligned nonzero updates. Exact magnitude ties are broken deterministically by sorted weight key and flattened position; a zero sign uses the global sign majority, or remains zero when that also ties.

Ownership uses the unscaled TA/TIES output, and the original per-expert vectors. The mask is the logical union, then applied before global merge alpha. A mask cannot restore entries already zeroed by TIES. The random-mask control retains exactly the same number of entries per adapted weight matrix as the corresponding union mask.

```bash
python -m robust_vla merge --cam ../runs/vectors/cam.npz --blur ../runs/vectors/blur.npz --method masked_ties --alpha 1 --density 0.2 --threshold 1.5 --random-mask-seed 42 --output ../runs/vectors/random_example.npz
```

The .json sidecar stores provenance, cosine similarity, sign-conflict rate among jointly nonzero entries, and ownership Jaccard/density for masked methods. The .mask.npz holds the mask actually applied. Generating vectors and merging do not require CUDA, but dense vectors for a real model may require several GB of host RAM and disk. Avoid exporting every grid candidate; the screening script applies updates in memory and restores the original weights between candidates.

## 4. Validation-only hyperparameter selection

```bash
python -m robust_vla.screen --upstream ../VLA-Adapter-main --base ../checkpoints/base --data-root ../data --dataset-manifest configs/datasets.json --cam ../runs/vectors/cam.npz --blur ../runs/vectors/blur.npz --grid ../runs/grid.json --output ../runs/offline.csv
python -m robust_vla shortlist --grid ../runs/grid.json --offline ../runs/offline.csv --top-k 3 --output ../runs/shortlist.json
```

Screening evaluates normalized action L1 on both validation splits, assigns equal weight to each condition's mean, and ranks candidates within each rule. --max-batches can limit a smoke/pilot run; do not reuse those scores for final selection without deciding that budget in advance. The screening CSV can be resumed with the same recorded settings. A shortlist retains up to three candidates per rule. To export a candidate by ID, read the ID from grid.json or shortlist.json:

```bash
python -m robust_vla merge --cam ../runs/vectors/cam.npz --blur ../runs/vectors/blur.npz --candidates ../runs/shortlist.json --candidate-id CANDIDATE_ID --output ../runs/vectors/CANDIDATE_ID.npz
python -m robust_vla export --base ../checkpoints/base --delta ../runs/vectors/CANDIDATE_ID.npz --output ../runs/models/CANDIDATE_ID
```

The evaluator runs each shortlisted model on paired camera and blur validation configurations. The model column in its raw rollout CSV must be the exact candidate ID. Convert the raw results to validation scores and select the highest mean single-condition success rate per rule.

```bash
python -m robust_vla validation-scores --rollouts ../runs/validation_rollouts.csv --output ../runs/validation_scores.csv
python -m robust_vla select --shortlist ../runs/shortlist.json --rollouts ../runs/validation_scores.csv --output ../runs/selected.json
```

Select the best masked rule using its validation mean (if tied, use lexical candidate ID). Freeze all chosen settings, including random control seeds, before opening the combined test. Candidate selection explicitly rejects test records and any condition other than cam or blur. Selection does not use combined test results.

## 5. E2 test and analysis

External rollout harness contract (configs/rollouts.example.csv):

| Column | Meaning |
|---|---|
| model | B1, B2-Camera, B2-Blur, B3, B4, selected candidate ID, etc. |
| split | validation or test; separate files |
| condition | clean, cam, blur, cam+blur |
| task_id | stable LIBERO-Spatial task ID |
| trial_id | stable index for matching repetitions |
| seed | shared seed across models and matched conditions |
| initial_state_id | shared initial simulator state identifier |
| success | 0 or 1 |

Use the same matched initial states and config pairings; run ten trials/task/condition for the main 8 models. Extend the preselected best masked merge and B3 on cam+blur to twenty trials/task, keeping the original ten. Share E1 single-condition outcomes rather than repeating them. The evaluator owner creates the combined condition by applying the same individual camera and blur settings simultaneously; keep validation and test configurations disjoint. The evaluation harness is separate from the dataset-generation package; evaluation settings must be agreed and audited independently.

```bash
python -m robust_vla evaluate --rollouts ../runs/test_rollouts.csv --baseline B3 --best BEST_MASKED_ID --output ../runs/E2.json
```

The JSON reports success rates and 95% Wilson intervals, paired success-rate differences with task-stratified percentile-bootstrap CIs and exact McNemar tests, retention and interaction gaps G and delta. If the bootstrap collapses to one point, conservative exact marginal discordance bounds are used rather than declaring equivalence from a degenerate interval. The equivalence margin is +/-0.05; the whole CI must fit inside it. Treat the finite-task bootstrap as an approximate interval; report trial counts and the interval method. Gap calculations use only trials matched across all four conditions and equal condition weighting, so an expanded combined-only test does not distort delta. The primary comparison rejects unmatched trials. Other comparisons report unmatched counts.

## Verification status

All 13 CPU unit tests and nine checkpoint/runtime validation stages passed in the December 23, 2026 Colab L4 run (report: [results/validation_report.json](results/validation_report.json)). The real official checkpoint, 168 Qwen linear targets, 336 trainable LoRA tensors, task-vector extraction on three real-shaped matrices, all six merge/control methods, dense checkpoint export (979 unchanged tensors and three modified target tensors), one synthetic L1 forward/backward/optimizer step, actual PEFT serialization and merged-model action inference were verified. The reported synthetic L1 loss is not a performance result.

Real perturbed RLDS datasets, full dense expert-vector merging, long-duration training, offline validation screening and simulator rollouts are still untested. A clean closed-loop rollout and replay/data-loader integration are the next gates before production training. No experimental success rates are claimed.
