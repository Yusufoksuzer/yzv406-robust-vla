# Source review and implementation decisions

## VLA-Adapter

- The supplied vla-scripts/finetune.py has a MiniVLM initialization path (around lines 779–825) and installs LoRA with target_modules="all-linear" (833–849). It also makes ActionQuery trainable, initializes the action head/projector and includes these in training (873–910). An unchanged upstream run is not the frozen shared-policy experiment specified in the revised proposal.
- The custom training wrapper loads the complete official LIBERO-Spatial policy, preserves the action head and proprio projector, limits LoRA to Qwen language-model layer linears and checks the trainable names. The upstream action head injects noise in training phase; inference phase is used for the frozen head.
- The normal upstream save path (535–597) writes adapter and auxiliary components separately; the extractor handles ordinary PEFT LoRA factors, while the exporter keeps all frozen components and produces dense model weights on the same original base.
- VLA-Adapter's RLDS loader can calculate per-dataset statistics (prismatic/vla/datasets/rlds/dataset.py, around 205–243). Reusing base normalization and keeping its dataset_statistics.json avoids changing the interpretation of normalized actions when comparing conditions.
- The upstream LIBERO evaluator can use a local checkpoint. A real local export must still be smoke-tested against the team's combined-perturbation evaluator.

## MergeVLA

- model_merging/mergy.py includes conventional merging and TALL/ownership masks. The repository also implements per-task ownership in fusion_bench's tall_mask utilities.
- The supplied code's default merging configuration is not equivalent to the proposal: TIES aggregation includes a sum setting and hard-coded search choices. This package implements the proposal's sign-aligned mean and global per-expert trimming independently.
- The proposal's static union of ownership masks differs from the original task-specific routing. The package does not merge policy heads or activate a task router.
- Random controls match the selected union's density separately for each adapted weight tensor.

## Dependencies

The source archives contain code, not the trained project experts or simulator data. The remaining items needed for experimental results are:

1. A successful clean simulator smoke rollout. The pinned complete VLA-Adapter base checkpoint and its full-model GPU smoke test have already been verified.
2. Finished camera/blur RLDS train/val datasets with correct metadata and common split.
3. The group's finalized pilot settings and successful camera adaptation check.
4. Camera and blur adapters trained with the same common base/settings; B3 trained with their combined step budget.
5. A matched validation/test rollout harness and manifests with exact condition configurations, seeds and initial states.

E2's merging and selection code is ready for integration. All 13 CPU tests passed, followed by all nine checkpoint/runtime validation stages on a Colab L4. The executed notebook and report are included. The full VLA model loaded, completed one synthetic L1 optimization step with only Qwen LoRA gradients, serialized a real PEFT adapter, and produced finite actions of shape (8, 7) after reloading the synthetic merged checkpoint. The test updates only three real-shaped matrices in its dense merge/export path; all 979 other tensors and frozen head/projector files were unchanged. Real RLDS data loading, sustained training, full expert task vectors and LIBERO simulator evaluation remain to be verified. The fallback for a failed LLM-only adaptation check is intentionally not activated because changing the scope would change the experimental design and needs group agreement. The selection grid, optimizer and training noise policy are implementation choices to confirm during the pilot.

## Dataset generation status

The calibrated LIBERO-Spatial camera and Gaussian blur generation pipeline has been implemented. A real NVIDIA T4 EGL renderer and all-task camera geometry preflight were verified in Colab; the GPU pilot completed. The full run is in progress, so final retained counts, complete RLDS validation and real training-loader integration are not yet established. The full notebook freezes the generation code, persists staging on Drive and regenerates incomplete physical groups as a unit. The current source suite contains 33 passing CPU tests. Official LIBERO-Plus test-configuration separation remains pending; default full generation is provisional. Do not claim final evaluation readiness until the audit is complete.
