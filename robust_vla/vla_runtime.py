import copy
import importlib.util
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .checkpoints import BASE_KEY, base_identity, component, read_json

def load_upstream(path):
    path = Path(path).resolve()
    source = path / "vla-scripts" / "finetune.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    sys.path.insert(0, str(path))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    spec = importlib.util.spec_from_file_location("vla_adapter_finetune", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if (module.NUM_ACTIONS_CHUNK, module.ACTION_DIM, module.PROPRIO_DIM) != (8, 7, 8):
        raise ValueError("Expected LIBERO constants: chunk=8, action=7, proprio=8")
    return module


def seed_all(seed):
    import torch
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.random.set_seed(seed)


def load_policy(upstream, base, pro, seed):
    torch = upstream.torch
    if not torch.cuda.is_available():
        raise RuntimeError("Training/evaluation requires a CUDA GPU")
    seed_all(seed)
    base = Path(base).resolve()
    identity = base_identity(base)
    upstream.AutoConfig.register("openvla", upstream.OpenVLAConfig)
    upstream.AutoImageProcessor.register(upstream.OpenVLAConfig, upstream.PrismaticImageProcessor)
    upstream.AutoProcessor.register(upstream.OpenVLAConfig, upstream.PrismaticProcessor)
    upstream.AutoModelForVision2Seq.register(upstream.OpenVLAConfig, upstream.OpenVLAForActionPrediction)
    processor = upstream.AutoProcessor.from_pretrained(str(base), trust_remote_code=False)
    model = upstream.AutoModelForVision2Seq.from_pretrained(
        str(base), torch_dtype=torch.bfloat16, low_cpu_mem_usage=False,
        trust_remote_code=False).to("cuda:0")
    model.vision_backbone.set_num_images_in_input(2)
    head = upstream.L1RegressionActionHead(input_dim=model.llm_dim, hidden_dim=model.llm_dim,
                                           action_dim=upstream.ACTION_DIM, use_pro_version=pro)
    projector = upstream.ProprioProjector(llm_dim=model.llm_dim, proprio_dim=upstream.PROPRIO_DIM)
    for module, name in ((head, "action_head"), (projector, "proprio_projector")):
        state = torch.load(component(base, name), map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        module.load_state_dict(state, strict=True)
        module.to(device="cuda:0", dtype=torch.bfloat16)
        module.requires_grad_(False).eval()
    model.requires_grad_(False).eval()
    model.norm_stats = read_json(base / "dataset_statistics.json")
    model.config.use_cache = False
    tokenizer = upstream.ActionTokenizer(processor.tokenizer)
    transform = upstream.RLDSBatchTransform(
        tokenizer, processor.tokenizer, image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=upstream.PurePromptBuilder, use_wrist_image=True,
        use_proprio=True, use_minivlm=True)
    collator = upstream.PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right")
    return SimpleNamespace(model=model, head=head, projector=projector, processor=processor,
                           tokenizer=tokenizer, transform=transform, collator=collator,
                           base=base, base_id=identity)


def build_dataset(policy, upstream, root, spec, train, shuffle_buffer):
    from prismatic.vla.datasets.rlds import dataset as rlds
    from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
    from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS
    from prismatic.vla.datasets.rlds.oxe.materialize import make_oxe_dataset_kwargs
    name = spec["name"]
    split = "train" if train else "val"
    transitions, trajectories = spec[f"{split}_transitions"], spec[f"{split}_trajectories"]
    if not isinstance(transitions, int) or not isinstance(trajectories, int) or min(transitions, trajectories) < 1:
        raise ValueError(f"Provide actual {split} transition and trajectory counts for {name}")
    OXE_DATASET_CONFIGS[name] = copy.deepcopy(OXE_DATASET_CONFIGS[BASE_KEY])
    OXE_STANDARDIZATION_TRANSFORMS[name] = OXE_STANDARDIZATION_TRANSFORMS[BASE_KEY]
    kwargs = make_oxe_dataset_kwargs(name, Path(root), load_camera_views=("primary", "wrist"),
                                     load_depth=False, load_proprio=True, load_language=True)
    kwargs.pop("dataset_frame_transform_kwargs", None)
    stats = copy.deepcopy(policy.model.norm_stats[BASE_KEY])
    stats.update(num_transitions=transitions, num_trajectories=trajectories)
    dataset, _ = rlds.make_dataset_from_rlds(**kwargs, train=train, shuffle=train,
                                              dataset_statistics=stats)
    dataset = rlds.apply_trajectory_transforms(dataset, train=train, window_size=1,
                    future_action_window_size=upstream.NUM_ACTIONS_CHUNK-1,
                    skip_unlabeled=True, goal_relabeling_strategy="uniform")
    dataset = dataset.flatten()
    if train:
        dataset = dataset.shuffle(shuffle_buffer).repeat()
    dataset = rlds.apply_frame_transforms(dataset, train=False,
                                         resize_size=tuple(policy.model.config.image_sizes),
                                         num_parallel_calls=4)
    return dataset


def batches(policy, upstream, root, manifest, role, train, batch_size, seed, shuffle_buffer=1024):
    names = ("cam", "blur") if role == "joint" else (role,)
    datasets = [build_dataset(policy, upstream, root, manifest[name], train, shuffle_buffer) for name in names]
    iterators = [iter(d.as_numpy_iterator()) for d in datasets]
    if train:
        weights = np.asarray([manifest[name]["train_transitions"] for name in names], dtype=float)
        weights /= weights.sum()
        rng = np.random.default_rng(seed)
        while True:
            items = [policy.transform(next(iterators[rng.choice(len(names), p=weights)])) for _ in range(batch_size)]
            yield policy.collator(items)
    else:
        items = []
        for iterator in iterators:
            for item in iterator:
                items.append(policy.transform(item))
                if len(items) == batch_size:
                    yield policy.collator(items)
                    items = []
        if items:
            yield policy.collator(items)


def action_loss(upstream, policy, batch):
    torch = upstream.torch
    batch = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    batch["proprio"] = batch["proprio"].reshape(batch["actions"].shape[0], -1).to(torch.bfloat16)
    base_model = policy.model.get_base_model() if hasattr(policy.model, "get_base_model") else policy.model
    patches = base_model.vision_backbone.get_num_patches() * base_model.vision_backbone.get_num_images_in_input()
    return upstream.run_forward_pass(
        vla=policy.model, action_head=SimpleNamespace(module=policy.head), proprio_projector=policy.projector,
        batch=batch, action_tokenizer=policy.tokenizer, device_id=torch.device("cuda:0"),
        use_l1_regression=True, use_proprio=True, use_film=False, num_patches=patches,
        cfg=SimpleNamespace(phase="Inference"))[0]
