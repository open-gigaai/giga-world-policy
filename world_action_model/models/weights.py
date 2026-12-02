"""Load GWP06 Hugging Face transformers and the frozen Wan encoders."""
import inspect
import json
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
import re

import torch
from safetensors.torch import load_file

MODEL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "model.json"
ACTION_METADATA = {"format_version": 1, "action_dim": 94,
                   "action_representation": "relative_eef_or_joint",
                   "relative_norm_mode": "empirical", "action_horizon": 32,
                   "normalization": "robot_quantile", "include_auxiliary_arm_joints": False}
MODEL_FIELDS = frozenset((
    "patch_size", "num_attention_heads", "attention_head_dim", "in_channels", "out_channels",
    "text_dim", "freq_dim", "ffn_dim", "num_layers", "cross_attn_norm", "qk_norm", "eps",
    "image_dim", "added_kv_proj_dim", "rope_max_seq_len", "pos_embed_seq_len",
    "action_expert_dim", "action_ffn_dim", "in_action_channels", "out_action_channels",
    "num_embodiments",
))


def read_wan_config():
    """Read frozen encoder settings from the shared model configuration."""
    return json.loads(MODEL_CONFIG.read_text())["wan"]


def resolve_model_directory(value, *, base_model=False, revision=None):
    """Resolve a local directory or download only the required Hugging Face files."""
    value = str(value)
    path = Path(value).expanduser()
    if not path.is_dir():
        if path.exists() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise FileNotFoundError(value)
        from huggingface_hub import snapshot_download
        options = {"revision": revision} if revision is not None else {}
        if base_model:
            resources = read_wan_config()
            patterns = ["Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"]
            if revision is None and value == resources["repo_id"]:
                options["revision"] = resources["revision"]
        else:
            patterns = ["config.json", "transformer/config.json", "*.safetensors",
                        "*.safetensors.index.json", "*.bin", "*.bin.index.json"]
        path = Path(snapshot_download(repo_id=value, allow_patterns=patterns, **options))
    path = path.resolve()
    if not base_model and not (path / "config.json").is_file() and (path / "transformer/config.json").is_file():
        path = path / "transformer"
    if not base_model and not (path / "config.json").is_file():
        raise FileNotFoundError(path / "config.json")
    return path


def _member(root, name):
    # Hugging Face snapshots may link to a shared blob cache.
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe weight path: {name}")
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_inference_metadata(directory):
    """Read the versioned GWP06 action interface from the model configuration."""
    root = resolve_model_directory(directory)
    metadata = json.loads((root / "config.json").read_text()).get("_gwp06")
    if not isinstance(metadata, dict) or any(
            type(metadata.get(key)) is not type(value) or metadata[key] != value
            for key, value in ACTION_METADATA.items()):
        raise ValueError("Expected GWP06 format_version=1 with relative94 / empirical / 32-step action semantics")
    return metadata


def read_transformer_config(directory):
    root = resolve_model_directory(directory)
    read_inference_metadata(root)
    payload = json.loads((root / "config.json").read_text())
    config = {k: v for k, v in payload.items() if not k.startswith("_")}
    if set(config) - MODEL_FIELDS:
        raise ValueError(f"Unsupported model configuration: {sorted(set(config) - MODEL_FIELDS)}")
    if (config.get("in_action_channels"), config.get("out_action_channels"),
            config.get("num_embodiments")) != (94, 94, 1):
        raise ValueError("GWP06 requires the shared 94-D model")
    return config


def _weight_files(root):
    """Prefer safetensors, accepting standard Diffusers and Transformers filenames."""
    candidates = ["diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.safetensors.index.json",
                  "model.safetensors", "model.safetensors.index.json", "diffusion_pytorch_model.bin",
                  "diffusion_pytorch_model.bin.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"]
    selected = next((name for name in candidates if (root / name).is_file()), None)
    if selected is None:
        raise FileNotFoundError(f"No Hugging Face transformer weights in {root}")
    if not selected.endswith(".index.json"):
        return [selected], None, None
    index = json.loads((root / selected).read_text())
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
        raise ValueError("Invalid Hugging Face weight_map")
    files = sorted(set(mapping.values()))
    suffix = ".safetensors" if ".safetensors." in selected else ".bin"
    for name in files:
        if not name.endswith(suffix):
            raise ValueError("Mixed weight formats in one shard index")
        _member(root, name)
    return files, selected, index


def load_transformer_state(directory):
    """Read a complete state dictionary, rejecting missing/extra indexed tensors."""
    root = resolve_model_directory(directory)
    files, _, index = _weight_files(root)
    state, total_size = {}, 0
    for name in files:
        path = _member(root, name)
        if name.endswith(".safetensors"):
            shard = load_file(str(path), device="cpu")
        else:
            try:
                shard = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            except RuntimeError as error:
                if "mmap can only be used" not in str(error):
                    raise
                shard = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(shard, Mapping) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in shard.items()):
            raise ValueError("Expected a raw Hugging Face tensor state dictionary")
        if index is not None:
            expected = {key for key, filename in index["weight_map"].items() if filename == name}
            if set(shard) != expected:
                raise ValueError(f"Transformer shard keys differ from index: {name}")
        if set(state).intersection(shard):
            raise ValueError(f"Duplicate transformer keys: {name}")
        total_size += sum(value.numel() * value.element_size() for value in shard.values())
        state.update(shard)
    declared_size = index.get("metadata", {}).get("total_size") if index else None
    if declared_size is not None and declared_size != total_size:
        raise ValueError("Transformer tensor byte count differs from index")
    if not state:
        raise ValueError("Empty transformer weights")
    return state


def load_frozen_vae(base_model_dir, device, dtype=torch.bfloat16):
    """Load the frozen Wan video encoder and its latent normalization scale."""
    from wan.modules.vae2_2 import WanVAE_

    if dtype != torch.bfloat16:
        raise ValueError("GWP06 frozen encoders require BF16")
    base = resolve_model_directory(base_model_dir, base_model=True)
    with torch.device("meta"):
        vae = WanVAE_(dim=160, dec_dim=256, z_dim=48, temperal_downsample=[False, True, True])
    state = torch.load(base / "Wan2.2_VAE.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(state, strict=True, assign=True)
    del state
    if any(value.is_meta for value in vae.state_dict().values()):
        raise ValueError("Uninitialized VAE tensors")
    vae.requires_grad_(False).eval().to(device=device, dtype=dtype)
    resources = read_wan_config()
    # Keep the original FP32 reciprocal followed by BF16 casting.
    mean = torch.tensor(resources["vae"]["latents_mean"], dtype=torch.float32)
    inverse_std = 1.0 / torch.tensor(resources["vae"]["latents_std"], dtype=torch.float32)
    scale = [value.to(device=device, dtype=dtype) for value in (mean, inverse_std)]
    return vae, scale


def load_frozen_text(base_model_dir, device, dtype=torch.bfloat16):
    """Load the frozen UMT5 encoder and the matching tokenizer."""
    from wan.modules.t5 import umt5_xxl
    from wan.modules.tokenizers import HuggingfaceTokenizer

    if dtype != torch.bfloat16:
        raise ValueError("GWP06 frozen encoders require BF16")
    base = resolve_model_directory(base_model_dir, base_model=True)
    encoder = umt5_xxl(encoder_only=True, return_tokenizer=False,
                      dtype=torch.bfloat16, device="meta")
    state = torch.load(base / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True)
    encoder.load_state_dict(state, strict=True, assign=True)
    del state
    if any(value.is_meta for value in encoder.state_dict().values()):
        raise ValueError("Uninitialized text encoder tensors")
    encoder.requires_grad_(False).eval().to(device=device, dtype=dtype)
    tokenizer = HuggingfaceTokenizer(name=str(base / "google/umt5-xxl"), seq_len=512, clean="whitespace")
    return encoder, tokenizer


def load_models(trainer, config):
    from giga_train import ModuleDict
    from world_action_model.models import CasualWorldActionTransformer_MoT

    if trainer.dtype != torch.bfloat16:
        raise ValueError("GWP06 uses BF16 frozen encoders; another dtype changes the pretrained contract")
    root = resolve_model_directory(config.pretrained_dir, revision=config.get("pretrained_revision"))
    model_config = read_transformer_config(root)
    if config.get("transformer") is not None:
        defaults = {name: parameter.default for name, parameter in
                    inspect.signature(CasualWorldActionTransformer_MoT.__init__).parameters.items()
                    if parameter.default is not inspect.Parameter.empty}
        actual = defaults | dict(config.transformer)
        expected = defaults | model_config
        if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("Transformer configuration differs from the selected weights")
    with torch.device("meta"):
        transformer = CasualWorldActionTransformer_MoT(**model_config)
    weights = load_transformer_state(root)
    transformer.load_state_dict(weights, strict=True, assign=True)
    del weights
    trainer._precomputed_video_latents = bool(config.get("precomputed_video_latents", False))
    trainer._precomputed_text_embeddings = (trainer._precomputed_video_latents or
                                           bool(config.get("precomputed_text_embeddings", False)))
    base = None
    if not trainer._precomputed_video_latents or not trainer._precomputed_text_embeddings:
        base = resolve_model_directory(config.base_model_dir, base_model=True,
                                       revision=config.get("base_model_revision"))
    if trainer._precomputed_video_latents:
        trainer.vae = None
        trainer.latents_mean = trainer.latents_std = None
    else:
        trainer.vae, scale = load_frozen_vae(base, trainer.device, trainer.dtype)
        trainer.latents_mean, trainer.latents_std = scale
    if trainer._precomputed_text_embeddings:
        trainer.text_encoder = trainer.tokenizer = None
    else:
        trainer.text_encoder, trainer.tokenizer = load_frozen_text(base, trainer.device, trainer.dtype)
        trainer._prompt_embedding_cache = OrderedDict()
        trainer._text_cache_size = int(config.get("text_cache_size", 32))
        trainer._text_micro_batch_size = int(config.get("text_micro_batch_size", 4))
        if min(trainer._text_cache_size, trainer._text_micro_batch_size) < 1:
            raise ValueError("Text cache and encoder microbatch must be positive")
    for name in ("vae", "text_encoder"):
        component = getattr(trainer, name, None)
        if component is not None and any(p.is_meta or p.requires_grad for p in component.parameters()):
            raise ValueError(f"Frozen component not fully loaded: {name}")
    trainer.vae_scale_factor_temporal, trainer.vae_scale_factor_spatial = 4, 16
    trainer.action_dim, trainer.num_embodiments = 94, 1
    trainer.visual_flow_shift = float(config.visual_flow_shift)
    trainer.action_flow_shift = float(config.action_flow_shift)
    if any(t.is_meta for t in transformer.state_dict().values()):
        raise ValueError("Uninitialized transformer tensors")
    if not all(p.requires_grad for p in transformer.parameters()):
        raise ValueError("Expected all transformer parameters to be trainable")
    transformer.to(device=trainer.device, dtype=trainer.dtype)
    if config.get("enable_gradient_checkpointing", True):
        transformer.enable_gradient_checkpointing()
    return ModuleDict(dict(transformer=transformer)).train()
