#!/usr/bin/env python3
"""GWP06 action-only policy and inference on a non-pickled NPZ observation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for folder in reversed((ROOT, ROOT / "third_party", *(ROOT / "third_party" / name for name in
                        ("giga-train", "giga-datasets", "giga-models")))):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import torch
from giga_train import Config

from world_action_model.inputs import validate_images, validate_prompts, validate_state_action
from world_action_model.models.flow import masked_flow_step, schedule
from world_action_model.trainer.runtime import encode_text, encode_video
from world_action_model.models.weights import (load_models, read_transformer_config,
    read_inference_metadata, resolve_model_directory)


class GWPPolicy:
    """Predict normalized [32,94] actions from one normalized RGB canvas/state.

    The caller owns physical coordinate conversion, normalization and execution.
    """

    def __init__(self, pretrained_dir=None, *, base_model_dir, checkpoint=None,
                 device="cuda:0", steps=10, seed=42, flow_shift=5.0):
        target = checkpoint if checkpoint is not None else pretrained_dir
        if target is None:
            raise ValueError("Provide model weights or a fine-tuned checkpoint")
        root = resolve_model_directory(target)
        base_root = resolve_model_directory(base_model_dir, base_model=True)
        self.inference_metadata = read_inference_metadata(root)
        self.checkpoint_directory = root if checkpoint is not None else None
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("GWPPolicy requires an available CUDA device")
        if type(steps) is not int or steps < 1 or not 0 < flow_shift < float("inf"):
            raise ValueError("Invalid inference steps or flow shift")
        torch.cuda.set_device(self.device)
        model_config = read_transformer_config(root)
        config = Config(dict(pretrained_dir=str(root), base_model_dir=str(base_root),
            transformer=model_config, visual_flow_shift=5.0, action_flow_shift=float(flow_shift),
            enable_gradient_checkpointing=False, precomputed_text_embeddings=False,
            text_cache_size=32, text_micro_batch_size=4))
        self.runtime = SimpleNamespace(device=self.device, dtype=self.dtype, is_main_process=False)
        self.model = load_models(self.runtime, config)["transformer"]
        self.model.requires_grad_(False).eval()
        self.steps, self.flow_shift = steps, float(flow_shift)
        self.reset(seed)

    def reset(self, seed=42):
        """Reset the independent inference RNG at an episode boundary."""
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))

    @torch.inference_mode()
    def predict(self, image, state, action_mask, prompt, *, state_mask=None):
        image = torch.as_tensor(image)
        state = torch.as_tensor(state)
        active = torch.as_tensor(action_mask)
        state_mask = None if state_mask is None else torch.as_tensor(state_mask)[None]
        validate_images(image[None, None], 1, name="image")
        validate_state_action(state[None], active[None], state_mask=state_mask,
                              normalized_state=True)
        validate_prompts([prompt], 1)
        active = active.to(self.device)
        with torch.autocast("cuda", dtype=self.dtype):
            reference = encode_video(self.runtime, image[None, None].to(self.device))
            context, context_mask = encode_text(self.runtime, [prompt])
            state = state[None].to(self.device, self.dtype)
            action = torch.randn((1, 32, 94), generator=self.generator,
                                 device=self.device, dtype=self.dtype)
            initial = action.clone()
            times, sigmas = schedule(shift=self.flow_shift, steps=self.steps)
            for index, timestep in enumerate(times):
                _, velocity = self.model(
                    ref_latents=reference, noisy_latents=reference[:, :, :0],
                    visual_timestep=torch.zeros(1, device=self.device, dtype=self.dtype),
                    action_timestep=timestep.reshape(1).to(self.device, self.dtype),
                    encoder_hidden_states=context, context_mask=context_mask.bool(),
                    state=state, action=action, return_dict=False)
                following = float(sigmas[index + 1]) if index + 1 < len(sigmas) else 0.0
                action = masked_flow_step(action, velocity, float(sigmas[index]), following,
                                          initial, active)
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Non-finite action during denoising")
        return action[0].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", help="GWP06 model directory or Hugging Face repository ID")
    parser.add_argument("--base-model", required=True, help="Wan2.2-TI2V-5B directory or Hugging Face repository ID")
    parser.add_argument("--checkpoint", help="Fine-tuned model directory or repository ID; overrides --weights")
    parser.add_argument("--input", type=Path, required=True, help="NPZ: image, state, action_mask, prompt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.weights and not args.checkpoint:
        parser.error("Provide --weights or --checkpoint")
    if args.output.exists():
        raise FileExistsError(args.output)
    import numpy as np
    with np.load(args.input, allow_pickle=False) as data:
        image, state, mask = (data[k].copy() for k in ("image", "state", "action_mask"))
        prompt = data["prompt"]
        if prompt.shape != () or prompt.dtype.kind != "U":
            raise ValueError("prompt must be a Unicode scalar")
        prompt = prompt.item()
    policy = GWPPolicy(args.weights, base_model_dir=args.base_model,
                       checkpoint=args.checkpoint, device=args.device,
                       steps=args.steps, seed=args.seed)
    action = policy.predict(image, state, mask, prompt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, action=action)
    print(f"Saved normalized actions {action.shape} to {args.output}")


if __name__ == "__main__":
    main()
