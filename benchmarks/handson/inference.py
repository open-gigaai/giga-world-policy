"""Serve a HandsOn policy using the public evaluator's WebSocket protocol."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import secrets
import sys
import threading


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_paths(checkpoint):
    from world_action_model.models.weights import resolve_model_directory

    source = Path(checkpoint).expanduser()
    if not source.is_dir():
        raise FileNotFoundError(source)
    model_dir = resolve_model_directory(source)
    export = model_dir.parent if model_dir.name == "transformer" else model_dir
    normalization = export / "normalization.json"
    if not normalization.is_file():
        raise FileNotFoundError(normalization)
    return export, model_dir, normalization


def checkpoint_metadata(checkpoint, checkpoint_step=None):
    """Describe the actual model files, never a hard-coded reference export."""
    from world_action_model.models.weights import _weight_files, read_transformer_config

    export, model_dir, normalization = _export_paths(checkpoint)
    read_transformer_config(model_dir)
    model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    declared_step = model_config["_gwp06"].get("checkpoint_step")
    if declared_step is not None and (type(declared_step) is not int or declared_step < 0):
        raise ValueError("Invalid checkpoint_step in the model configuration")
    match = re.fullmatch(r"(?:step_|checkpoint_epoch_[0-9]+_step_)([0-9]+)", export.name)
    named_step = int(match.group(1)) if match else None
    if checkpoint_step is None:
        checkpoint_step = declared_step if declared_step is not None else named_step
    if type(checkpoint_step) is not int or checkpoint_step < 0:
        raise ValueError("Provide --checkpoint-step when the model configuration and export name omit its step")
    if any(step is not None and step != checkpoint_step for step in (declared_step, named_step)):
        raise ValueError("Checkpoint step differs between the arguments, model configuration or export name")
    files, _, _ = _weight_files(model_dir)
    identities = {name: _sha256(model_dir / name) for name in sorted(files)}
    if len(identities) == 1:
        weight_hash = next(iter(identities.values()))
    else:
        entries = "".join(f"{name}\0{digest}\n" for name, digest in identities.items())
        weight_hash = hashlib.sha256(entries.encode("utf-8")).hexdigest()
    return {
        "model": "gwp06",
        "checkpoint_step": checkpoint_step,
        "checkpoint_sha256": weight_hash,
        "config_sha256": _sha256(model_dir / "config.json"),
        "normalization_sha256": _sha256(normalization),
        "action_horizon": 16,
        "adapter": "gwp06-public-nominal-bimanual-v1",
        "weight_files": identities,
    }


def write_metadata(path, metadata):
    """Allow an unchanged server to restart without replacing another model's metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(metadata, indent=2) + "\n")
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != metadata:
            raise ValueError(f"Metadata belongs to a different policy: {path}") from None


class HandsOnPolicy:
    """Predict the next 16 world-palm EEF52 commands from measured observations."""

    def __init__(self, checkpoint, base_model, device="cuda:0", *, checkpoint_step=None):
        import torch
        third_party = str(Path(__file__).resolve().parents[2] / "third_party")
        if third_party not in sys.path:
            sys.path.insert(0, third_party)
        from world_action_model.models import CasualWorldActionTransformer_MoT
        from world_action_model.models.weights import (
            load_frozen_text, load_frozen_vae, load_transformer_state, read_transformer_config,
        )
        from .adapter import HandsOnAdapter

        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("HandsOnPolicy requires an available CUDA device")
        torch.cuda.set_device(self.device)
        _, model_dir, normalization = _export_paths(checkpoint)
        self.adapter = HandsOnAdapter(normalization)
        self.metadata = checkpoint_metadata(checkpoint, checkpoint_step)
        config = read_transformer_config(model_dir)
        with torch.device("meta"):
            self.model = CasualWorldActionTransformer_MoT(**config)
        weights = load_transformer_state(model_dir)
        self.model.load_state_dict(weights, strict=True, assign=True)
        del weights
        self.model.requires_grad_(False).eval().to(self.device, self.dtype)
        self.vae, self.scale = load_frozen_vae(base_model, self.device, self.dtype)
        self.text_model, self.tokenizer = load_frozen_text(base_model, "cpu", self.dtype)
        self.mask = torch.from_numpy(self.adapter.mask).to(self.device)

    @lru_cache(maxsize=64)
    def encode_prompt(self, prompt):
        import torch

        with torch.inference_mode():
            ids, mask = self.tokenizer([prompt], return_mask=True, add_special_tokens=True,
                max_length=512, padding="max_length", truncation=True)
            length = int(mask.sum())
            context = self.text_model(ids, mask)[:, :length].to(self.dtype).contiguous()
            return context, mask[:, :length].bool().contiguous()

    def predict(self, packet, rng):
        import numpy as np
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler
        from world_action_model.models.flow import masked_flow_step

        if rng.device.type != "cpu":
            raise ValueError("HandsOn inference requires a CPU noise generator")
        observation, anchor = self.adapter.encode(packet)
        with torch.inference_mode():
            context, text_mask = (value.to(self.device) for value in self.encode_prompt(observation["prompt"]))
            state = torch.from_numpy(observation["state"]).unsqueeze(0).to(self.device, self.dtype)
            images = torch.from_numpy(observation["image"])[None, None].to(self.device, self.dtype)
            reference = self.vae.encode(images.permute(0, 2, 1, 3, 4), self.scale)
            noise = torch.randn((1, 32, 94), generator=rng, device="cpu", dtype=torch.float32)
            noise = noise.to(self.device, self.dtype)
            action = noise.clone()
            scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)
            scheduler.set_timesteps(10, device=self.device)
            for index, timestep in enumerate(scheduler.timesteps):
                _, velocity = self.model(
                    ref_latents=reference, noisy_latents=reference[:, :, :0],
                    visual_timestep=timestep[None], action_timestep=timestep[None],
                    encoder_hidden_states=context, context_mask=text_mask, state=state,
                    action=action, return_dict=False,
                )
                action = masked_flow_step(action.float(), velocity.float(), scheduler.sigmas[index],
                    scheduler.sigmas[index + 1], noise.float(), self.mask).to(self.dtype)
            commands = self.adapter.decode(action[0].float().cpu().numpy(), anchor)[:16]
        if commands.shape != (16, 52) or commands.dtype != np.float32 or not np.isfinite(commands).all():
            raise ValueError("Invalid HandsOn action chunk")
        return commands


def serve_policy(policy, *, host="127.0.0.1", port=18600, metadata_path):
    """Serve one policy with a separate CPU RNG for each evaluator connection."""
    import torch
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve

    lock = threading.Lock()

    def handle(socket):
        seed = secrets.randbits(63)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        packer = msgpack_numpy.Packer()
        print(json.dumps({"event": "session", "seed": seed}), flush=True)
        socket.send(packer.pack(policy.metadata))
        for message in socket:
            packet = msgpack_numpy.unpackb(message)
            with lock:
                actions = policy.predict(packet, generator)
            socket.send(packer.pack({"actions": actions}))

    with serve(handle, host, port, compression=None, max_size=8_000_000, ping_interval=None) as server:
        write_metadata(metadata_path, policy.metadata)
        print(f"Listening on {host}:{port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local export with transformer/ and normalization.json")
    parser.add_argument("--base-model", required=True, help="Wan2.2-TI2V-5B directory or Hugging Face repository ID")
    parser.add_argument("--metadata", type=Path, required=True, help="Write the policy identity used by the evaluator")
    parser.add_argument("--checkpoint-step", type=int, help="Required when the model configuration and export name omit its step")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18600)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    policy = HandsOnPolicy(args.checkpoint, args.base_model, args.device, checkpoint_step=args.checkpoint_step)
    serve_policy(policy, host=args.host, port=args.port, metadata_path=args.metadata)


if __name__ == "__main__":
    main()
