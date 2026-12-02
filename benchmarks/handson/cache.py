"""Precompute frozen conditioning features for HandsOn fine-tuning."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

from .data.dataset import HandsOnDataset
from .features import (BLOCK, LATENT_SHAPE, PACKS, RECORD_BYTES, TEXT_WIDTH,
                       blocks, file_digest, prepared_identity)


@contextmanager
def lock(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@contextmanager
def publish(path):
    """Keep a failed write out of the finished cache."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        yield staging
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def write_json(path, obj):
    with publish(path) as tmp:
        tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")


def write_tensor(handle, tensor, shape):
    if tensor.shape != shape or not tensor.isfinite().all():
        raise ValueError(f"Invalid encoder output: expected {shape}, got {tuple(tensor.shape)}")
    bits = tensor.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy()
    handle.write(bits.astype("<i2", copy=False).tobytes())


def encode_texts(data, args, device):
    from world_action_model.models.weights import load_frozen_text

    prompts = set()
    for row in data.rows:
        canonical = row["prompt"]
        prompts.add(canonical)
        prompts.update(data.train_prompts[row["source_task"], canonical])
    encoder, tokenizer = load_frozen_text(args.base_model, device, torch.bfloat16)
    entries = []
    with publish(args.output / "text.bf16") as tmp, tmp.open("wb") as handle:
        for text in sorted(prompts):
            ids, mask = tokenizer([text], return_mask=True, add_special_tokens=True,
                                  max_length=512, padding="max_length", truncation=True)
            ids, mask = ids.to(device), mask.to(device)
            embed = encoder(ids, mask)[0][mask[0].bool()]
            if not 1 <= len(embed) <= 512:
                raise ValueError("Invalid token count")
            write_tensor(handle, embed, (len(embed), TEXT_WIDTH))
            entries.append([text, len(embed)])
    write_json(args.output / "text.json", entries)


@torch.inference_mode()
def build(args):
    from world_action_model.models.weights import (read_wan_config, load_frozen_vae,
                                                   resolve_model_directory)

    rank = int(os.environ.get("RANK", "0"))
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    args.base_model = resolve_model_directory(args.base_model, base_model=True)
    data = HandsOnDataset(args.prepared, data_root=args.data_root)
    sizes = [sum(stop - start for start, stop in blocks(i, len(data))) * RECORD_BYTES
             for i in range(PACKS)]
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = args.base_model / "google/umt5-xxl"
    identity = {"format": "handson-wan-t5-v1", "windows": len(data),
                "prepared": prepared_identity(args.prepared),
                "vae": file_digest(args.base_model / "Wan2.2_VAE.pth"),
                "text_encoder": file_digest(args.base_model / "models_t5_umt5-xxl-enc-bf16.pth"),
                "resource_contract": hashlib.sha256(
                    (json.dumps(read_wan_config(), indent=2) + "\n").encode("utf-8")).hexdigest(),
                "tokenizer": {str(p.relative_to(tokenizer_dir)): file_digest(p)
                              for p in sorted(tokenizer_dir.rglob("*")) if p.is_file()}}
    if not identity["tokenizer"]:
        raise ValueError("Tokenizer directory is empty")
    with lock(root / ".plan.lock"):
        plan = root / "plan.json"
        if plan.exists() and json.loads(plan.read_text()) != identity:
            raise ValueError("Output contains features for different inputs; select another directory")
        if not plan.exists():
            write_json(plan, identity)
    if rank == 0:
        with lock(root / ".text.lock"):
            if not (root / "text.json").exists():
                encode_texts(data, args, device)
    vae = None
    for pack in range(rank, PACKS, workers):
        if not sizes[pack]:
            continue
        dest = root / f"pack-{pack:03d}.bf16"
        with lock(root / f".pack-{pack:03d}.lock"):
            if dest.exists() and dest.stat().st_size == sizes[pack]:
                continue
            if vae is None:
                vae, scale = load_frozen_vae(args.base_model, device, torch.bfloat16)
            with publish(dest) as tmp, tmp.open("wb") as handle:
                for start, stop in blocks(pack, len(data)):
                    for clip in data.video_clips(start, stop):
                        images = clip.to(device, torch.bfloat16).permute(1, 0, 2, 3)[None]
                        write_tensor(handle, vae.encode(images, scale)[0], LATENT_SHAPE)
                if handle.tell() != sizes[pack]:
                    raise ValueError(f"Unexpected number of visual features in pack {pack}")
        print(f"Finished visual pack {pack + 1}/{PACKS}", flush=True)
    # Workers publish immutable packs independently; the last one seals the cache.
    with lock(root / ".plan.lock"):
        if (root / "text.json").is_file() and all(
            (root / f"pack-{i:03d}.bf16").is_file() and
            (root / f"pack-{i:03d}.bf16").stat().st_size == n
            for i, n in enumerate(sizes) if n
        ):
            write_json(root / "READY.json", identity)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'third_party'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Override the prepared dataset's video root")
    parser.add_argument("--base-model", required=True, help="Wan2.2-TI2V-5B directory or model repository")
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
