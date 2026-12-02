"""Read cached frozen Wan latents and gather the matching T5 token embeddings."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from .data.dataset import HandsOnDataset

LATENT_SHAPE = (48, 2, 24, 20)
RECORD_BYTES = math.prod(LATENT_SHAPE) * 2
BLOCK = 1024
PACKS = 64
TEXT_WIDTH = 4096


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def blocks(pack, size):
    for start in range(pack * BLOCK, size, PACKS * BLOCK):
        yield start, min(start + BLOCK, size)


def prepared_identity(prepared):
    return {name: file_digest(Path(prepared) / name)
            for name in ("train_index.json", "prompt_paraphrases.json", "normalization.json")}


class PromptBank:
    def __init__(self, root):
        self.root = root
        entries = json.loads((root / "text.json").read_text())
        self.lengths = np.array([length for _, length in entries], dtype=np.int64)
        self.lookup = {text: (i, length) for i, (text, length) in enumerate(entries)}
        if not len(entries) or len(self.lookup) != len(entries) or not np.all(
            (self.lengths > 0) & (self.lengths <= 512)
        ):
            raise ValueError("Invalid T5 prompt table")
        if (root / "text.bf16").stat().st_size != self.lengths.sum() * TEXT_WIDTH * 2:
            raise ValueError("Incomplete T5 token file")

    def to(self, device):
        # Only the training process keeps a device copy. Data workers keep prompt IDs.
        bits = np.memmap(self.root / "text.bf16", dtype="<i2", mode="c")
        values = torch.from_numpy(bits.reshape(-1, TEXT_WIDTH)).view(torch.bfloat16)
        return DevicePromptBank(values.to(device), torch.from_numpy(self.lengths).to(device))


class DevicePromptBank:
    def __init__(self, tokens, lengths):
        self.tokens = tokens
        self.lengths = lengths
        self.offsets = lengths.cumsum(0) - lengths
        self.positions = torch.arange(512, device=tokens.device)

    def gather(self, prompt_ids, longest):
        pos = self.positions[:longest][None, :]
        mask = pos < self.lengths[prompt_ids, None]
        ids = (self.offsets[prompt_ids, None] + pos).masked_fill(~mask, 0)
        return {"prompt_embeds": self.tokens[ids].masked_fill(~mask[:, :, None], 0),
                "prompt_mask": mask}


class FeatureDataset(Dataset):
    """Join numeric targets, visual windows and prompts using the prepared train order."""

    def __init__(self, prepared, features, *, seed=42):
        self.data = HandsOnDataset(prepared, seed=seed)
        self.root = Path(features)
        meta = json.loads((self.root / "READY.json").read_text())
        if (meta["format"] != "handson-wan-t5-v1" or meta["windows"] != len(self.data)
                or meta["prepared"] != prepared_identity(prepared)):
            raise ValueError("Feature cache does not match this prepared dataset")
        self.prompt_bank = PromptBank(self.root)
        self._files = {}

    def __len__(self):
        return len(self.data)

    def __getstate__(self):
        return {**self.__dict__, "_files": {}}

    def __getitem__(self, key):
        sample = self.data[key]
        index = int(key[0] if isinstance(key, tuple) else key)
        block, within = divmod(index, BLOCK)
        cycle, pack = divmod(block, PACKS)
        if pack not in self._files:
            self._files[pack] = (self.root / f"pack-{pack:03d}.bf16").open("rb", buffering=0)
        payload = os.pread(self._files[pack].fileno(), RECORD_BYTES,
                           (cycle * BLOCK + within) * RECORD_BYTES)
        if len(payload) != RECORD_BYTES:
            raise IOError(f"Incomplete latent at window {index}")
        pid, length = self.prompt_bank.lookup[sample["prompt"]]
        result = {k: sample[k] for k in ("state", "action", "action_dim_mask", "valid_steps", "full_video")}
        result.update(prompt_id=pid, token_count=length,
                      video_latents=torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(LATENT_SHAPE))
        return result


def collate_features(samples):
    longest = max(s["token_count"] for s in samples)
    batch = default_collate(samples)
    batch["token_count"] = longest
    return batch
