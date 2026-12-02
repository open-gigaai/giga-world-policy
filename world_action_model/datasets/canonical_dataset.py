"""Read prepared GWP06 training windows independently of a benchmark.

The manifest identifies immutable NPZ samples. Data adapters assemble five RGB
frames and supply normalized canonical94 state/actions; this reader does not
infer robot layouts, camera frames, prompts or normalization statistics.
"""
from __future__ import annotations

import operator
import os
from pathlib import PurePosixPath

import numpy as np
import torch
from giga_datasets.datasets.base_dataset import BaseDataset
from giga_datasets.datasets.dataset import register_dataset

from .storage import LocalFiles, read_manifest


def _sample_key(value):
    if (not isinstance(value, str) or not value or "\\" in value
            or PurePosixPath(value).is_absolute()
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError("Sample paths must be relative file paths without traversal")
    if PurePosixPath(value).suffix != ".npz":
        raise ValueError("CanonicalDataset samples must be NPZ files")
    return value


@register_dataset
class CanonicalDataset(BaseDataset):
    """Map immutable manifest rows to the existing GWP06 training tensor contract.

    NPZ fields: uint8 ``images[5,H,W,3]`` (RGB), or normalized floating-point
    ``images[5,3,H,W]`` in [-1,1]; normalized floating-point
    ``state[1,94]`` and ``action[32,94]``, boolean ``action_dim_mask[94]``, and
    a Unicode scalar ``prompt``. Inactive slots must be zero. Pixel dimensions
    must be multiples of 32; every sample in a batch must have the same shape.
    """

    def __init__(self, source, manifest="manifest.json", manifest_sha256=None,
                 image_size=None, transform=None):
        super().__init__(data_path=str(source), transform=transform)
        from world_action_model.models.weights import ACTION_METADATA

        self.source = str(source)
        payload, self.manifest_sha256 = read_manifest(
            self.source, manifest, expected_sha256=manifest_sha256)
        if not isinstance(payload, dict) or payload.get("format") != "gwp06-npz-v1":
            raise ValueError("Expected a gwp06-npz-v1 manifest")
        metadata = payload.get("action_metadata")
        if not isinstance(metadata, dict) or any(
                type(metadata.get(key)) is not type(value) or metadata[key] != value
                for key, value in ACTION_METADATA.items()):
            raise ValueError("Manifest action_metadata must match the GWP06 relative94 interface")
        self.action_metadata = dict(metadata)
        rows = payload.get("samples")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Manifest samples must be a nonempty list")
        self._keys, self._objects = [], {}
        ids = set()
        for row in rows:
            if (not isinstance(row, dict) or not {"path", "size", "md5"} <= row.keys()
                    or set(row) - {"path", "size", "md5", "id"}):
                raise ValueError("Each sample requires path, size and md5, with optional id")
            key = _sample_key(row["path"])
            digest, size = row["md5"], row["size"]
            if (type(size) is not int or size <= 0 or not isinstance(digest, str)
                    or len(digest) != 32 or any(c not in "0123456789abcdefABCDEF" for c in digest)):
                raise ValueError("Sample size and MD5 must describe the complete NPZ file")
            sample_id = row.get("id", key)
            if not isinstance(sample_id, str) or not sample_id or sample_id in ids or key in self._objects:
                raise ValueError("Sample ids and paths must be nonempty and unique")
            ids.add(sample_id)
            self._keys.append(key)
            self._objects[key] = {"size": size, "md5": digest.lower()}
        if image_size is not None and (
                not isinstance(image_size, (list, tuple)) or len(image_size) != 2
                or any(type(n) is not int or n <= 0 or n % 32 for n in image_size)):
            raise ValueError("image_size must be [height, width], positive multiples of 32")
        self.image_size = tuple(image_size) if image_size is not None else None
        self._store = None
        self._store_pid = None

    @classmethod
    def load(cls, data_or_config):
        config = dict(data_or_config)
        config.pop("_class_name", None)
        return cls(**config)

    @property
    def input_contract(self):
        return {"format": "gwp06-npz-v1", "manifest_sha256": self.manifest_sha256,
                "action_metadata": dict(self.action_metadata),
                "image_size": list(self.image_size) if self.image_size is not None else None}

    def __len__(self):
        return len(self._keys)

    def _local_files(self):
        if self._store is None or self._store_pid != os.getpid():
            # Workers keep independent file-verification state.
            self._store = LocalFiles(self.source, objects=self._objects)
            self._store_pid = os.getpid()
        return self._store

    def _index(self, index):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Sample indices must be integers")
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return index

    def __getitems__(self, indices):
        indices = [self._index(index) for index in indices]
        return [self[index] for index in indices]

    def _get_data(self, index):
        key = self._keys[self._index(index)]
        path = self._local_files().resolve(key)
        with np.load(path, allow_pickle=False) as sample:
            fields = {"images", "state", "action", "action_dim_mask", "prompt"}
            if set(sample.files) != fields:
                raise ValueError(f"NPZ sample requires exactly {sorted(fields)}")
            images = sample["images"]
            uint8_images = images.dtype == np.uint8
            float_images = np.issubdtype(images.dtype, np.floating)
            if images.ndim != 4 or images.shape[0] != 5:
                raise ValueError("images must contain five RGB frames")
            spatial = images.shape[1:3] if uint8_images else images.shape[2:4]
            if (not (uint8_images or float_images)
                    or (images.shape[-1] if uint8_images else images.shape[1]) != 3
                    or min(spatial) <= 0 or any(n % 32 for n in spatial)
                    or (self.image_size is not None and spatial != self.image_size)
                    or (float_images and (not np.isfinite(images).all() or (np.abs(images) > 1).any()))):
                raise ValueError("images must be uint8 RGB [5,H,W,3] or finite normalized [5,3,H,W] in [-1,1], with configured multiples-of-32 dimensions")
            mask = sample["action_dim_mask"]
            if mask.dtype != np.bool_ or mask.shape != (94,) or not mask.any():
                raise ValueError("action_dim_mask must be nonempty boolean [94]")
            state, action = sample["state"], sample["action"]
            for name, values, shape in (("state", state, (1, 94)), ("action", action, (32, 94))):
                if (not np.issubdtype(values.dtype, np.floating) or values.shape != shape
                        or not np.isfinite(values).all() or (np.abs(values) > 1).any()
                        or (values[..., ~mask] != 0).any()):
                    raise ValueError(f"{name} must be finite normalized {shape} in [-1,1], with inactive slots zero")
            prompt = sample["prompt"]
            if prompt.shape != () or prompt.dtype.kind != "U" or not str(prompt.item()).strip():
                raise ValueError("prompt must be a nonempty Unicode scalar")
            if uint8_images:
                tensor_images = torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).float()
                tensor_images = tensor_images / 127.5 - 1.0
            else:
                # Retain prepared float32 pixels exactly, including interpolated
                # values that cannot survive a conversion back through uint8.
                tensor_images = torch.from_numpy(np.array(images, dtype=np.float32, copy=True))
            return {"images": tensor_images, "ref_images": tensor_images[:1],
                    "state": torch.from_numpy(np.array(state, dtype=np.float32, copy=True)),
                    "action": torch.from_numpy(np.array(action, dtype=np.float32, copy=True)),
                    "action_dim_mask": torch.from_numpy(mask.copy()), "prompt": str(prompt.item())}

    def __getstate__(self):
        return {**self.__dict__, "_store": None, "_store_pid": None}

    def close(self):
        store = getattr(self, "_store", None)
        if store is not None and getattr(self, "_store_pid", None) == os.getpid():
            store.close()
        self._store = None
        self._store_pid = None
