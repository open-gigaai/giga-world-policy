"""Window-aligned numeric actions, image mosaics and deterministic language prompts."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .codec import CONTRACT, check_camera, encode_window, normalize, valid_mask

CAMERAS = ("front", "wrist_left", "wrist_right")
OFFSETS = np.array(CONTRACT["image_offsets"])
HORIZON = len(CONTRACT["action_offsets"])


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_frames(path, indices):
    import av

    wanted = set(map(int, indices))
    found = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 1
        container.seek(int(Fraction(min(wanted), 30) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing frame timestamp in {path}")
            stamp = frame.pts * stream.time_base
            index = round(stamp * 30)
            if index in wanted:
                if abs(stamp - Fraction(index, 30)) >= Fraction(1, 60):
                    raise ValueError(f"Unexpected timestamp at frame {index} in {path}")
                found[index] = frame.to_ndarray(format="rgb24")
            if index >= max(wanted):
                break
    if found.keys() != wanted:
        raise ValueError(f"Missing frames {wanted - found.keys()} in {path}")
    return [found[int(i)] for i in indices]


def mosaic(views):
    """Resize RGB views and stack front over the left/right wrist pair, range [-1, 1]."""
    tensors = []
    for name, size in zip(CAMERAS, ((256, 320), (128, 160), (128, 160))):
        value = torch.from_numpy(np.stack(views[name])).permute(0, 3, 1, 2).float()
        tensors.append(F.interpolate(value, size=size, mode="bilinear", align_corners=False))
    return torch.cat((tensors[0], torch.cat(tensors[1:], dim=3)), dim=2) / 127.5 - 1


class HandsOnDataset(Dataset):
    """Read the prepared split. An optional (index, draw) key drives prompt sampling.

    Passing draw=-1 uses the canonical prompt. Supplying data_root overrides the
    original dataset location stored in READY.json for a relocated video tree.
    """

    def __init__(self, prepared, split="train", *, data_root=None, decode=False, seed=42):
        if split not in ("train", "validation"):
            raise ValueError(f"Unknown split {split!r}")
        self.prepared = Path(prepared)
        self.split = split
        self.decode = decode
        self.seed = int(seed)
        ready = read_json(self.prepared / "READY.json")
        self.root = (Path(data_root) if data_root is not None else self.prepared / ready["root"]).resolve()
        norm_file = self.prepared / "normalization.json"
        self.norm = read_json(norm_file)
        if (self.norm["contract"] != CONTRACT or
                hashlib.sha256(norm_file.read_bytes()).hexdigest() != ready["normalization_sha256"]):
            raise ValueError("Incompatible HandsOn normalization statistics")
        self.rows = read_json(self.prepared / f"{split}_index.json")
        self.ends = np.cumsum([r["windows"] for r in self.rows])
        self.starts = np.r_[0, self.ends[:-1]]
        self.by_episode = {r["episode_index"]: i for i, r in enumerate(self.rows)}
        self.state = np.load(self.prepared / f"{split}_state52.npy", mmap_mode="r")
        self.action = np.load(self.prepared / f"{split}_action52.npy", mmap_mode="r")
        check_camera([r["camera_cv_from_world"] for r in self.rows])
        self.mask = valid_mask()
        bank = read_json(self.prepared / "prompt_paraphrases.json")
        self.train_prompts = {(r["task"], r["canonical"]): r["train"] for r in bank["prompts"].values()}
        self.canonical_probability = float(bank["sampling"]["canonical_probability"])

    def __len__(self):
        return int(self.ends[-1])

    def anchor_index(self, episode, frame):
        i = self.by_episode[episode]
        if not 0 <= frame < self.rows[i]["windows"]:
            raise IndexError(frame)
        return int(self.starts[i] + frame)

    def _window(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = int(np.searchsorted(self.ends, index, side="right"))
        return self.rows[i], int(index - self.starts[i])

    def video_clip(self, index):
        """Load only this window's five RGB frames as a [5, 3, 384, 320] mosaic."""
        return next(self.video_clips(index, index + 1))

    def video_clips(self, start, stop):
        """Yield clips in [start, stop), sharing video seeks and resizing within an episode."""
        if not 0 <= start <= stop <= len(self):
            raise IndexError((start, stop))
        while start < stop:
            row, frame = self._window(start)
            count = min(32, row["windows"] - frame, stop - start)
            anchors = np.arange(count)[:, None] + frame
            indices, inverse = np.unique(
                np.minimum(anchors + OFFSETS, row["frames"] - 1), return_inverse=True
            )
            frames = mosaic({
                name: read_frames(self.root / row["video_paths"][name], indices) for name in CAMERAS
            })
            for selection in inverse.reshape(count, len(OFFSETS)):
                yield frames[selection]
            start += count

    def _prompt(self, row, frame, draw):
        if self.split != "train" or draw < 0:
            return row["prompt"]
        # This key follows the release prompt-bank sampling convention. The
        # global draw counter advances across epochs, workers, and restarts.
        key = ["v16-language-v1", self.seed, 0, row["episode_uid"], frame, draw, "train"]
        digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
        if int.from_bytes(digest[:8], "big") / 2**64 < self.canonical_probability:
            return row["prompt"]
        choices = self.train_prompts[(row["source_task"], row["prompt"])]
        return choices[int.from_bytes(digest[8:16], "big") % len(choices)]

    def __getitem__(self, key):
        index, draw = (key, 0) if isinstance(key, (int, np.integer)) else key
        row, frame = self._window(int(index))
        start = row["numeric_offset"] + frame
        valid = min(HORIZON, row["frames"] - frame)
        commands = np.array(self.action[start:start + valid])
        if valid < HORIZON:
            commands = np.pad(commands, ((0, HORIZON - valid), (0, 0)), mode="edge")
        state, action = encode_window(self.state[start], commands, row["camera_cv_from_world"])
        sample = {
            "state": torch.from_numpy(normalize(state, self.mask, self.norm["state"])),
            "action": torch.from_numpy(normalize(action, self.mask, self.norm["action"])),
            "state_dim_mask": torch.from_numpy(self.mask.copy()),
            "action_dim_mask": torch.from_numpy(self.mask.copy()),
            "prompt": self._prompt(row, frame, int(draw)),
            "episode_index": row["episode_index"],
            "frame_index": frame,
            "valid_steps": valid,
            "full_video": frame + OFFSETS[-1] < row["frames"],
        }
        if self.decode:
            sample["images"] = self.video_clip(index)
            sample["ref_images"] = sample["images"][:1]
        return sample
