"""Prepare HandsOn world-palm EEF52 data for GWP06 training."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from world_action_model.transforms.norm_contract94 import DIM

from .codec import CONTRACT, camera_cv_from_world, encode_stat_pairs, valid_mask
from .dataset import CAMERAS, HORIZON, read_json


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _relative(path):
    path = PurePosixPath(path)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a dataset-relative path, got {path}")
    return path


def _camera_pose(meta):
    """Use the renderer's recorded static head-camera pose for this episode."""
    if meta["embodiment"] != {"arm": "rokae", "hand": "wuji1"}:
        raise ValueError("Camera/attachment transform requires the ROKAE and Wuji1 embodiment")
    rnd = meta["camera_randomization"]
    if rnd["status"] != "complete" or rnd["coordinate_convention"] != "OpenGL camera local: +X right, +Y up, -Z forward":
        raise ValueError("Missing calibrated OpenGL-camera metadata")
    head = rnd["cameras"]["main"]
    if head["sensor"] != "head_camera" or head["setter_calls"] != 1:
        raise ValueError("A single static head-camera calibration is required per episode")
    pose = head["initial_pose"]
    position, quaternion = np.asarray(pose["applied_position_m"]), np.asarray(pose["applied_quaternion_wxyz"])
    if position.shape != (1, 3) or quaternion.shape != (1, 4):
        raise ValueError("Expected a single recorded camera pose")
    return camera_cv_from_world(position[0], quaternion[0]).tolist()


def _add_cameras(root, rows):
    members = {}
    for row in rows:
        key = str(_relative(row["render_metadata_path"]).relative_to("provenance"))
        if key in members:
            raise ValueError(f"Duplicate camera metadata path {key}")
        members[key] = row
    with tarfile.open(root / "provenance/render_metadata.tar", "r|*") as archive:
        for member in archive:
            row = members.pop(member.name, None)
            if row is None:
                continue
            if not member.isfile():
                raise ValueError(f"Expected metadata file {member.name}")
            with archive.extractfile(member) as stream:
                raw = stream.read()
            row["camera_cv_from_world"] = _camera_pose(json.loads(raw))
    if members:
        raise ValueError(f"Missing camera metadata for {len(members)} episodes")


def _write_split(root, out, split, rows):
    total = sum(r["frames"] for r in rows)
    arrays = {
        key: np.lib.format.open_memmap(out / f"{split}_{key}52.npy", "w+", np.float32, (total, 52))
        for key in ("state", "action")
    }
    index, offset = [], 0
    for row in rows:
        path = root / _relative(row["data_path"])
        table = pq.read_table(path, columns=["observation.state", "action", "frame_index", "timestamp"])
        n = row["frames"]
        if (not np.array_equal(np.asarray(table["frame_index"]).reshape(-1), np.arange(n))
                or not np.allclose(np.asarray(table["timestamp"]).reshape(-1), np.arange(n) / 30, atol=2e-5)):
            raise ValueError(f"Unexpected frame/timestamp alignment: {path}")
        for column, name in (("observation.state", "state"), ("action", "action")):
            values = np.asarray(table[column].to_pylist(), dtype=np.float32)
            if values.shape != (n, 52) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {column} shape or nonfinite values in {path}")
            arrays[name][offset:offset + n] = values
        record = {k: row[k] for k in ("episode_uid", "episode_index", "source_task", "prompt", "frames", "camera_cv_from_world")}
        record["video_paths"] = {c: str(_relative(row["video_paths"][c])) for c in CAMERAS}
        record.update(numeric_offset=offset, windows=max(1, n - HORIZON))
        index.append(record)
        offset += n
    for array in arrays.values():
        array.flush()
    _write_json(out / f"{split}_index.json", index)
    return index


def _train_statistics(out, rows, samples):
    rng = np.random.default_rng(42)
    state = np.load(out / "train_state52.npy", mmap_mode="r")
    action = np.load(out / "train_action52.npy", mmap_mode="r")
    ends = np.cumsum([r["windows"] for r in rows])
    draws = rng.integers(ends[-1], size=samples)
    episode = np.searchsorted(ends, draws, side="right")
    anchor = np.array([r["numeric_offset"] for r in rows])[episode] + draws - np.r_[0, ends[:-1]][episode]
    horizon = np.minimum(HORIZON, np.array([r["frames"] for r in rows])[episode])
    target = anchor + rng.integers(horizon)
    cameras = np.array([r["camera_cv_from_world"] for r in rows])
    states, actions = np.empty((samples, DIM), np.float32), np.empty((samples, DIM), np.float32)
    for start in range(0, samples, 16384):
        sl = slice(start, start + 16384)
        states[sl], actions[sl] = encode_stat_pairs(state[anchor[sl]], action[target[sl]], cameras[episode[sl]])
    result = dict(contract=CONTRACT, method="uniform_window_real_horizon_both_hands", samples=samples,
                  seed=42, statistics_split="train", clip=[-1, 1])
    for name, values in (("state", states), ("action", actions)):
        low, high = np.quantile(values, [.01, .99], axis=0)
        result[name] = dict(q01=low.tolist(), q99=high.tolist(), dim_mask=valid_mask().tolist())
    _write_json(out / "normalization.json", result)


def prepare(data_root, output, *, norm_samples=500_000):
    """Publish a complete numeric cache. A failed preparation leaves no partial output."""
    root, output = Path(data_root).resolve(), Path(output).resolve()
    if norm_samples < 1:
        raise ValueError("norm_samples must be positive")
    if output.exists():
        raise FileExistsError(f"Prepared output exists: {output}")
    splits = read_json(root / "meta/splits.json")
    info = read_json(root / "meta/info.json")
    if info["fps"] != 30 or info["handson_policy_schema"]["schema_id"] != "handson.policy.world_palm_command_eef52.v1":
        raise ValueError("Expected HandsOn world-palm EEF52 data at 30 Hz")
    with (root / "source_manifest.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    ids = {r["episode_index"] for r in rows}
    if len(ids) != len(rows) or len({r["episode_uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate episode index or UID")
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation")}
    for split, selected in by_split.items():
        if not selected or set(splits[split]) != {r["episode_index"] for r in selected}:
            raise ValueError(f"Manifest differs from official {split} split")
    if sum(map(len, by_split.values())) != len(rows):
        raise ValueError("Unsupported split in the manifest")
    sessions = [{r["collection_session_id"] for r in selected} for selected in by_split.values()]
    if sessions[0] & sessions[1]:
        raise ValueError("Overlapping train and validation sessions")
    for r in rows:
        if r["frames"] < 1 or r["representation"] != "world_palm_command_eef52_v1" or r["next_actual_state_used_as_target"]:
            raise ValueError(f"Invalid command labels for {r['episode_uid']}")
    _add_cameras(root, rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".handson-", dir=output.parent) as scratch:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        summary = {}
        for split, selected in by_split.items():
            index = _write_split(root, stage, split, selected)
            summary[split] = dict(episodes=len(index), frames=sum(r["frames"] for r in index),
                                  windows=sum(r["windows"] for r in index))
            if split == "train":
                _train_statistics(stage, index, norm_samples)
        shutil.copyfile(root / "language/prompt_paraphrases.json", stage / "prompt_paraphrases.json")
        digest = hashlib.sha256((stage / "normalization.json").read_bytes()).hexdigest()
        _write_json(stage / "READY.json", {
            "root": os.path.relpath(root, output),
            "summary": summary,
            "normalization_sha256": digest,
            "contract": CONTRACT,
        })
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--norm-samples", type=int, default=500_000)
    args = parser.parse_args()
    prepare(args.data_root, args.output, norm_samples=args.norm_samples)


if __name__ == "__main__":
    main()
