"""Lazy reader for the repository's LeRobot v2.1 layout.

The v2.1 datasets in gwp06 use ``meta/episodes.jsonl`` and one parquet file
per episode. They are intentionally not routed through the v3 LeRobot reader,
which expects ``meta/episodes/*.parquet``.
"""

from __future__ import annotations

import json
import bisect
import copy
import gzip
import hashlib
import os
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from giga_datasets.datasets.base_dataset import BaseDataset
from giga_datasets.datasets.dataset import register_dataset


_METADATA_CACHE_VERSION = 6
# Camera roles are explicit. A stereo partner or a second head camera is not a
# wrist view; sources without wrist cameras use missing_view_policy="zeros".
_VIDEO_ALIASES = {
    "head_color": (
        "observation.images.head_color", "observation.images.cam_high",
        "observation.images.head_left", "observation.images.cam_stereo_left",
        "observation.images.top", "observation.images.color_0",
        "observation.images.ego_view", "observation.images.cam_left_high",
    ),
    "oak_a": (
        "observation.images.oak_a", "observation.images.cam_left_wrist",
        "observation.images.cam_wrist_left", "observation.images.left_wrist",
    ),
    "oak_b": (
        "observation.images.oak_b", "observation.images.cam_right_wrist",
        "observation.images.cam_wrist_right", "observation.images.right_wrist",
    ),
}


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@register_dataset
class LeRobotV21Dataset(BaseDataset):
    """Read one or more existing LeRobot v2.1 datasets lazily."""

    def __init__(
        self,
        data_path: str | None = None,
        data_paths: list[str] | None = None,
        manifest_path: str | None = None,
        max_datasets: int | None = None,
        action_offsets: list[int] | None = None,
        state_offsets: list[int] | None = None,
        image_offsets: list[int] | None = None,
        image_keys: list[str] | None = None,
        decode_video: bool = True,
        video_cache_size: int = 2,
        valid_only: bool = True,
        skip_non_v21: bool = True,
        missing_view_policy: str = "error",
        metadata_cache_path: str | None = None,
        metadata_cache_policy: str = "auto",
        metadata_scan_workers: int = 128,
        validate_episode_files: bool = True,
        ego_metadata_index_path: str | None = None,
        ego_metadata_index_sha256: str | None = None,
        ego_collection_path: str | None = None,
        video_decode_mode: str = "sequential",
        video_index_cache_path: str | None = None,
        video_index_memory_cache_size: int = 32,
        coalesce_batch_video_reads: bool = False,
        load_t5_embeddings: bool = False,
        t5_embedding_dirname: str = "t5_embedding",
        t5_embedding_cache_size: int = 16,
        **kwargs,
    ):
        super().__init__(data_path=data_path)
        if data_paths is not None and data_path is not None:
            raise ValueError("Set either data_path or data_paths, not both")
        candidates = list(data_paths or ([] if data_path is None else [data_path]))
        if manifest_path is not None:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                candidates.extend(line.strip() for line in handle if line.strip())
        if not candidates:
            raise ValueError("LeRobotV21Dataset requires data_path, data_paths, or manifest_path")

        self.action_offsets = tuple(int(x) for x in (action_offsets or list(range(1, 33))))
        self.state_offsets = tuple(int(x) for x in (state_offsets or [0]))
        self.image_offsets = tuple(int(x) for x in (image_offsets or list(range(0, 33, 4))))
        if not self.action_offsets or min(self.action_offsets) < 0:
            raise ValueError("action_offsets must be non-empty and non-negative")
        if not self.state_offsets or min(self.state_offsets) < 0:
            raise ValueError("state_offsets must be non-empty and non-negative")
        if not self.image_offsets or min(self.image_offsets) < 0:
            raise ValueError("image_offsets must be non-empty and non-negative")
        self.image_keys = list(image_keys or [])
        self.decode_video = bool(decode_video)
        self.video_cache_size = max(1, int(video_cache_size))
        self.load_t5_embeddings = bool(load_t5_embeddings)
        self.t5_embedding_dirname = str(t5_embedding_dirname)
        if (not self.t5_embedding_dirname or Path(self.t5_embedding_dirname).name != self.t5_embedding_dirname
                or self.t5_embedding_dirname in (".", "..")):
            raise ValueError("t5_embedding_dirname must be one directory name")
        self.t5_embedding_cache_size = max(1, int(t5_embedding_cache_size))
        self.valid_only = bool(valid_only)
        self.skip_non_v21 = bool(skip_non_v21)
        if missing_view_policy not in ("error", "zeros"):
            raise ValueError("missing_view_policy must be 'error' or 'zeros'")
        self.missing_view_policy = missing_view_policy
        if metadata_cache_policy not in ("auto", "build", "read"):
            raise ValueError("metadata_cache_policy must be 'auto', 'build', or 'read'")
        if metadata_cache_path is None and metadata_cache_policy != "auto":
            raise ValueError("metadata_cache_policy requires metadata_cache_path")
        if video_decode_mode not in ("sequential", "seek", "indexed"):
            raise ValueError("video_decode_mode must be sequential, seek, or indexed")
        self.video_decode_mode = video_decode_mode
        self.coalesce_batch_video_reads = bool(coalesce_batch_video_reads)
        self._video_index_decoder = None
        if video_decode_mode == "indexed":
            from .video_frame_index import VideoFrameIndex
            self._video_index_decoder = VideoFrameIndex(
                video_index_cache_path, video_index_memory_cache_size)
        self.metadata_scan_workers = max(1, int(metadata_scan_workers))
        self.validate_episode_files = bool(validate_episode_files)
        ego_arguments = (ego_metadata_index_path, ego_metadata_index_sha256, ego_collection_path)
        if any(value is not None for value in ego_arguments) and not all(value is not None for value in ego_arguments):
            raise ValueError("ego_metadata_index_path, ego_metadata_index_sha256, and ego_collection_path are required together")
        self.ego_metadata_index_path = None if ego_metadata_index_path is None else Path(ego_metadata_index_path).expanduser().absolute()
        self.ego_metadata_index_sha256 = ego_metadata_index_sha256
        self.ego_collection_path = None if ego_collection_path is None else Path(ego_collection_path).expanduser().absolute()
        if ego_metadata_index_sha256 is not None:
            digest = ego_metadata_index_sha256.lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("ego_metadata_index_sha256 must be a SHA256 hex digest")
            self.ego_metadata_index_sha256 = digest
        self._metas = []
        self._records = []
        self._window_cumulative = []
        self._window_total = 0
        self._episode_cache = OrderedDict()
        self._video_cache = OrderedDict()
        self._prefetched_video_frames = None
        self._t5_embedding_cache = OrderedDict()
        self.metadata_audit = dict(candidate_count=len(candidates), duplicate_count=0,
                                   skipped_versions={}, missing_views={}, datasets=0,
                                   indexed_datasets=0, zero_window_datasets=0, episodes=0, windows=0,
                                   episode_files_checked=self.validate_episode_files)
        self.metadata_cache_signature = self._metadata_signature(
            data_path, data_paths, manifest_path, max_datasets)
        self._compatible_metadata_cache_signatures = {self.metadata_cache_signature}
        legacy_image_offsets = tuple(range(0, 33, 4))
        if self.image_offsets != legacy_image_offsets and max(self.image_offsets) == max(legacy_image_offsets):
            self._compatible_metadata_cache_signatures.add(self._metadata_signature(
                data_path, data_paths, manifest_path, max_datasets,
                image_offsets=legacy_image_offsets))
        cache_path = None if metadata_cache_path is None else Path(metadata_cache_path).expanduser()
        loaded = False
        if cache_path is not None and metadata_cache_policy != "build":
            if cache_path.is_file():
                loaded = self._load_metadata_cache(cache_path)
                if not loaded and metadata_cache_policy == "read":
                    raise ValueError(f"metadata cache signature/version mismatch: {cache_path}; rebuild on node0")
            elif metadata_cache_policy == "read":
                raise FileNotFoundError(f"metadata cache is required: {cache_path}; prepare it on node0")
        if not loaded:
            self._load_candidates(candidates, max_datasets)
        if not self._metas:
            raise ValueError("No usable LeRobot v2.1 dataset found")
        if not self._records:
            raise ValueError("No complete windows found in the selected v2.1 datasets")
        if cache_path is not None and not loaded:
            self._write_metadata_cache(cache_path)
        self.metadata_cache_loaded = loaded
        print("[LeRobotV21Dataset] " + json.dumps(dict(
            stage="metadata_loaded" if loaded else "metadata_built",
            cache=None if cache_path is None else str(cache_path),
            signature=self.metadata_cache_signature, **self.metadata_audit)), flush=True)

    def _metadata_signature(self, data_path, data_paths, manifest_path, max_datasets,
                            image_offsets=None):
        """Content identity, not file timestamps; all ranks hash the same inputs.

        The cache snapshots metadata. Rebuild it after changing source metadata
        in place, even when the manifest itself has not changed.
        """
        manifest_digest = None
        if manifest_path is not None:
            digest = hashlib.sha256()
            with open(manifest_path, "rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            manifest_digest = digest.hexdigest()
        payload = dict(
            version=_METADATA_CACHE_VERSION,
            data_path=None if data_path is None else str(Path(data_path).expanduser().absolute()),
            data_paths=[str(Path(path).expanduser().absolute()) for path in (data_paths or [])],
            manifest_path=None if manifest_path is None else str(Path(manifest_path).expanduser().absolute()),
            manifest_sha256=manifest_digest,
            max_datasets=None if max_datasets in (None, 0) else int(max_datasets),
            action_offsets=self.action_offsets, state_offsets=self.state_offsets,
            image_offsets=tuple(self.image_offsets if image_offsets is None else image_offsets),
            valid_only=self.valid_only,
            skip_non_v21=self.skip_non_v21,
            validate_episode_files=self.validate_episode_files,
            ego_metadata_index_path=None if self.ego_metadata_index_path is None else str(self.ego_metadata_index_path),
            ego_metadata_index_sha256=self.ego_metadata_index_sha256,
            ego_collection_path=None if self.ego_collection_path is None else str(self.ego_collection_path),
        )
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _write_metadata_cache(self, cache_path):
        # Deduplicate large feature schemas on disk and while loading. Dataset
        # records and their episode/path dictionaries always remain independent.
        schemas, schema_ids, rows = [], {}, []
        for meta in self._metas:
            # _load_candidates already interns equal feature dictionaries.
            # Reuse that identity instead of serializing every 10KB schema
            # again for hundreds of thousands of source records.
            schema_identity = id(meta["feature_info"])
            schema_id = schema_ids.get(schema_identity)
            if schema_id is None:
                schema_id = len(schemas)
                schema_ids[schema_identity] = schema_id
                schemas.append(meta["feature_info"])
            path = meta["path"]
            info = {key: value for key, value in meta["info"].items() if key != "features"}
            rows.append([
                str(path), schema_id, info, meta["episodes"],
                {str(key): str(value.relative_to(path)) for key, value in meta["episode_files"].items()},
                meta.get("lazy_expected"),
                meta.get("task_lookup", {}),
            ])
        records = [[mi, ep, count, None if valid is None else str(valid.relative_to(self._metas[mi]["path"]))]
                   for mi, ep, count, valid in self._records]
        payload = dict(version=_METADATA_CACHE_VERSION, signature=self.metadata_cache_signature,
                       schemas=schemas, datasets=rows, records=records, audit=self.metadata_audit)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=cache_path.name + ".", suffix=".tmp", dir=cache_path.parent)
        os.close(fd)
        try:
            with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as handle:
                json.dump(payload, handle, separators=(",", ":"))
            os.replace(temporary, cache_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _load_metadata_cache(self, cache_path):
        with gzip.open(cache_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (payload.get("version") != _METADATA_CACHE_VERSION
                or payload.get("signature") not in self._compatible_metadata_cache_signatures):
            return False
        schemas = payload["schemas"]
        metas = []
        for root, schema_id, source_info, episodes, files, lazy_expected, task_lookup in payload["datasets"]:
            path = Path(root)
            features = schemas[schema_id]
            info = dict(source_info, features=features)
            metas.append(dict(path=path, info=info, episodes=episodes,
                              episode_files={int(key): path / value for key, value in files.items()},
                              feature_info=features,
                              robotype=info.get("robot_type", info.get("robotype", "unknown")),
                              fps=float(info.get("fps", 30.0)), lazy_expected=lazy_expected,
                              task_lookup={int(key): value for key, value in task_lookup.items()}))
        records, cumulative, total = [], [], 0
        for meta_index, episode_position, windows, valid in payload["records"]:
            if not (0 <= meta_index < len(metas) and 0 <= episode_position < len(metas[meta_index]["episodes"])):
                raise ValueError(f"invalid record in metadata cache: {cache_path}")
            if not isinstance(windows, int) or windows < 1:
                raise ValueError(f"invalid window count in metadata cache: {cache_path}")
            records.append((meta_index, episode_position, windows,
                            None if valid is None else metas[meta_index]["path"] / valid))
            total += windows
            cumulative.append(total)
        audit = payload["audit"]
        if audit["datasets"] != len(metas) or audit["windows"] != total:
            raise ValueError(f"inconsistent metadata cache audit: {cache_path}")
        self._metas, self._records = metas, records
        self._window_cumulative, self._window_total = cumulative, total
        self.metadata_audit = audit
        return True

    @classmethod
    def load(cls, data_or_config):
        config = dict(data_or_config)
        config.pop("_class_name", None)
        return cls(**config)

    @staticmethod
    def _load_info(path: Path):
        for candidate in (path / "meta" / "info.json", path / "meta" / "source_info.json"):
            try:
                return _read_json(candidate)
            except FileNotFoundError:
                pass
        raise FileNotFoundError(f"missing meta/info.json or meta/source_info.json: {path}")

    @staticmethod
    def _episode_file(path: Path, episode_index: int, info=None, validate=True) -> Path:
        info = info or {}
        chunks_size = int(info.get("chunks_size", 1000))
        if chunks_size < 1:
            raise ValueError(f"chunks_size must be positive: {path}")
        template = info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        preferred = path / template.format(episode_chunk=episode_index // chunks_size, episode_index=episode_index)
        if not validate:
            # Full inventories may contain tens of thousands of episodes in
            # one source. Defer network existence checks to the strict parquet
            # open in _read_episode; do not drop or shorten any source here.
            return preferred
        if preferred.is_file():
            return preferred
        matches = sorted((path / "data").glob(f"*/episode_{episode_index:06d}.parquet"))
        if len(matches) == 1:
            return matches[0]
        raise FileNotFoundError(f"missing parquet for episode {episode_index}: {path}")

    def _inspect_candidate(self, path):
        """Inspect without mutating the index, so failed sources cannot half-append."""
        info = self._load_info(path)
        version = str(info.get("codebase_version", ""))
        if version != "v2.1":
            if self.skip_non_v21:
                return dict(skipped_version=version)
            raise ValueError(f"expected v2.1, got {version!r}: {path}")
        # Once declared v2.1, malformed or missing metadata is an error even if
        # skip_non_v21=True. It must never silently remove a training source.
        episodes = _read_jsonl(path / "meta" / "episodes.jsonl")
        task_lookup = {}
        tasks_path = path / "meta" / "tasks.jsonl"
        if tasks_path.is_file():
            for row in _read_jsonl(tasks_path):
                task_index, task = row.get("task_index"), row.get("task")
                if (not isinstance(task_index, int) or isinstance(task_index, bool)
                        or task_index < 0 or task_index in task_lookup
                        or not isinstance(task, str) or not task.strip()):
                    raise ValueError(f"invalid or duplicate task entry: {tasks_path}")
                task_lookup[task_index] = task
        feature_info = info.get("features", {})
        if not isinstance(feature_info, dict):
            raise ValueError(f"invalid features metadata: {path}")
        episode_files = {}
        for episode in episodes:
            episode_index = int(episode["episode_index"])
            if episode_index in episode_files:
                raise ValueError(f"duplicate episode_index {episode_index}: {path}")
            episode_files[episode_index] = self._episode_file(path, episode_index, info, self.validate_episode_files)
        meta = dict(path=path, info=info, episodes=episodes, episode_files=episode_files,
                    feature_info=feature_info, task_lookup=task_lookup,
                    robotype=info.get("robot_type", info.get("robotype", "unknown")),
                    fps=float(info.get("fps", 30.0)))
        max_offset = max(max(self.action_offsets), max(self.state_offsets), max(self.image_offsets))
        valid_starts_path, valid_starts = None, None
        valid_path = path / "meta" / "valid_start_indices_h48.npy"
        if self.valid_only and len(episodes) == 1 and valid_path.is_file():
            valid_starts_path = valid_path
            valid_starts = np.load(valid_path, mmap_mode="r")
            if valid_starts.ndim != 1 or valid_starts.dtype.kind not in "iu":
                raise ValueError(f"invalid valid_start_indices_h48.npy: {path}")
        records = []
        for episode_position, episode in enumerate(episodes):
            length = int(episode.get("length", 0))
            if length < 0:
                raise ValueError(f"negative episode length: {path}")
            windows = max(0, length - max_offset)
            if valid_starts is not None:
                # The h48 file may only be used with windows whose requested
                # offsets fit; do not clip counts then read an invalid start.
                if valid_starts.size and (int(valid_starts.min()) < 0 or int(valid_starts.max()) >= windows):
                    raise ValueError(f"valid start exceeds episode/window horizon: {path}")
                windows = int(valid_starts.size)
            if windows:
                records.append((episode_position, windows, valid_starts_path))
        return dict(meta=meta, records=records)

    @staticmethod
    def _schema_digest(features):
        # Camera availability is checked separately against missing_view_policy.
        # Never relax numeric names/order/dtype/shape when reusing the index.
        schema = {name: feature for name, feature in features.items()
                  if not name.startswith("observation.images.")}
        return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @staticmethod
    def _video_schema(feature):
        # Frame rate is recording metadata; root fps is checked against each
        # index row. Preserve it in actual sample metadata after validation.
        if isinstance(feature.get("info"), dict):
            return dict(feature, info={key: value for key, value in feature["info"].items()
                                       if key != "video.fps"})
        return feature

    def _prepare_ego_index(self, candidates):
        """Reuse the metadata index without scanning every source.

        The index supplies counts, never labels or unchecked actual samples.
        Each source is hydrated and checked against this snapshot on first use.
        """
        if self.ego_metadata_index_path is None:
            return {}, None
        ego_paths = [path for path in candidates if path.parent == self.ego_collection_path]
        manifest_names = {path.name for path in ego_paths}
        rows, digest = {}, hashlib.sha256()
        with self.ego_metadata_index_path.open("rb") as handle:
            for line_number, line in enumerate(handle, 1):
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                name = row["name"]
                if (not isinstance(name, str) or not name or name in (".", "..")
                        or "/" in name or "\\" in name):
                    raise ValueError(f"invalid Ego index name at line {line_number}")
                if name in rows:
                    raise ValueError(f"duplicate Ego index name: {name}")
                frames, starts, fps = int(row["frames"]), int(row["h48_starts"]), float(row["fps"])
                if frames < 0 or starts < 0 or starts > frames or not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f"invalid Ego index counts/fps: {name}")
                rows[name] = dict(frames=frames, fps=fps, h48_starts=starts)
        if digest.hexdigest() != self.ego_metadata_index_sha256:
            raise ValueError(f"Ego metadata index SHA256 mismatch: {self.ego_metadata_index_path}")
        index_names = set(rows)
        if manifest_names != index_names:
            absent = sorted(index_names - manifest_names)
            unknown = sorted(manifest_names - index_names)
            raise ValueError("Ego index/manifest name-set mismatch: " + json.dumps(dict(
                index_count=len(index_names), manifest_count=len(manifest_names),
                missing_from_manifest=absent[:10], missing_from_index=unknown[:10])))
        if not ego_paths:
            raise ValueError("Ego metadata index requires a non-empty Ego collection in the manifest")
        max_offset = max(max(self.action_offsets), max(self.state_offsets), max(self.image_offsets))
        if self.valid_only and max_offset > 48:
            raise ValueError("Ego h48 index cannot serve offsets greater than 48; rebuild metadata without this index")
        template_path = ego_paths[0]
        template = self._inspect_candidate(template_path)
        if "meta" not in template:
            raise ValueError(f"Ego index template must be LeRobot v2.1: {template_path}")
        features_digest = self._schema_digest(template["meta"]["feature_info"])
        for row in rows.values():
            row["schema_sha256"] = features_digest
            row["index_sha256"] = self.ego_metadata_index_sha256
        self._validate_indexed_meta(template, rows[template_path.name], template["meta"]["feature_info"])
        print("[LeRobotV21Dataset] " + json.dumps(dict(
            stage="ego_index_verified", datasets=len(rows),
            sha256=self.ego_metadata_index_sha256, template=str(template_path))), flush=True)
        return rows, template["meta"]

    def _validate_indexed_meta(self, inspected, expected, template_features):
        meta = inspected["meta"]
        episodes = meta["episodes"]
        path = meta["path"]
        if len(episodes) != 1 or int(episodes[0]["episode_index"]) != 0:
            raise ValueError(f"Ego index requires one episode with episode_index=0: {path}")
        if int(episodes[0].get("length", 0)) != expected["frames"]:
            raise ValueError(f"stale Ego index frame count: {path}")
        if abs(meta["fps"] - expected["fps"]) > 1e-6:
            raise ValueError(f"stale Ego index fps: {path}")
        if self._schema_digest(meta["feature_info"]) != expected["schema_sha256"]:
            raise ValueError(f"Ego source schema differs from audited index template: {path}")
        template_videos = {name for name in template_features if name.startswith("observation.images.")}
        actual_videos = {name for name in meta["feature_info"] if name.startswith("observation.images.")}
        if actual_videos - template_videos:
            raise ValueError(f"Ego video schema differs from audited index template: {path}")
        if template_videos - actual_videos and self.missing_view_policy != "zeros":
            raise ValueError(f"Ego video views missing from audited index template: {path}")
        for name in actual_videos:
            if self._video_schema(meta["feature_info"][name]) != self._video_schema(template_features[name]):
                raise ValueError(f"Ego video schema differs from audited index template for {name}: {path}")
        if self.valid_only:
            valid_path = path / "meta" / "valid_start_indices_h48.npy"
            # Zero-count sources have no window records, but still require the
            # validity file in the source actually checked as the template.
            starts = np.load(valid_path, mmap_mode="r")
            if starts.size != expected["h48_starts"]:
                raise ValueError(f"stale Ego index h48 valid-start count: {path}")
            if sum(record[1] for record in inspected["records"]) != expected["h48_starts"]:
                raise ValueError(f"Ego index window count does not match actual source: {path}")

    def _indexed_ego_candidate(self, path, expected, template):
        max_offset = max(max(self.action_offsets), max(self.state_offsets), max(self.image_offsets))
        windows = expected["h48_starts"] if self.valid_only else max(0, expected["frames"] - max_offset)
        if windows > max(0, expected["frames"] - max_offset):
            raise ValueError(f"Ego index valid-start count exceeds available windows: {path}")
        # No task text is copied from the template. It comes from this source's
        # actual episodes.jsonl during _hydrate_meta before a sample is read.
        episode = dict(episode_index=0, length=expected["frames"])
        info = dict(template["info"], fps=expected["fps"])
        meta = dict(path=path, info=info, episodes=[episode], episode_files={},
                    feature_info=template["feature_info"], robotype=template["robotype"],
                    fps=expected["fps"], lazy_expected=expected)
        valid = path / "meta" / "valid_start_indices_h48.npy" if self.valid_only else None
        return dict(meta=meta, records=[] if windows == 0 else [(0, windows, valid)])

    def _hydrate_meta(self, meta_index):
        meta = self._metas[meta_index]
        expected = meta.get("lazy_expected")
        if expected is None:
            return
        inspected = self._inspect_candidate(meta["path"])
        if "meta" not in inspected:
            raise ValueError(f"indexed Ego source is no longer v2.1: {meta['path']}")
        self._validate_indexed_meta(inspected, expected, meta["feature_info"])
        # Replace only after every validation passes. Other sources and cache
        # schemas remain untouched, and labels always belong to this source.
        actual = inspected["meta"]
        # Intern checked static features, preserving the actual video metadata
        # rather than copying another recording's frame rate from the template.
        features = {name: feature if name.startswith("observation.images.") else meta["feature_info"][name]
                    for name, feature in actual["feature_info"].items()}
        actual["feature_info"] = features
        actual["info"]["features"] = features
        self._metas[meta_index] = actual

    def _load_candidates(self, candidates, max_datasets):
        seen, unique = set(), []
        limit = None if max_datasets in (None, 0) else int(max_datasets)
        if limit is not None and limit < 1:
            raise ValueError("max_datasets must be positive or zero/None for all datasets")
        for raw_path in candidates:
            # The discovery manifest already canonicalizes symlink targets.
            # Do not stat/resolve every network path again on the main thread.
            path = Path(os.path.normpath(os.path.abspath(os.path.expanduser(raw_path))))
            if str(path) in seen:
                self.metadata_audit["duplicate_count"] += 1
                continue
            seen.add(str(path))
            unique.append(path)
        ego_rows, ego_template = self._prepare_ego_index(unique)

        def inspect(path):
            if path.parent == self.ego_collection_path and path.name in ego_rows:
                return self._indexed_ego_candidate(path, ego_rows[path.name], ego_template)
            return self._inspect_candidate(path)

        schema_pool = {}
        stop = False
        # Bound the number of live futures/metadata objects for >240k shards.
        # Results are committed in manifest order regardless of I/O completion.
        with ThreadPoolExecutor(max_workers=self.metadata_scan_workers) as executor:
            for batch_start in range(0, len(unique), 512):
                paths = unique[batch_start:batch_start + 512]
                for position, (path, future) in enumerate(zip(paths, [executor.submit(inspect, path) for path in paths])):
                    try:
                        result = future.result()
                    except Exception as exc:
                        raise RuntimeError(f"LeRobot v2.1 metadata failed for {path}: {exc}") from exc
                    if "skipped_version" in result:
                        version = result["skipped_version"]
                        skips = self.metadata_audit["skipped_versions"]
                        skips[version] = skips.get(version, 0) + 1
                        continue
                    meta = result["meta"]
                    if meta.get("lazy_expected") is not None:
                        # All indexed skeletons already share the verified
                        # template; avoid serializing it another 244k times.
                        features = ego_template["feature_info"]
                    else:
                        schema_text = json.dumps(meta["feature_info"], sort_keys=True, separators=(",", ":"))
                        features = schema_pool.setdefault(schema_text, meta["feature_info"])
                    meta["feature_info"] = features
                    meta["info"]["features"] = features
                    meta_index = len(self._metas)
                    self._metas.append(meta)
                    for episode_position, windows, valid_path in result["records"]:
                        self._records.append((meta_index, episode_position, windows, valid_path))
                        self._window_total += windows
                        self._window_cumulative.append(self._window_total)
                    missing = [key for key, aliases in _VIDEO_ALIASES.items() if not any(alias in features for alias in aliases)]
                    missing_key = ",".join(missing) if missing else "none"
                    missing_views = self.metadata_audit["missing_views"]
                    missing_views[missing_key] = missing_views.get(missing_key, 0) + 1
                    self.metadata_audit["datasets"] += 1
                    self.metadata_audit["episodes"] += len(meta["episodes"])
                    if not result["records"]:
                        self.metadata_audit["zero_window_datasets"] += 1
                    if meta.get("lazy_expected") is not None:
                        self.metadata_audit["indexed_datasets"] += 1
                    if self.metadata_audit["datasets"] % 10000 == 0:
                        print("[LeRobotV21Dataset] " + json.dumps(dict(
                            stage="metadata_scan", inspected=batch_start + position + 1,
                            candidates=len(unique), datasets=len(self._metas), windows=self._window_total)), flush=True)
                    if limit is not None and len(self._metas) >= limit:
                        stop = True
                        break
                if stop:
                    break
        self.metadata_audit["windows"] = self._window_total

    def __len__(self):
        return self._window_total

    def episode_window_ranges(self):
        """Yield contiguous global window ranges without exposing metadata internals."""
        start = 0
        for _meta_index, _episode_position, windows, _valid_starts_path in self._records:
            yield start, int(windows)
            start += int(windows)
        if start != self._window_total:
            raise RuntimeError("episode window ranges do not match dataset length")

    @property
    def datasets(self):
        return tuple(meta["path"] for meta in self._metas)

    def _read_episode(self, meta_index, episode_position):
        self._hydrate_meta(meta_index)
        key = (meta_index, episode_position)
        if key in self._episode_cache:
            self._episode_cache.move_to_end(key)
            return self._episode_cache[key]
        meta = self._metas[meta_index]
        episode = meta["episodes"][episode_position]
        path = meta["episode_files"][int(episode["episode_index"])]
        schema = pq.read_schema(path)
        arrays = {}
        columns = [name for name in schema.names if not name.startswith("observation.images.")]
        table = pq.read_table(path, columns=columns)
        for name in table.column_names:
            try:
                values = table[name].to_pylist()
                array = np.asarray(values)
                if array.dtype.kind in "OUS":
                    if name == "task_index":
                        raise ValueError(f"task_index must contain integer frame labels: {path}")
                    continue
                arrays[name] = array
            except Exception:
                if name == "task_index":
                    raise
                continue
        item = (arrays, path)
        self._episode_cache[key] = item
        self._episode_cache.move_to_end(key)
        while len(self._episode_cache) > 2:
            self._episode_cache.popitem(last=False)
        return item

    def _resolve_video_key(self, meta_index, logical_key):
        meta = self._metas[meta_index]
        available = set(meta["feature_info"])
        candidates = _VIDEO_ALIASES.get(logical_key, (logical_key if logical_key.startswith("observation.images.") else f"observation.images.{logical_key}",))
        for candidate in candidates:
            if candidate in available:
                return candidate
        raise KeyError(f"no video alias for {logical_key} in {meta['path']}")

    def _read_video_offsets(self, meta_index, episode_position, key, wanted):
        meta = self._metas[meta_index]
        episode = meta["episodes"][episode_position]
        episode_index = int(episode["episode_index"])
        info = meta["info"]
        chunks_size = int(info.get("chunks_size", 1000))
        if chunks_size < 1:
            raise ValueError(f"chunks_size must be positive: {meta['path']}")
        template = info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        video_path = meta["path"] / template.format(
            episode_chunk=episode_index // chunks_size,
            episode_index=episode_index, video_key=key)
        if not video_path.is_file():
            raise FileNotFoundError(f"missing video {key}: {video_path}")
        wanted = set(int(x) for x in wanted)
        found = None
        if self.video_decode_mode == "indexed":
            found = self._video_index_decoder.read(video_path, wanted)
        if self.video_decode_mode == "seek":
            found = self._decode_video_seek(video_path, wanted)
        if found is None:
            found = self._decode_video_sequential(video_path, wanted)
        if len(found) != len(wanted):
            missing = sorted(wanted - set(found))
            raise IndexError(f"video {video_path} missing frame offsets {missing}")
        return found

    def _video_frames(self, meta_index, episode_position, key, offsets):
        cache_key = (meta_index, episode_position, key, tuple(offsets))
        if self._prefetched_video_frames is not None and cache_key in self._prefetched_video_frames:
            return self._prefetched_video_frames[cache_key].copy()
        if cache_key in self._video_cache:
            self._video_cache.move_to_end(cache_key)
            return self._video_cache[cache_key].copy()
        found = self._read_video_offsets(meta_index, episode_position, key, offsets)
        result = np.stack([found[int(offset)] for offset in offsets], axis=0)
        self._video_cache[cache_key] = result
        self._video_cache.move_to_end(cache_key)
        while len(self._video_cache) > self.video_cache_size:
            self._video_cache.popitem(last=False)
        return result.copy()

    def _locate_window(self, index):
        index = int(index)
        if index < 0:
            index += self._window_total
        if not 0 <= index < self._window_total:
            raise IndexError(index)
        record_position = bisect.bisect_right(self._window_cumulative, index)
        previous = 0 if record_position == 0 else self._window_cumulative[record_position - 1]
        meta_index, episode_position, _windows, valid_starts_path = self._records[record_position]
        self._hydrate_meta(meta_index)
        local = index - previous
        if valid_starts_path is None:
            start = local
        else:
            valid_starts = np.load(valid_starts_path, mmap_mode="r")
            start = int(valid_starts[local])
        return meta_index, episode_position, int(start)

    def _prefetch_batch_videos(self, indices):
        requests = {}
        for index in indices:
            meta_index, episode_position, start = self._locate_window(index)
            for logical_key in self.image_keys:
                try:
                    actual_key = self._resolve_video_key(meta_index, logical_key)
                except KeyError:
                    if self.missing_view_policy == "error":
                        raise
                    continue
                offsets = tuple(start + offset for offset in self.image_offsets)
                group = (meta_index, episode_position, actual_key)
                requests.setdefault(group, []).append(offsets)

        for (meta_index, episode_position, actual_key), offset_groups in requests.items():
            wanted = sorted({offset for offsets in offset_groups for offset in offsets})
            found = self._read_video_offsets(
                meta_index, episode_position, actual_key, wanted)
            for offsets in offset_groups:
                cache_key = (meta_index, episode_position, actual_key, offsets)
                if cache_key not in self._prefetched_video_frames:
                    self._prefetched_video_frames[cache_key] = np.stack(
                        [found[offset] for offset in offsets], axis=0)

    def __getitems__(self, indices):
        """Fetch a DataLoader micro batch while preserving scalar transforms."""
        indices = list(indices)
        if (not self.coalesce_batch_video_reads or not self.decode_video
                or not self.image_keys or len(indices) < 2):
            return [self[index] for index in indices]
        if self._prefetched_video_frames is not None:
            raise RuntimeError("nested batch video prefetch is not supported")
        self._prefetched_video_frames = {}
        try:
            self._prefetch_batch_videos(indices)
            # Keep transforms per sample so random augmentation semantics do
            # not change when DataLoader switches to batched fetching.
            return [self[index] for index in indices]
        finally:
            self._prefetched_video_frames = None

    @staticmethod
    def _decode_video_sequential(video_path, wanted):
        found = {}
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for index, frame in enumerate(container.decode(stream)):
                if index in wanted:
                    found[index] = frame.to_ndarray(format="rgb24")
                if len(found) == len(wanted):
                    break
        return found

    @staticmethod
    def _decode_video_seek(video_path, wanted):
        """Opt-in CFR PTS seek; fall back if timestamps cannot prove alignment.

        Timestamp indexing requires constant-rate source videos. Keep the
        sequential mode for sources whose frame timestamps are not audited.
        """
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate
            if not rate or rate != stream.base_rate or stream.time_base is None:
                return None
            first = next(container.decode(stream), None)
            if first is None or first.pts is None:
                return None
            origin = first.pts
            target_pts = origin + int(min(wanted) / rate / stream.time_base)
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            found, previous = {}, None
            for frame in container.decode(stream):
                if frame.pts is None:
                    return None
                exact_index = (frame.pts - origin) * stream.time_base * rate
                index = round(exact_index)
                if abs(exact_index - index) > 0.001 or (previous is not None and index != previous + 1):
                    return None
                previous = index
                if index in wanted:
                    found[index] = frame.to_ndarray(format="rgb24")
                if len(found) == len(wanted):
                    return found
                if index > max(wanted):
                    return None
        return None

    @staticmethod
    def _slice(array, indices):
        return np.asarray(array)[np.asarray(indices, dtype=np.int64)]

    @staticmethod
    def _extract_t5_embedding(value):
        if isinstance(value, dict):
            if "t5_embedding" in value:
                value = value["t5_embedding"]
            elif "prompt_embeds" in value:
                value = value["prompt_embeds"]
            elif isinstance(value.get("condition_dict"), dict):
                value = value["condition_dict"].get("prompt_embeds")
        if value is None:
            raise ValueError("T5 embedding file has no supported tensor")
        value = torch.as_tensor(value).detach().cpu()
        if (value.ndim != 2 or value.shape[1] != 4096 or value.shape[0] < 1
                or not torch.isfinite(value).all()):
            raise ValueError(f"invalid T5 embedding shape/content: {tuple(value.shape)}")
        return value

    def _load_t5_embedding(self, meta_index, episode_index, task):
        key = (int(meta_index), int(episode_index), task)
        if key in self._t5_embedding_cache:
            self._t5_embedding_cache.move_to_end(key)
            return self._t5_embedding_cache[key]
        root = self._metas[meta_index]["path"]
        path = root / self.t5_embedding_dirname / f"episode_{episode_index:06d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"missing precomputed T5 embedding: {path}")
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(value, dict):
                for field in ("instruction", "prompt"):
                    if field in value and value[field] != task:
                        raise ValueError(f"T5 embedding {field} differs from the selected task")
            embedding = self._extract_t5_embedding(value)
        except Exception as error:
            raise ValueError(f"failed to load precomputed T5 embedding {path}: {error}") from error
        self._t5_embedding_cache[key] = embedding
        self._t5_embedding_cache.move_to_end(key)
        while len(self._t5_embedding_cache) > self.t5_embedding_cache_size:
            self._t5_embedding_cache.popitem(last=False)
        return embedding

    @staticmethod
    def _resolve_task(meta, episode, arrays, start):
        task_values = episode.get("tasks", [])
        if isinstance(task_values, str):
            task_values = [task_values]
        if (not isinstance(task_values, list)
                or any(not isinstance(task, str) or not task.strip() for task in task_values)):
            raise ValueError(f"invalid episode tasks: {meta['path']}")
        indices = arrays.get("task_index")
        if indices is None:
            if len(set(task_values)) != 1:
                raise ValueError(f"task_index is required for an ambiguous episode task: {meta['path']}")
            return task_values[0]
        indices = np.asarray(indices)
        if indices.ndim == 2 and indices.shape[1] == 1:
            indices = indices[:, 0]
        if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                or len(indices) != int(episode["length"])):
            raise ValueError(f"invalid frame task_index column: {meta['path']}")
        task_index = int(indices[start])
        task_lookup = meta.get("task_lookup", {})
        if task_index not in task_lookup:
            raise ValueError(f"task_index {task_index} is missing from meta/tasks.jsonl: {meta['path']}")
        task = task_lookup[task_index]
        if task_values and task not in task_values:
            raise ValueError(f"frame task is absent from episode tasks: {meta['path']}")
        return task

    def _get_data(self, index):
        meta_index, episode_position, start = self._locate_window(index)
        meta = self._metas[meta_index]
        arrays, parquet_path = self._read_episode(meta_index, episode_position)
        action_indices = [start + offset for offset in self.action_offsets]
        state_indices = [start + offset for offset in self.state_offsets]
        action_fields, state_fields = {}, {}
        for name, array in arrays.items():
            if name == "action" or name.startswith("action") or name.startswith("source.commanded"):
                action_fields[name] = self._slice(array, action_indices)
            if (name == "observation.state" or name.startswith("observation.state")
                    or name.startswith("observation.joint")):
                state_fields[name] = self._slice(array, state_indices)
        if "action" not in action_fields:
            raise KeyError(f"missing action column in {parquet_path}")
        if "observation.state" not in state_fields:
            raise KeyError(f"missing observation.state column in {parquet_path}")
        episode = meta["episodes"][episode_position]
        task = self._resolve_task(meta, episode, arrays, start)
        dataset_info = copy.deepcopy(meta["info"])
        raw = dict(
            action=action_fields["action"].astype(np.float32, copy=False),
            observation_state=state_fields["observation.state"].astype(np.float32, copy=False),
            action_fields=action_fields,
            state_fields=state_fields,
            # Schemas are internally interned; never expose their mutable name
            # lists to transforms or callers that could edit another source.
            action_names=copy.deepcopy((meta["feature_info"].get("action", {}) or {}).get("names")),
            state_names=copy.deepcopy((meta["feature_info"].get("observation.state", {}) or {}).get("names")),
            action_field_names={name: copy.deepcopy((meta["feature_info"].get(name, {}) or {}).get("names")) for name in action_fields},
            state_field_names={name: copy.deepcopy((meta["feature_info"].get(name, {}) or {}).get("names")) for name in state_fields},
            dataset_info=dataset_info,
            feature_info=dataset_info["features"],
            robotype=meta["robotype"],
            task=task,
            data_path=str(meta["path"]),
            dataset_index=meta_index,
            episode_index=int(episode["episode_index"]),
            window_start=int(start),
            fps=meta["fps"],
        )
        if self.load_t5_embeddings:
            episode_tasks = episode.get("tasks", [])
            if isinstance(episode_tasks, str):
                episode_tasks = [episode_tasks]
            if (len(set(episode_tasks)) > 1
                    or ("task_index" in arrays and np.unique(arrays["task_index"]).size > 1)):
                raise ValueError("Episode-level T5 embeddings cannot represent multiple tasks; use online T5 encoding")
            raw["t5_embedding"] = self._load_t5_embedding(
                meta_index, int(episode["episode_index"]), task)
        if "valid_action" in arrays:
            raw["valid_action"] = self._slice(arrays["valid_action"], action_indices).astype(bool)
        if self.decode_video and self.image_keys:
            missing = []
            present = {}
            aliases = {}
            for logical_key in self.image_keys:
                try:
                    actual_key = self._resolve_video_key(meta_index, logical_key)
                except KeyError:
                    if self.missing_view_policy == "error":
                        raise
                    missing.append(logical_key)
                    continue
                present[logical_key] = self._video_frames(
                    meta_index,
                    episode_position,
                    actual_key,
                    [start + x for x in self.image_offsets],
                )
                aliases[logical_key] = actual_key
            if missing and not present:
                raise KeyError(f"no requested camera can supply a real reference for blank views: {meta['path']}")
            for logical_key in missing:
                present[logical_key] = np.zeros_like(next(iter(present.values())))
                aliases[logical_key] = None
            raw.update({f"observation.images.{key}": value for key, value in present.items()})
            raw["missing_views"] = tuple(missing)
            raw["view_sources"] = aliases
        return raw

    def close(self):
        self._episode_cache.clear()
        self._video_cache.clear()
        self._prefetched_video_frames = None
        self._t5_embedding_cache.clear()
        super().close()


__all__ = ["LeRobotV21Dataset"]
