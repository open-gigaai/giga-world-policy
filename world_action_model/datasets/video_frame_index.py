"""Bounded, reusable frame indices built from the decoder's actual output.

Indices use decoded ordinal -> exact PTS, including VFR and nonzero origins.
The initial pass decodes without retaining image pixels. Subsequent requests
seek to an audited keyframe, then verify each returned ordinal against the index.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import av
from filelock import FileLock
import numpy as np


class VideoFrameIndex:
    VERSION = 1

    def __init__(self, cache_dir=None, memory_cache_size=32):
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache_size = max(1, int(memory_cache_size))
        self.indices = OrderedDict()
        self.last_report = {}

    @staticmethod
    def _identity(path):
        resolved = Path(path).resolve(strict=True)
        st = resolved.stat()
        identity = dict(version=VideoFrameIndex.VERSION, path=str(resolved),
                        size=st.st_size, mtime_ns=st.st_mtime_ns)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return identity, key

    @staticmethod
    def _scan(path, wanted):
        pts, keys, found = [], [], {}
        usable = True
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            time_base = str(stream.time_base)
            for ordinal, frame in enumerate(container.decode(stream)):
                value = frame.pts
                if value is None or (pts and value <= pts[-1]):
                    usable = False
                pts.append(0 if value is None else int(value))
                if frame.key_frame:
                    keys.append(ordinal)
                if ordinal in wanted:
                    found[ordinal] = frame.to_ndarray(format="rgb24")
        usable = bool(usable and pts and keys and keys[0] == 0)
        index = dict(usable=usable, time_base=time_base,
                     pts=np.asarray(pts, dtype=np.int64),
                     keyframes=np.asarray(keys, dtype=np.int64))
        return index, found

    @staticmethod
    def _load(path, identity):
        try:
            with np.load(path, allow_pickle=False) as data:
                header = json.loads(str(data["header"]))
                pts, keys = data["pts"], data["keyframes"]
            if header["identity"] != identity:
                return None
            if (pts.dtype != np.int64 or keys.dtype != np.int64
                    or pts.ndim != 1 or keys.ndim != 1):
                return None
            usable = bool(header["usable"])
            if usable and (not len(pts) or not len(keys) or keys[0] != 0
                           or np.any(pts[1:] <= pts[:-1])
                           or np.any(keys[1:] <= keys[:-1])
                           or keys[-1] >= len(pts)):
                return None
            return dict(usable=usable, time_base=header["time_base"],
                        pts=pts, keyframes=keys)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    @staticmethod
    def _save(path, identity, index):
        header = dict(identity=identity, usable=index["usable"],
                      time_base=index["time_base"])
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(handle, header=json.dumps(header, sort_keys=True),
                                    pts=index["pts"], keyframes=index["keyframes"])
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _remember(self, key, index):
        self.indices[key] = index
        self.indices.move_to_end(key)
        while len(self.indices) > self.memory_cache_size:
            self.indices.popitem(last=False)

    @staticmethod
    def _seek(path, wanted, index):
        pts, keys = index["pts"], index["keyframes"]
        if not index["usable"] or min(wanted) < 0 or max(wanted) >= len(pts):
            return None, 0
        key_position = bisect_right(keys, min(wanted)) - 1
        if key_position < 0:
            return None, 0
        key_ordinal = int(keys[key_position])
        found, previous, decoded = {}, None, 0
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if str(stream.time_base) != index["time_base"]:
                return None, decoded
            try:
                container.seek(int(pts[key_ordinal]), stream=stream,
                               backward=True, any_frame=False)
            except (av.error.FFmpegError, ValueError):
                return None, decoded
            for frame in container.decode(stream):
                decoded += 1
                if frame.pts is None:
                    return None, decoded
                ordinal = bisect_left(pts, frame.pts)
                if (ordinal >= len(pts) or pts[ordinal] != frame.pts
                        or (previous is not None and ordinal != previous + 1)):
                    return None, decoded
                previous = ordinal
                if ordinal in wanted:
                    found[ordinal] = frame.to_ndarray(format="rgb24")
                if len(found) == len(wanted):
                    return found, decoded
                if ordinal > max(wanted):
                    return None, decoded
        return None, decoded

    def read(self, path, wanted):
        """Return exact RGB frames, or None for the reader's sequential fallback."""
        wanted = set(int(x) for x in wanted)
        if not wanted:
            return {}
        identity, key = self._identity(path)
        index = self.indices.get(key)
        built, found = False, None
        if index is None and self.cache_dir is not None:
            # Locks are released if a loader exits; publication uses atomic rename.
            folder = self.cache_dir / key[:2]
            folder.mkdir(exist_ok=True)
            filename = folder / (key + ".npz")
            index = self._load(filename, identity) if filename.exists() else None
            if index is None:
                with FileLock(str(filename) + ".lock", timeout=1800):
                    index = self._load(filename, identity) if filename.exists() else None
                    if index is None:
                        index, found = self._scan(path, wanted)
                        if self._identity(path)[0] != identity:
                            raise RuntimeError(f"Video changed while building its frame index: {path}")
                        self._save(filename, identity, index)
                        built = True
        elif index is None:
            index, found = self._scan(path, wanted)
            if self._identity(path)[0] != identity:
                raise RuntimeError(f"Video changed while building its frame index: {path}")
            built = True
        self._remember(key, index)
        if built:
            self.last_report = dict(mode="index_build", decoded_frames=len(index["pts"]),
                                    requested_frames=len(wanted), index_usable=index["usable"])
            return found
        try:
            found, decoded = self._seek(path, wanted, index)
        except av.error.FFmpegError:
            found, decoded = None, 0
        self.last_report = dict(mode="indexed_seek" if found is not None else "sequential_fallback",
                                decoded_frames=decoded, requested_frames=len(wanted),
                                index_usable=index["usable"])
        return found
