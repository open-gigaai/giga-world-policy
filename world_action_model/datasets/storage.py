"""Local dataset paths, manifest identities and sample integrity checks."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import threading


def local_directory(value):
    value = os.fspath(value)
    if "://" in value:
        raise ValueError("Dataset source must be a local directory")
    return Path(value).expanduser().resolve()


def _key(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Sample paths must be nonempty relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("Sample paths must not contain absolute paths or traversal")
    if any(ord(c) < 32 for c in value):
        raise ValueError("Sample paths must not contain control characters")
    return value


def _member(root, key):
    path = root / _key(key)
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("Sample path escapes its dataset directory")
    return path


def _inventory(objects):
    result = {}
    for key, entry in (objects or {}).items():
        key = _key(key)
        if not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] < 0:
            raise ValueError("Each sample requires a nonnegative integer size")
        md5 = entry.get("md5")
        if not isinstance(md5, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", md5):
            raise ValueError("Each sample requires a full-file MD5 checksum")
        result[key] = {"size": entry["size"], "md5": md5.lower()}
    return result


def read_manifest(source, key="manifest.json", *, expected_sha256=None,
                  max_bytes=256 << 20):
    """Read a local manifest and verify its optional SHA256 identity."""
    if expected_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a SHA256 hex digest")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    path = _member(local_directory(source), key)
    if path.stat().st_size > max_bytes:
        raise ValueError("Data manifest exceeds the configured size limit")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Data manifest changed or does not match the requested SHA256")
    manifest = json.loads(payload)
    if not isinstance(manifest, dict):
        raise ValueError("Data manifest must be a JSON object")
    return manifest, digest


class LocalFiles:
    """Resolve local samples, verifying checksums when file identity changes."""

    def __init__(self, source, *, objects=None):
        self.root = local_directory(source)
        self.objects = _inventory(objects)
        self._verified = {}
        self._mutex = threading.Lock()
        self._closed = False

    @staticmethod
    def _fingerprint(s):
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_mode)

    def _verify(self, path, key):
        try:
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode):
                return False
            fingerprint = self._fingerprint(before)
            with self._mutex:
                if self._verified.get(key) == fingerprint:
                    return True
            expected = self.objects.get(key)
            if expected is None:
                return True
            digest = hashlib.md5()
            with path.open("rb") as handle:
                start = os.fstat(handle.fileno())
                if not stat.S_ISREG(start.st_mode) or start.st_size != expected["size"]:
                    return False
                for chunk in iter(lambda: handle.read(4 << 20), b""):
                    digest.update(chunk)
                end = os.fstat(handle.fileno())
            if (self._fingerprint(start) != self._fingerprint(end)
                    or self._fingerprint(end) != self._fingerprint(path.lstat())):
                return False
            if digest.hexdigest() != expected["md5"]:
                return False
            with self._mutex:
                self._verified[key] = self._fingerprint(end)
            return True
        except (FileNotFoundError, OSError):
            return False

    def resolve(self, key):
        if self._closed:
            raise RuntimeError("Dataset files are closed")
        key = _key(key)
        if self.objects and key not in self.objects:
            raise KeyError("Sample is not in the data inventory")
        path = _member(self.root, key)
        if not self._verify(path, key):
            raise IOError(f"Local sample is missing or does not match its manifest: {key}")
        return path

    def close(self):
        self._closed = True
        self._verified.clear()
