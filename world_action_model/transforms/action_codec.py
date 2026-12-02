"""Physical relative-action decoding paired with the canonical94 training contract."""
from __future__ import annotations

import numpy as np

from world_action_model.transforms.action_contract94 import (
    ARM_SLOTS, RELATIVE_MODE, relative_action_stats, select_arm_representations,
)
from world_action_model.transforms.norm_contract94 import DIM, convert, normalize


def rotation_matrix(columns):
    """Project predicted rot6d columns onto SO(3); reject degenerate predictions."""
    columns = np.asarray(columns, np.float32)
    if columns.shape[-1] != 6 or not np.isfinite(columns).all():
        raise ValueError("Expected finite rot6d columns")
    a, b = columns[..., :3].copy(), columns[..., 3:].copy()
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError("Degenerate first rotation column")
    a /= length
    b -= (a * b).sum(-1, keepdims=True) * a
    length = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError("Degenerate second rotation column")
    b /= length
    return np.stack((a, b, np.cross(a, b)), axis=-1)


class RelativeActionCodec:
    """Reuse the same named mapping and quantiles as training, without future targets."""

    def __init__(self, registry, source_path, info):
        if registry.action_mode != RELATIVE_MODE or registry.projection_only:
            raise ValueError("RelativeActionCodec requires a relative-action norm registry")
        self.registry, self.source_path, self.info = registry, str(source_path), info
        self.source, self.robot = registry._robot(source_path)
        if self.robot is None:
            raise ValueError("Inference requires the source's own normalization statistics")
        self.mapping = registry.mapping(source_path, info)
        masks = {}
        for kind in ("state", "action"):
            masks[kind] = np.zeros(DIM, bool)
            for op in self.mapping["fields"][kind]:
                masks[kind][op["dst"]] = True
            masks[kind][registry.exclusion_slots.get((self.source, kind), [])] = False
        self.action_mask, self.state_mask, self.report = select_arm_representations(
            masks["action"], masks["state"])
        self.norm = registry.norms[self.robot]
        self.action_stats, _ = relative_action_stats(self.norm, self.report, registry.relative_norm_mode)

    def encode_state(self, fields):
        """Return normalized [1,94] and its physical observation anchor [1,94]."""
        arrays = {}
        for op in self.mapping["fields"]["state"]:
            key = op["key"]
            value = np.asarray(fields[key], np.float32)
            if value.ndim == 1:
                value = value[None]
            width = self.info["features"][key]["shape"][0]
            if value.shape != (1, width):
                raise ValueError(f"Expected one current state for {key}: [1,{width}]")
            arrays[key] = value
        state, _, valid = convert(arrays, self.mapping, "state")
        if not valid.all():
            raise ValueError("State has invalid physical values or rotation columns")
        state[:, ~self.state_mask] = 0
        return normalize(state, self.state_mask, self.norm["state"]), state

    def denormalize(self, prediction):
        prediction = np.asarray(prediction, np.float32)
        if prediction.shape != (32, DIM) or not np.isfinite(prediction).all():
            raise ValueError("Expected finite normalized actions [32,94]")
        low = np.asarray(self.action_stats["q01"], np.float32)
        high = np.asarray(self.action_stats["q99"], np.float32)
        span = high - low
        # Training maps constant dimensions to zero. Restore their physical constant.
        result = (prediction + 1) * 0.5 * span + low
        result[:, span <= 1e-6] = low[span <= 1e-6]
        result[:, ~self.action_mask] = 0
        return result

    def restore_absolute(self, relative_action, physical_state):
        """All horizon targets use the same observation anchor, never cumulative deltas."""
        result = np.asarray(relative_action, np.float32).copy()
        state = np.asarray(physical_state, np.float32)
        if (result.shape != (32, DIM) or state.shape != (1, DIM)
                or not np.isfinite(result).all() or not np.isfinite(state).all()):
            raise ValueError("Expected finite [32,94] action and [1,94] physical anchor")
        slots = self.report["linear_delta_slots"]
        result[:, slots] += state[:, slots]
        for side, _, _, rot in ARM_SLOTS:
            if self.report["arm_modes"][side] == "eef_delta":
                # Forward transform is R_state.T @ R_target.
                absolute = rotation_matrix(state[:, rot]) @ rotation_matrix(result[:, rot])
                result[:, rot] = absolute[..., :, :2].swapaxes(-1, -2).reshape(-1, 6)
        result[:, ~self.action_mask] = 0
        return result

    def decode(self, prediction, physical_state):
        return self.restore_absolute(self.denormalize(prediction), physical_state)
