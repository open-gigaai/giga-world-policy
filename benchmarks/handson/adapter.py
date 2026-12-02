"""HandsOn observations and world-palm commands for the public evaluator."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .data.codec import (
    CONTRACT, DIM, PALM_TO_ATTACHMENT, SIDES, SLOTS, absolute94, check_camera,
    in_camera, normalize, valid_mask,
)
from .data.dataset import mosaic

VIEWS = (("base", "front", 854), ("wrist_left", "wrist_left", 848),
         ("wrist_right", "wrist_right", 848))


def nominal_camera():
    """World-to-head optical transform for the public nominal camera pose."""
    world_from_gl = json.loads(Path(__file__).with_name("head_camera.json").read_text())
    return np.diag([1., -1., -1., 1.]) @ np.linalg.inv(world_from_gl)


def _rotation_matrix(columns):
    first, second = columns[:, :3].astype(np.float64), columns[:, 3:].astype(np.float64)
    length = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError("Degenerate first rotation column")
    first /= length
    second -= (first * second).sum(-1, keepdims=True) * first
    length = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError("Degenerate second rotation column")
    second /= length
    return np.stack((first, second, np.cross(first, second)), axis=-1)


class HandsOnAdapter:
    """Encode measured EEF52 and decode targets anchored at that same observation."""

    def __init__(self, normalization, camera=None):
        self.norm = (json.loads(Path(normalization).read_text())
                     if isinstance(normalization, (str, Path)) else deepcopy(normalization))
        if self.norm.get("contract") != CONTRACT:
            raise ValueError("Incompatible HandsOn normalization contract")
        for kind in ("state", "action"):
            low, high = (np.asarray(self.norm[kind][key]) for key in ("q01", "q99"))
            if (low.shape != (DIM,) or high.shape != (DIM,)
                    or not np.isfinite([low, high]).all() or (high < low).any()):
                raise ValueError(f"Invalid HandsOn {kind} normalization quantiles")
        self.camera = np.asarray(nominal_camera() if camera is None else camera, np.float64).copy()
        if self.camera.shape != (4, 4):
            raise ValueError("Expected one camera-from-world transform [4,4]")
        check_camera(self.camera)
        self.mask = valid_mask()

    def encode(self, packet):
        """Return model inputs and a copy of the measured world-palm anchor."""
        if set(packet) != {"state", "base", "wrist_left", "wrist_right", "prompt"}:
            raise ValueError("Expected measured state, three RGB views and the public instruction")
        world = packet["state"]
        if (not isinstance(world, np.ndarray) or world.shape != (52,)
                or world.dtype != np.float32 or not np.isfinite(world).all()):
            raise ValueError("Expected a finite float32 measured EEF52 state")
        if not isinstance(packet["prompt"], str):
            raise ValueError("Expected a text instruction")
        views = {}
        for key, name, width in VIEWS:
            rgb = packet[key]
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (480, width, 3):
                raise ValueError(f"Invalid public RGB image: {key}")
            views[name] = [rgb]
        anchor = absolute94(in_camera(world[None], self.camera))
        return {
            "image": mosaic(views)[0].numpy(),
            "state": normalize(anchor, self.mask, self.norm["state"]),
            "action_mask": self.mask.copy(),
            "prompt": packet["prompt"],
        }, world.copy()

    def decode(self, prediction, world_state):
        """Return all 32 world-palm EEF52 targets; execution selects its own horizon."""
        prediction = np.asarray(prediction, np.float32)
        if prediction.shape != (len(CONTRACT["action_offsets"]), DIM) or not np.isfinite(prediction).all():
            raise ValueError("Expected finite normalized actions [32,94]")
        world_state = np.asarray(world_state, np.float32)
        if world_state.shape != (52,) or not np.isfinite(world_state).all():
            raise ValueError("Expected one finite world-palm EEF52 anchor")
        low, high = (np.asarray(self.norm["action"][key]) for key in ("q01", "q99"))
        actions = ((prediction + 1) * 0.5 * (high - low) + low).astype(np.float32)
        anchor = in_camera(world_state[None], self.camera)[0]
        result = np.broadcast_to(anchor, (len(actions), 52)).copy()
        for i, side in enumerate(SIDES):
            xyz, rot, fingers = SLOTS[side]
            block = result[:, i * 26:(i + 1) * 26]
            block[:, :3] = anchor[i * 26:i * 26 + 3] + actions[:, xyz]
            current = Rotation.from_rotvec(anchor[i * 26 + 3:i * 26 + 6]).as_matrix()
            block[:, 3:6] = Rotation.from_matrix(current @ _rotation_matrix(actions[:, rot])).as_rotvec()
            block[:, 6:] = actions[:, fingers]
        # Preserve the float32 camera-space command boundary before the inverse transform.
        poses = result.astype(np.float64)
        basis, offset = self.camera[:3, :3], self.camera[:3, 3]
        for i, side in enumerate(SIDES):
            block = poses[:, i * 26:(i + 1) * 26]
            block[:, :3] = (basis.T @ (block[:, :3] - offset)[..., None])[..., 0]
            rotation = Rotation.from_rotvec(block[:, 3:6]).as_matrix()
            block[:, 3:6] = Rotation.from_matrix(basis.T @ rotation @ PALM_TO_ATTACHMENT[side].T).as_rotvec()
        commands = poses.astype(np.float32)
        if not np.isfinite(commands).all():
            raise ValueError("Invalid HandsOn action chunk")
        return commands
