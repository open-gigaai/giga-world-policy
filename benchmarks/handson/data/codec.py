"""HandsOn world-palm EEF52 to head-camera attachment poses and GWP06 action slots."""

import numpy as np
from scipy.spatial.transform import Rotation

from world_action_model.transforms.norm_contract94 import DIM, LAYOUT
from world_action_model.transforms.action_contract94 import RELATIVE_CONTRACT

HAND_IDS = (1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
SIDES = ("right", "left")  # The two 26-D blocks in the raw EEF52 vector.
SLOTS = {
    side: (slice(*LAYOUT[f"{side}_xyz"]), slice(*LAYOUT[f"{side}_rot6d"]),
           np.array(HAND_IDS) + (LAYOUT[f"{side}_hand"][0] - 1))
    for side in ("left", "right")
}
CONTRACT = {
    "version": "handson-head-cv-attachment-gwp94-v1",
    "relative": dict(RELATIVE_CONTRACT),
    "source_order": list(SIDES),
    "hand_ids": list(HAND_IDS),
    "pose_frame": "head_camera_opencv_optical",
    "source_pose_frame": "simulation_world_palm",
    "eef_frame": "attachment_left_right",
    "camera_axes": "x_right_y_down_z_forward",
    "camera_reference": "window_start_camera",
    "camera_motion": "static_per_episode_verified_from_render_metadata",
    "palm_to_attachment_rz_rad": {"right": float(np.pi / 2), "left": float(-np.pi / 2)},
    "action_offsets": list(range(32)),
    "image_offsets": [0, 8, 16, 24, 32],
}

PALM_TO_ATTACHMENT = {
    side: Rotation.from_euler("z", angle).as_matrix()
    for side, angle in CONTRACT["palm_to_attachment_rz_rad"].items()
}


def valid_mask():
    """Supervise both measured hands, including the resting hand in single-hand tasks."""
    mask = np.zeros(DIM, dtype=bool)
    for xyz, rot, fingers in SLOTS.values():
        mask[xyz] = mask[rot] = mask[fingers] = True
    return mask


def camera_cv_from_world(position, quaternion_wxyz):
    p = np.asarray(position, np.float64)
    q = np.asarray(quaternion_wxyz, np.float64)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
        raise ValueError("Expected one finite camera world position and wxyz quaternion")
    if abs(np.linalg.norm(q) - 1) > 1e-4:
        raise ValueError("Invalid camera quaternion")
    transform = np.eye(4)
    transform[:3, :3] = np.diag([1., -1., -1.]) @ Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix().T
    transform[:3, 3] = -transform[:3, :3] @ p
    return transform


def check_camera(transform):
    t = np.asarray(transform, dtype=np.float64)
    if t.shape[-2:] != (4, 4) or not np.isfinite(t).all():
        raise ValueError("Expected finite camera-from-world transforms (...,4,4)")
    r = t[..., :3, :3]
    if not (np.allclose(t[..., 3, :], [0, 0, 0, 1], atol=1e-7)
            and np.allclose(r @ r.swapaxes(-1, -2), np.eye(3), atol=1e-6)
            and np.allclose(np.linalg.det(r), 1, atol=1e-6)):
        raise ValueError("Camera-from-world must be a proper rigid transform")


def in_camera(values, camera):
    """Change wrist position and orientation. Preserve all finger joint angles."""
    x = np.asarray(values, np.float64)
    if x.ndim != 2 or x.shape[1] != 52 or not np.isfinite(x).all():
        raise ValueError("Expected a finite (N, 52) array of EEF values")
    camera = np.asarray(camera, dtype=np.float64)
    rotation, translation = camera[..., :3, :3], camera[..., :3, 3]
    out = x.copy()
    for i, side in enumerate(SIDES):
        start = i * 26
        rot = slice(start + 3, start + 6)
        pos = slice(start, start + 3)
        out[:, pos] = (rotation @ x[:, pos, None])[..., 0] + translation
        wrist = Rotation.from_rotvec(x[:, rot]).as_matrix()
        out[:, rot] = Rotation.from_matrix(rotation @ wrist @ PALM_TO_ATTACHMENT[side]).as_rotvec()
    return out.astype(np.float32)


def rotation6(matrix):
    return matrix[..., :, :2].swapaxes(-1, -2).reshape(-1, 6)


def _rotation_matrix(cols):
    first = cols[:, :3] / np.linalg.norm(cols[:, :3], axis=-1, keepdims=True)
    second = cols[:, 3:] - (first * cols[:, 3:]).sum(axis=-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def absolute94(values):
    out = np.zeros((len(values), DIM), dtype=np.float32)
    for i, side in enumerate(SIDES):
        block = values[:, 26 * i:26 * (i + 1)]
        pos, rot, fingers = SLOTS[side]
        out[:, pos] = block[:, :3]
        out[:, rot] = rotation6(Rotation.from_rotvec(block[:, 3:6]).as_matrix())
        out[:, fingers] = block[:, 6:]
    return out


def encode_window(anchor, commands, camera):
    """Map one observation and its command horizon to canonical GWP states and actions."""
    state = absolute94(in_camera(np.asarray(anchor)[None], camera))
    action = absolute94(in_camera(commands, camera))
    for pos, rot, _ in SLOTS.values():
        action[:, pos] -= state[:, pos]
        current = _rotation_matrix(state[:, rot])
        targets = _rotation_matrix(action[:, rot])
        action[:, rot] = rotation6(current.swapaxes(-1, -2) @ targets)
    return state, action


def encode_stat_pairs(anchors, commands, cameras):
    """Independent window/offset pairs for the training quantile estimator."""
    state = in_camera(anchors, cameras)
    target = in_camera(commands, cameras)
    action = absolute94(target)
    for i, side in enumerate(SIDES):
        pos, rot, _ = SLOTS[side]
        start = i * 26
        orientation = slice(start + 3, start + 6)
        action[:, pos] -= state[:, start:start + 3]
        current = Rotation.from_rotvec(state[:, orientation]).as_matrix()
        goal = Rotation.from_rotvec(target[:, orientation]).as_matrix()
        action[:, rot] = rotation6(current.swapaxes(-1, -2) @ goal)
    return absolute94(state), action


def normalize(values, mask, stats):
    lo, hi = (np.asarray(stats[k], np.float32) for k in ("q01", "q99"))
    if lo.shape != (DIM,) or hi.shape != (DIM,) or not np.isfinite([lo, hi]).all() or (hi < lo).any():
        raise ValueError("Invalid normalization quantiles")
    span = hi - lo
    varying = span > 1e-6
    out = np.clip(2 * (values - lo) / np.where(varying, span, 1.) - 1, -1, 1)
    out[..., ~(mask & varying)] = 0
    return out.astype(np.float32)
