"""Physical action semantics, applied before any canonical94 normalization."""
from __future__ import annotations

import numpy as np

from world_action_model.transforms.norm_contract94 import DIM, LAYOUT


RELATIVE_MODE = "relative_eef_or_joint"
RELATIVE_REPRESENTATION = "relative-eef-or-joint-v1"
RELATIVE_CONTRACT = {
    "version": RELATIVE_REPRESENTATION,
    "anchor": "window_start_state",
    "arm_selection": "per_side_eef_when_action_and_state_have_full_pose_else_named_joints",
    "translation": "target_minus_state_in_source_coordinate_frame",
    "rotation": "R_state_transpose_times_R_target_as_first_two_columns",
    "arm_joint": "target_minus_state_without_angle_wrapping",
    "hand_joint": "absolute",
    "other_slots": "absolute",
    "state": "absolute_selected_arm_representation",
}
ARM_SLOTS = tuple(
    (side, slice(*LAYOUT[f"{side}_joint"]), slice(*LAYOUT[f"{side}_xyz"]),
     slice(*LAYOUT[f"{side}_rot6d"]))
    for side in ("left", "right")
)


def resolve_action_mode(action_mode=None, eef_action_mode=None):
    """Resolve the requested action representation."""
    legacy = {"absolute": "absolute", "delta": "eef_delta"}
    if eef_action_mode is not None and eef_action_mode not in legacy:
        raise ValueError("eef_action_mode must be delta or absolute")
    if action_mode is None:
        return RELATIVE_MODE if eef_action_mode is None else legacy[eef_action_mode]
    if action_mode not in {"absolute", "eef_delta", RELATIVE_MODE}:
        raise ValueError(f"Unsupported action_mode: {action_mode}")
    if eef_action_mode is not None and action_mode != legacy[eef_action_mode]:
        raise ValueError("Set action_mode or legacy eef_action_mode, not conflicting modes")
    return action_mode


def _matrix(rot6d):
    a, b = rot6d[..., :3], rot6d[..., 3:]
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    if not (np.all(np.abs(na - 1) < .02) and np.all(np.abs(nb - 1) < .02)
            and np.all(np.abs(np.sum(a * b, axis=-1)) < .02)):
        raise ValueError("Invalid EEF rotation columns in relative action")
    # Remove the small roundoff admitted by the source rotation checks.
    a = a / na[..., None]
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack((a, b, np.cross(a, b)), axis=-1)


def select_arm_representations(action_mask, state_mask):
    """Select the same physical slots in preflight, conversion and norm checks."""
    am, sm = np.asarray(action_mask, bool).copy(), np.asarray(state_mask, bool).copy()
    if am.shape != (DIM,) or sm.shape != (DIM,):
        raise ValueError("Relative action requires 94-D masks")
    modes, linear, rotation, excluded = {}, [], [], []
    for side, joint, pos, rot in ARM_SLOTS:
        pose = slice(pos.start, rot.stop)
        if am[pose].all() and sm[pose].all():
            excluded.extend((np.flatnonzero(am[joint]) + joint.start).tolist())
            am[joint], sm[joint] = False, False
            modes[side] = "eef_delta"
            linear.extend(range(pos.start, pos.stop))
            rotation.extend(range(rot.start, rot.stop))
        elif am[joint].any():
            slots = np.flatnonzero(am[joint]) + joint.start
            missing = slots[~sm[slots]]
            if len(missing):
                raise ValueError(f"{side} joint fallback has no current state for slots {missing.tolist()}")
            am[pose], sm[pose] = False, False
            modes[side] = "joint_delta"
            linear.extend(slots.tolist())
        elif am[pose].any():
            raise ValueError(f"{side} arm has no complete current/target EEF pair or named joint fallback")
        else:
            modes[side] = "absent"
    report = dict(contract=dict(RELATIVE_CONTRACT), arm_modes=modes,
                  linear_delta_slots=linear, rotation_delta_slots=rotation,
                  suppressed_action_joint_slots=excluded)
    return am, sm, report


def relative_arm_actions(action, state, action_mask, state_mask):
    """Anchor every horizon step to state[0]; keep hands and tail absolute.

    A fallback joint must have a matching observed joint; missing observations
    are never zero-filled for subtraction. Inputs and masks are not mutated.
    """
    action, state = np.asarray(action, np.float32), np.asarray(state, np.float32)
    if action.ndim != 2 or action.shape[1] != DIM or not len(action):
        raise ValueError("Relative action requires a nonempty (T, 94) action")
    if state.ndim != 2 or state.shape[1] != DIM or not len(state):
        raise ValueError("Relative action requires a current (S, 94) state")
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError("Relative action contains non-finite physical values")
    am, sm, report = select_arm_representations(action_mask, state_mask)
    result, observation = action.copy(), state.copy()
    slots = report["linear_delta_slots"]
    result[:, slots] = action[:, slots] - state[:1, slots]
    for side, joint, pos, rot in ARM_SLOTS:
        if report["arm_modes"][side] == "eef_delta":
            current = _matrix(state[:1, rot])
            target = _matrix(action[:, rot])
            relative = np.swapaxes(current, -1, -2) @ target
            result[:, rot] = relative[..., :, :2].swapaxes(-1, -2).reshape(-1, 6)
    result[:, ~am], observation[:, ~sm] = 0, 0
    return result, observation, am, sm, report


def check_norm_representation(norm, action_mode, relative_norm_mode="derived_bounds"):
    if relative_norm_mode not in {"derived_bounds", "empirical"}:
        raise ValueError("relative_norm_mode must be derived_bounds or empirical")
    representation = norm.get("action_representation", "absolute")
    if representation not in {"absolute", RELATIVE_REPRESENTATION}:
        raise ValueError(f"Unsupported norm action_representation: {representation}")
    if norm.get("state_representation", "absolute") != "absolute":
        raise ValueError("Canonical94 input state norms must describe absolute states")
    if representation == RELATIVE_REPRESENTATION and norm.get("action_contract") != RELATIVE_CONTRACT:
        raise ValueError("Relative norm action_contract does not match the runtime anchor/rotation contract")
    if action_mode == "absolute" and representation != "absolute":
        raise ValueError("Absolute actions cannot use relative action statistics")
    if action_mode == RELATIVE_MODE and relative_norm_mode == "empirical" and representation != RELATIVE_REPRESENTATION:
        raise ValueError("Empirical relative normalization requires matching relative action norms")


def relative_action_stats(norm, report, relative_norm_mode="derived_bounds"):
    """Derive a zero-centered delta scale, or consume tagged relative stats.

    Derived bounds are NOT empirical delta q01/q99. For linear deltas, use
    symmetric bounds enclosing [action_q01 - state_q99,
    action_q99 - state_q01]. Relative rotation columns have bounds [-1, 1].
    Absolute hands/grippers/base/waist retain their original action quantiles.
    """
    check_norm_representation(norm, RELATIVE_MODE, relative_norm_mode)
    if norm.get("action_representation", "absolute") == RELATIVE_REPRESENTATION:
        return norm["action"], "empirical_relative_quantiles"
    if report is None or report.get("contract") != RELATIVE_CONTRACT:
        raise ValueError("Derived relative normalization requires a physical relative-action report")
    low = np.asarray(norm["action"]["q01"], np.float32).copy()
    high = np.asarray(norm["action"]["q99"], np.float32).copy()
    state_low = np.asarray(norm["state"]["q01"], np.float32)
    state_high = np.asarray(norm["state"]["q99"], np.float32)
    slots = report["linear_delta_slots"]
    extent = np.maximum(np.abs(low[slots] - state_high[slots]), np.abs(high[slots] - state_low[slots]))
    low[slots], high[slots] = -extent, extent
    low[report["rotation_delta_slots"]], high[report["rotation_delta_slots"]] = -1, 1
    stats = dict(q01=low, q99=high, dim_mask=norm["action"]["dim_mask"])
    return stats, "symmetric_delta_bounds_from_absolute_quantiles"
