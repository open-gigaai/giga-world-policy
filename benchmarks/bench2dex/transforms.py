"""Explicit 94-D action mappings for the audited LeRobot v2.1 schemas."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from giga_train import TRANSFORMS
from world_action_model.transforms.norm_contract94 import DIM, LAYOUT
from .images import prepare_images
from .schemas import (
    WUJI_HAND_IDS, WUJI_JOINT_NAMES, TAIL_SLOT_ALIASES,
    _wuji_hands, _named_pose_schemas, NAMED_POSE_SCHEMAS, BENCH_SCHEMAS,
)
from world_action_model.transforms.action_contract94 import (
    RELATIVE_MODE, resolve_action_mode, relative_arm_actions, relative_action_stats,
)


CANONICAL94_DIM = DIM
LEFT_ARM = slice(*LAYOUT["left_joint"])
LEFT_POS = slice(*LAYOUT["left_xyz"])
LEFT_ROT = slice(*LAYOUT["left_rot6d"])
LEFT_HAND = slice(*LAYOUT["left_hand"])
RIGHT_ARM = slice(*LAYOUT["right_joint"])
RIGHT_POS = slice(*LAYOUT["right_xyz"])
RIGHT_ROT = slice(*LAYOUT["right_rot6d"])
RIGHT_HAND = slice(*LAYOUT["right_hand"])


def quaternion_xyzw_to_rot6d(value):
    q = torch.as_tensor(value, dtype=torch.float32)
    if q.shape[-1] != 4 or not torch.isfinite(q).all():
        raise ValueError("Expected finite xyzw quaternion")
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    if torch.any(norm < 1e-8):
        raise ValueError("Degenerate quaternion")
    x, y, z, w = (q / norm).unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
        2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
    ), -1)


def _rot6d_to_matrix(value):
    x = torch.as_tensor(value, dtype=torch.float32).reshape(*value.shape[:-1], 2, 3)
    a1, a2 = x[..., 0, :], x[..., 1, :]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def _matrix_to_rot6d(value):
    return value[..., :, :2].transpose(-1, -2).reshape(*value.shape[:-2], 6)


@TRANSFORMS.register
class GwpDexV21Transform:
    """Map heterogeneous v2.1 fields to the requested 94-D contract.

    By default, each arm uses EEF deltas or named joint deltas anchored at the
    current observation; dex hands stay absolute. Source names determine every
    slot; Wuji numbered hand joints use their ID minus one. Unavailable slots
    remain masked, and unknown source schemas raise instead of producing zeros.
    """

    def __init__(
        self,
        is_train=False,
        dst_size=(320, 384),
        num_frames=32,
        view_keys=None,
        norm_path=None,
        normalization="identity",
        require_images=True,
        eef_action_mode=None,
        include_auxiliary_arm_joints=True,
        robot_norm_map=None,
        missing_robot_norm="error",
        action_mode=None,
        relative_norm_mode="derived_bounds",
    ):
        if tuple(dst_size) != (320, 384):
            raise ValueError("The current V21 layout requires dst_size=(320, 384)")
        if int(num_frames) != 32:
            raise ValueError("The current V21 action horizon is 32")
        self.is_train = bool(is_train)
        self.dst_size = tuple(dst_size)
        self.num_frames = int(num_frames)
        self.view_keys = list(view_keys or ["head_color", "oak_a", "oak_b"])
        self.normalization = str(normalization)
        self.require_images = bool(require_images)
        self.action_mode = resolve_action_mode(action_mode, eef_action_mode)
        self.eef_action_mode = "absolute" if self.action_mode == "absolute" else "delta"
        self.relative_norm_mode = str(relative_norm_mode)
        if self.relative_norm_mode not in {"derived_bounds", "empirical"}:
            raise ValueError("relative_norm_mode must be derived_bounds or empirical")
        self.include_auxiliary_arm_joints = bool(include_auxiliary_arm_joints)
        self.stats = self._load_stats(norm_path)
        if (self.action_mode == RELATIVE_MODE and self.stats is not None
                and self.normalization != "identity"):
            raise ValueError("Relative actions require identity or representation-aware robot_quantile normalization")
        self.robot_norms = None
        if robot_norm_map is not None:
            if norm_path is not None:
                raise ValueError("robot_norm_map and legacy norm_path cannot be combined")
            if self.normalization != "robot_quantile":
                raise ValueError("robot_norm_map requires normalization='robot_quantile'")
            if self.action_mode == "eef_delta":
                raise ValueError("Legacy EEF-only delta cannot use absolute robot norms; use relative_eef_or_joint")
            from benchmarks.bench2dex.normalization import RobotNormRegistry
            self.robot_norms = RobotNormRegistry(robot_norm_map, missing_policy=missing_robot_norm,
                                                  action_mode=self.action_mode,
                                                  relative_norm_mode=self.relative_norm_mode)
        elif self.normalization == "robot_quantile":
            raise ValueError("robot_quantile normalization requires robot_norm_map")

    @staticmethod
    def _load_stats(path):
        if path is None:
            return None
        obj = json.loads(Path(path).read_text())
        return obj.get("norm_stats", obj)

    @staticmethod
    def _checked_array(value, width, label, leading=None):
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.ndim != 2 or value.shape[-1] != width:
            raise ValueError(f"{label} requires shape (T, {width}), got {tuple(value.shape)}")
        if leading is not None and value.shape[:-1] != leading:
            raise ValueError(f"{label} has a different time dimension")
        if not torch.isfinite(value).all():
            raise ValueError(f"{label} contains non-finite values")
        return value

    @staticmethod
    def _checked_names(names, width, label):
        if not isinstance(names, (tuple, list)) or len(names) != width:
            raise ValueError(f"{label} requires {width} explicit feature names")
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != width:
            raise ValueError(f"{label} feature names must be nonempty and unique")
        return list(names)

    @staticmethod
    def _check_rot6d(value, label):
        first, second = value[..., :3], value[..., 3:]
        valid = ((torch.linalg.vector_norm(first, dim=-1) - 1).abs() < 0.02)
        valid &= ((torch.linalg.vector_norm(second, dim=-1) - 1).abs() < 0.02)
        valid &= (first.mul(second).sum(-1).abs() < 0.02)
        if not bool(valid.all()):
            raise ValueError(f"{label} is not a valid pair of rotation columns")

    @staticmethod
    def _put_hand(output, mask, value, left=True):
        value = torch.as_tensor(value, dtype=torch.float32)
        count = int(value.shape[-1])
        hand = LEFT_HAND if left else RIGHT_HAND
        if not 0 < count <= hand.stop - hand.start:
            raise ValueError(f"Hand width {count} exceeds the declared {hand.stop - hand.start} slots")
        start = hand.start
        output[..., start:start + count] = value
        mask[start:start + count] = True

    def _project(self, fields, names, robot_type, field_names=None, return_report=False):
        direct_key = "action" if "action" in fields else "observation.state"
        if direct_key not in fields:
            raise KeyError("No direct action/state field")
        raw = torch.as_tensor(fields[direct_key], dtype=torch.float32)
        if raw.ndim != 2:
            raise ValueError(f"{direct_key} requires a two-dimensional time/feature array")
        direct = self._checked_array(raw, raw.shape[-1], direct_key)
        output = torch.zeros((*direct.shape[:-1], CANONICAL94_DIM), dtype=torch.float32)
        mask = torch.zeros(CANONICAL94_DIM, dtype=torch.bool)
        field_names = field_names or {}
        consumed_fields = {direct_key}
        mapped = {}
        auxiliary_mapped = {}
        report = dict(schema=None, source_name_to_slots=mapped,
                      auxiliary_name_to_slots=auxiliary_mapped,
                      unmapped_source_names=[], unmapped_auxiliary_fields=[],
                      hand_slot_policy="explicit_per_schema_first_n")
        tail_names = {name for aliases in TAIL_SLOT_ALIASES.values() for name in aliases}

        def put_names(source_names, slots, value=direct, all_names=names, auxiliary=None):
            source_names, slots = list(source_names), list(slots)
            lookup = {name: index for index, name in enumerate(all_names)}
            output[..., slots] = value[..., [lookup[name] for name in source_names]]
            mask[slots] = True
            target = mapped if auxiliary is None else auxiliary_mapped
            for name, slot in zip(source_names, slots):
                target[name if auxiliary is None else f"{auxiliary}:{name}"] = [slot]

        def put_pose(pose_names, left):
            lookup = {name: index for index, name in enumerate(names)}
            pos = LEFT_POS if left else RIGHT_POS
            rot = LEFT_ROT if left else RIGHT_ROT
            put_names(pose_names[:3], range(pos.start, pos.stop))
            output[..., rot] = quaternion_xyzw_to_rot6d(direct[..., [lookup[name] for name in pose_names[3:]]])
            mask[rot] = True
            for name in pose_names[3:]:
                mapped[name] = list(range(rot.start, rot.stop))

        def allowed_contract(required):
            required = set(required)
            return required <= set(names) and not (set(names) - required - tail_names)

        if names is not None:
            names = self._checked_names(names, direct.shape[-1], direct_key)
            joint_names = list(WUJI_JOINT_NAMES)
            joint_names += _wuji_hands("left") + _wuji_hands("right")
            if allowed_contract(joint_names):
                report["schema"] = "wuji_joint54"
                put_names(WUJI_JOINT_NAMES[:7], range(LEFT_ARM.start, LEFT_ARM.stop))
                put_names(WUJI_JOINT_NAMES[7:], range(RIGHT_ARM.start, RIGHT_ARM.stop))
                put_names(_wuji_hands("left"), [LEFT_HAND.start + index - 1 for index in WUJI_HAND_IDS])
                put_names(_wuji_hands("right"), [RIGHT_HAND.start + index - 1 for index in WUJI_HAND_IDS])
                report["hand_slot_policy"] = "wuji_numeric_id_minus_one"
            else:
                for spec in NAMED_POSE_SCHEMAS:
                    required = list(spec["unmapped"])
                    for side in ("left", "right"):
                        required += spec["poses"][side] + spec["hands"][side]
                    if not allowed_contract(required):
                        continue
                    report["schema"] = spec["name"]
                    report["unmapped_source_names"] = list(spec["unmapped"])
                    for side, hand_start in (("left", LEFT_HAND.start), ("right", RIGHT_HAND.start)):
                        put_pose(spec["poses"][side], side == "left")
                        hand = spec["hands"][side]
                        slots = [hand_start + index - 1 for index in WUJI_HAND_IDS] if spec["name"] in {"ego_tcp54", "wuji_flange54"} else range(hand_start, hand_start + len(hand))
                        put_names(hand, slots)
                    if spec["name"] in {"ego_tcp54", "wuji_flange54"}:
                        report["hand_slot_policy"] = "wuji_numeric_id_minus_one"
                    break

            if report["schema"] is None and robot_type in BENCH_SCHEMAS:
                spec = BENCH_SCHEMAS[robot_type]
                pose = {side: [f"{side}.eef.position.{axis}" for axis in "xyz"] +
                        [f"{side}.eef.rotation.column{column}.{axis}" for column in (0, 1) for axis in "xyz"]
                        for side in ("left", "right")}
                hands = {side: [f"{side}.hand.{name}" for name in spec["hands"][side]] for side in pose}
                required = sum((pose[side] + hands[side] for side in pose), [])
                if not allowed_contract(required):
                    raise ValueError(f"Declared bench2dex schema does not match {robot_type}: {names}")
                report["schema"] = f"bench2dex:{robot_type}"
                for side, pos, rot, hand_slots in (("left", LEFT_POS, LEFT_ROT, LEFT_HAND), ("right", RIGHT_POS, RIGHT_ROT, RIGHT_HAND)):
                    put_names(pose[side][:3], range(pos.start, pos.stop))
                    lookup = {name: index for index, name in enumerate(names)}
                    self._check_rot6d(direct[..., [lookup[name] for name in pose[side][3:]]], f"{side} EEF rotation")
                    put_names(pose[side][3:], range(rot.start, rot.stop))
                    hand = hands[side]
                    if len(hand) > hand_slots.stop - hand_slots.start:
                        raise ValueError(f"Declared bench2dex hand exceeds {hand_slots.stop - hand_slots.start} slots")
                    put_names(hand, range(hand_slots.start, hand_slots.start + len(hand)))
                joint_key = "source.commanded_joint_positions" if direct_key == "action" else "observation.joint_positions"
                # The relative policy needs named joint candidates available
                # before choosing EEF or joint independently for each side.
                if joint_key in fields and (self.include_auxiliary_arm_joints or self.action_mode == RELATIVE_MODE):
                    jraw = torch.as_tensor(fields[joint_key], dtype=torch.float32)
                    jnames = self._checked_names(field_names.get(joint_key), jraw.shape[-1], joint_key)
                    joint = self._checked_array(jraw, len(jnames), joint_key, direct.shape[:-1])
                    expected = set(spec["arms"]["left"] + spec["arms"]["right"] + spec["hands"]["left"] + spec["hands"]["right"])
                    if set(jnames) != expected:
                        raise ValueError(f"Auxiliary joint names differ from audited {robot_type} contract")
                    for side, start in (("left", LEFT_ARM.start), ("right", RIGHT_ARM.start)):
                        arm = spec["arms"][side]
                        put_names(arm, range(start, start + len(arm)), joint, jnames, joint_key)
                    consumed_fields.add(joint_key)
                    report["redundant_auxiliary_hand_names"] = spec["hands"]

        elif robot_type == "agibot_g1_dexhand":
            allowed_widths = (32,) if direct_key == "action" else (30, 36)
            if direct.shape[-1] not in allowed_widths:
                raise ValueError(f"Unrecognized AgiBot direct width {direct.shape[-1]}")
            report["schema"] = "agibot_auxiliary_eef"
            prefix = "action" if direct_key == "action" else "observation.state"
            pair = None
            # Use the explicitly converted head-camera fields when provided.
            # The report retains the frame-specific keys for audit.
            for suffix in (".head_camera", ""):
                keys = (f"{prefix}.end.position{suffix}", f"{prefix}.end.orientation{suffix}")
                if all(key in fields for key in keys):
                    pair = keys
                    break
            if pair is None:
                raise ValueError("AgiBot requires a matching EEF position/orientation field pair")
            pos = self._checked_array(fields[pair[0]], 6, pair[0], direct.shape[:-1])
            rot = self._checked_array(fields[pair[1]], 8, pair[1], direct.shape[:-1])
            for psource, qsource, pslot, rslot in ((slice(0, 3), slice(0, 4), LEFT_POS, LEFT_ROT), (slice(3, 6), slice(4, 8), RIGHT_POS, RIGHT_ROT)):
                output[..., pslot] = pos[..., psource]
                output[..., rslot] = quaternion_xyzw_to_rot6d(rot[..., qsource])
                mask[pslot], mask[rslot] = True, True
            consumed_fields.update(pair)
            report["eef_fields"] = list(pair)
            report["requires_source_ordering_contract"] = [
                f"{prefix}.joint", f"{prefix}.effector", f"{prefix}.head",
                f"{prefix}.waist", f"{prefix}.robot.velocity",
            ]
            # No names are published for the direct vector, including the
            # state36 variant. Only validated auxiliary fields are projected.
            report["unmapped_source_names"] = [f"{direct_key}[{j}]" for j in range(direct.shape[-1])]

        if report["schema"] is None:
            raise ValueError(f"Unsupported v2.1 action/state schema for {robot_type!r}, width={direct.shape[-1]}, names={names!r}")

        # Some ActionNet conversions publish named seven-joint supplements.
        # These are distinct from bench's source.commanded vectors: include
        # them only when all seven physical names per side are explicit.
        supplemental = "action_joint" if direct_key == "action" else "observation.joint_state"
        if supplemental in fields and field_names.get(supplemental):
            jraw = torch.as_tensor(fields[supplemental], dtype=torch.float32)
            jnames = self._checked_names(field_names[supplemental], jraw.shape[-1], supplemental)
            selected = {}
            for side, arm_slots in (("left", LEFT_ARM), ("right", RIGHT_ARM)):
                arm = [name for name in jnames if re.fullmatch(side + r"_arm_(?:q|target_dof)_\d+", name)]
                if arm:
                    if len(arm) != arm_slots.stop - arm_slots.start or bool(mask[arm_slots].any()):
                        raise ValueError("Supplemental arm names changed or duplicate a mapped arm")
                    joint = self._checked_array(jraw, len(jnames), supplemental, direct.shape[:-1])
                    put_names(arm, range(arm_slots.start, arm_slots.stop), joint, jnames, supplemental)
                    selected[side] = arm
            if selected:
                consumed_fields.add(supplemental)
                report["unmapped_supplemental_names"] = [name for name in jnames if name not in selected.get("left", []) + selected.get("right", [])]

        # Grippers, linear base velocity and waist lift are only accepted when
        # their actual field names declare that meaning. In particular a
        # two-vector called robot.velocity or waist is never guessed here.
        for slot, aliases in TAIL_SLOT_ALIASES.items():
            direct_matches = [name for name in aliases if names is not None and name in names]
            prefix = "action." if direct_key == "action" else "observation.state."
            aux_matches = [key for key in fields if key not in consumed_fields and
                           (key in aliases or (key.startswith(prefix) and key[len(prefix):] in aliases))]
            if len(direct_matches) + len(aux_matches) > 1:
                raise ValueError(f"Ambiguous source fields for canonical slot {slot}")
            if direct_matches:
                put_names(direct_matches, [slot])
            elif aux_matches:
                key = aux_matches[0]
                value = torch.as_tensor(fields[key], dtype=torch.float32)
                if value.ndim == 1:
                    value = value[:, None]
                value = self._checked_array(value, 1, key, direct.shape[:-1])
                output[..., slot] = value[..., 0]
                mask[slot] = True
                auxiliary_mapped[key] = [slot]
                consumed_fields.add(key)
        report["unmapped_auxiliary_fields"] = sorted(set(fields) - consumed_fields)
        if not bool(mask.any()):
            raise ValueError("Projected v2.1 sample has no valid action dimensions")
        eef = bool(mask[LEFT_POS].all() and mask[LEFT_ROT].all() and mask[RIGHT_POS].all() and mask[RIGHT_ROT].all())
        result = (output, mask, eef)
        return (*result, report) if return_report else result


    @staticmethod
    def _eef_delta(action, state, action_mask, state_mask):
        out = action.clone()
        valid = action_mask & state_mask
        for pos in (LEFT_POS, RIGHT_POS):
            if bool(valid[pos].all()):
                out[..., pos] = action[..., pos] - state[..., pos]
        for rot in (LEFT_ROT, RIGHT_ROT):
            if bool(valid[rot].all()):
                rs = _rot6d_to_matrix(state[..., rot])
                ra = _rot6d_to_matrix(action[..., rot])
                out[..., rot] = _matrix_to_rot6d(rs.transpose(-1, -2) @ ra)
        return out

    def _images(self, sample):
        return prepare_images(sample, self.view_keys, require_images=self.require_images,
                              num_frames=self.num_frames)

    def _normalize(self, value, feature):
        if self.stats is None or self.normalization == "identity":
            return value
        item = self.stats.get(feature, {})
        mean = torch.as_tensor(item.get("mean", [0.0] * CANONICAL94_DIM), dtype=value.dtype, device=value.device)
        std = torch.as_tensor(item.get("std", [1.0] * CANONICAL94_DIM), dtype=value.dtype, device=value.device).clamp_min(1e-6)
        return ((value - mean) / std).clamp(-1, 1)

    def __call__(self, sample):
        normalized = self.robot_norms.process(sample) if self.robot_norms is not None else None
        relative_report = None
        if normalized is not None:
            actions, states = normalized["action"], normalized["state"]
            action_mask, state_mask = normalized["action_dim_mask"], normalized["state_dim_mask"]
            action_eef = bool(action_mask[LEFT_POS].all() and action_mask[RIGHT_POS].all())
            state_eef = bool(state_mask[LEFT_POS].all() and state_mask[RIGHT_POS].all())
            action_report = state_report = json.loads(normalized["mapping_report"])
            relative_report = normalized.get("relative_action_report")
        else:
            actions, action_mask, action_eef, action_report = self._project(
                sample["action_fields"], sample.get("action_names"), sample["robotype"],
                field_names=sample.get("action_field_names"), return_report=True,
            )
            states, state_mask, state_eef, state_report = self._project(
                sample["state_fields"], sample.get("state_names"), sample["robotype"],
                field_names=sample.get("state_field_names"), return_report=True,
            )
            if self.action_mode == RELATIVE_MODE:
                try:
                    values = relative_arm_actions(
                        actions.detach().cpu().numpy(), states.detach().cpu().numpy(),
                        action_mask.detach().cpu().numpy(), state_mask.detach().cpu().numpy())
                except ValueError as error:
                    raise ValueError(f"Relative action failed for {sample['data_path']}: {error}") from error
                actions = torch.from_numpy(values[0]).to(device=actions.device, dtype=actions.dtype)
                states = torch.from_numpy(values[1]).to(device=states.device, dtype=states.dtype)
                action_mask = torch.from_numpy(values[2]).to(device=action_mask.device)
                state_mask = torch.from_numpy(values[3]).to(device=state_mask.device)
                relative_report = values[4]
        if actions.shape[0] != self.num_frames or states.shape[0] < 1:
            raise ValueError(f"unexpected action/state window {tuple(actions.shape)} / {tuple(states.shape)}")
        if self.action_mode == "eef_delta":
            actions = self._eef_delta(actions, states[:1], action_mask, state_mask)
        if relative_report is not None:
            for report in (action_report, state_report):
                report["relative_action"] = relative_report
            action_eef = state_eef = all(mode == "eef_delta" for mode in relative_report["arm_modes"].values())
        valid_mask = action_mask
        images = self._images(sample)
        output = dict(
            fps=torch.tensor(float(sample["fps"]), dtype=torch.float32),
            images=images,
            ref_images=images[:1],
            prompt=str(sample["task"]),
            action=actions if self.robot_norms is not None else self._normalize(actions, "action"),
            state=states[:1] if self.robot_norms is not None else self._normalize(states[:1], "observation.state"),
            action_dim_mask=valid_mask,
            state_dim_mask=state_mask,
            task=sample["task"],
            robotype=sample["robotype"],
            data_path=sample["data_path"],
            dataset_index=torch.tensor(sample["dataset_index"], dtype=torch.long),
            episode_index=torch.tensor(sample["episode_index"], dtype=torch.long),
            source_action_dim=torch.tensor(int(sample["action"].shape[-1]), dtype=torch.long),
            source_has_eef=torch.tensor(bool(action_eef and state_eef), dtype=torch.bool),
            action_mode=self.action_mode,
            action_contract=json.dumps(relative_report or {"mode": self.action_mode}, sort_keys=True),
            action_norm_method=(normalized.get("action_norm_method", "absolute_robot_quantiles")
                                if normalized is not None else self.normalization),
            action_mapping_report=json.dumps(action_report, sort_keys=True),
            state_mapping_report=json.dumps(state_report, sort_keys=True),
            norm_group=normalized["norm_group"] if normalized is not None else "",
            norm_path=normalized["norm_path"] if normalized is not None else "",
            norm_status=normalized["norm_status"] if normalized is not None else (
                "identity_missing_norm" if self.robot_norms is not None else self.normalization),
        )
        return output


@TRANSFORMS.register
class GwpDexV21TrainTransform(GwpDexV21Transform):
    """Training adapter for the generic MoT trainer.

    Optionally loads cached T5 features with their token masks. By default,
    it emits text prompts for encoding by the frozen T5 model during training.
    """

    def __init__(self, prompt_length=512, prompt_dim=4096, emit_prompt_embeds=True,
                 precomputed_prompt_embeds=False, **kwargs):
        super().__init__(**kwargs)
        self.prompt_length = int(prompt_length)
        self.prompt_dim = int(prompt_dim)
        self.emit_prompt_embeds = bool(emit_prompt_embeds)
        self.precomputed_prompt_embeds = bool(precomputed_prompt_embeds)
        if self.prompt_length < 1 or self.prompt_dim < 1:
            raise ValueError("prompt_length and prompt_dim must be positive")
        if self.precomputed_prompt_embeds and not self.emit_prompt_embeds:
            raise ValueError("precomputed_prompt_embeds requires emit_prompt_embeds")

    def __call__(self, sample):
        output = super().__call__(sample)
        if self.emit_prompt_embeds:
            if self.precomputed_prompt_embeds:
                if "t5_embedding" not in sample:
                    raise KeyError("precomputed_prompt_embeds requires sample['t5_embedding']")
                embedding = torch.as_tensor(sample["t5_embedding"])
                if (embedding.ndim != 2 or embedding.shape[1] != self.prompt_dim
                        or not 0 < embedding.shape[0] <= self.prompt_length
                        or not torch.isfinite(embedding).all()):
                    raise ValueError(f"invalid precomputed T5 embedding: {tuple(embedding.shape)}")
                length = embedding.shape[0]
                output["prompt_embeds"] = F.pad(
                    embedding, (0, 0, 0, self.prompt_length - length))
                output["prompt_mask"] = torch.arange(self.prompt_length) < length
            else:
                output["prompt_embeds"] = torch.zeros(
                    self.prompt_length, self.prompt_dim, dtype=torch.float32
                )
        output["embodiment_id"] = torch.zeros((), dtype=torch.long)
        output["task_index"] = torch.as_tensor(int(sample["dataset_index"]), dtype=torch.long)
        return output


__all__ = [
    "CANONICAL94_DIM",
    "GwpDexV21Transform",
    "GwpDexV21TrainTransform",
    "quaternion_xyzw_to_rot6d",
]
