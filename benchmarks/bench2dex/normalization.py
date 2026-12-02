"""Apply per-robot quantiles to named physical state and action fields."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from world_action_model.transforms.norm_contract94 import DIM, convert, normalize
from .mapping import make_mapping
from world_action_model.transforms.action_contract94 import (
    RELATIVE_MODE, check_norm_representation,
    relative_arm_actions, relative_action_stats, select_arm_representations,
)


COLLECTIONS = {
    "ActionNet_eef_lerobot", "DECO50_eef_lerobot",
    "AgiBot_World_head_camera_eef_v21_filtered_links",
    "bench2dex_camera_eef_lerobot_v21", "G1_BrainCo_PickApple_eef_lerobot",
    "G1_Dex3_BlockStacking_eef_lerobot", "GR00T_Teleop_G1_eef_lerobot",
    "TRex_eef_lerobot", "ego_collections_incremental_v21_checked",
    "hand_out_poke", "pick_egg", "instant_fruit_juice",
    "ActionNet_joint_lerobot", "DECO50_joint_lerobot",
    "G1_BrainCo_PickApple_joint_lerobot", "G1_Dex3_BlockStacking_joint_lerobot",
    "GR00T_Teleop_G1_joint_lerobot", "RoboDojo_lerobot_v21_video", "RoboTwin2.0_v21",
}
NESTED = {"ActionNet_eef_lerobot", "DECO50_eef_lerobot",
          "AgiBot_World_head_camera_eef_v21_filtered_links", "bench2dex_camera_eef_lerobot_v21",
          "ActionNet_joint_lerobot", "DECO50_joint_lerobot"}


def source_key(path: str | Path) -> str:
    parts = Path(path).parts
    for index, part in enumerate(parts):
        if part in COLLECTIONS:
            return part + "__" + parts[index + 1] if part in NESTED and index + 1 < len(parts) else part
    return Path(path).name


class RobotNormRegistry:
    def __init__(self, path, missing_policy="error", action_mode="absolute",
                 relative_norm_mode="derived_bounds", projection_only=False):
        self.projection_only = bool(projection_only)
        if action_mode not in {"absolute", RELATIVE_MODE}:
            raise ValueError("Robot norms require absolute or relative_eef_or_joint action_mode")
        if relative_norm_mode not in {"derived_bounds", "empirical"}:
            raise ValueError("relative_norm_mode must be derived_bounds or empirical")
        if missing_policy not in {"error", "identity"}:
            raise ValueError("missing_robot_norm must be error or identity")
        self.action_mode, self.relative_norm_mode = action_mode, relative_norm_mode
        self.path, self.missing_policy = Path(path).resolve(), missing_policy
        entries = json.loads(self.path.read_text())
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"Empty or invalid robot norm map: {self.path}")
        self.norms, self.sources, self.paths, self.mappings = {}, {}, {}, {}
        self.exclusion_slots = {}
        for robot, value in entries.items():
            if not isinstance(value, str):
                raise ValueError(f"robot_to_norm[{robot!r}] must contain a file path")
            norm_path = self.path.parent / value
            norm = json.loads(norm_path.read_text())
            if norm.get("schema") != "canonical94-robot-norm-v1":
                raise ValueError(f"Unsupported robot norm schema: {norm_path}")
            if norm.get("robot_group") != robot:
                raise ValueError(f"Robot group mismatch: {robot}: {norm_path}")
            check_norm_representation(norm, action_mode, relative_norm_mode)
            for kind in ("state", "action"):
                low, high, mask = (np.asarray(norm[kind][key]) for key in ("q01", "q99", "dim_mask"))
                if any(item.shape != (DIM,) for item in (low, high, mask)):
                    raise ValueError(f"Expected 94-D {kind} stats: {norm_path}")
                if not np.isfinite([low, high]).all() or np.any(high < low):
                    raise ValueError(f"Invalid {kind} q01/q99: {norm_path}")
            for source in norm["members"]:
                if source in self.sources:
                    raise ValueError(f"Source appears in multiple robot norm groups: {source}")
                self.sources[source] = robot
            self.norms[robot], self.paths[robot] = norm, str(norm_path)

    def _robot(self, path):
        source = source_key(path)
        robot = self.sources.get(source)
        if robot is None and self.missing_policy == "error":
            raise ValueError(f"No robot norm for source {source!r} ({path}) in {self.path}")
        return source, robot

    def validate_paths(self, paths):
        present, missing = set(), set()
        for path in paths:
            source = source_key(path)
            (present if source in self.sources else missing).add(source)
        if missing and self.missing_policy == "error":
            raise ValueError(f"Missing robot norms for {sorted(missing)} in {self.path}")
        return dict(covered_sources=sorted(present), missing_sources=sorted(missing))

    def mapping(self, path, info):
        source, robot = self._robot(path)
        if robot is None:
            return None
        key = (source, json.dumps(info["features"], sort_keys=True),
               json.dumps(info.get("head_camera_eef_contract"), sort_keys=True))
        if key not in self.mappings:
            mapping = make_mapping(info, head_contract=info.get("head_camera_eef_contract"))
            if not mapping["complete"]:
                raise ValueError(f"Norm mapping is incomplete for {source}")
            masks = {}
            for kind in ("state", "action"):
                masks[kind] = np.zeros(DIM, dtype=bool)
                for op in mapping["fields"][kind]:
                    masks[kind][op["dst"]] = True
            # Canonical slot 84 is linear vz, not the AgiBot source yaw rate.
            if any(op["key"] == "action.robot.velocity" and (1, 84) in zip(op["src"], op["dst"])
                   for op in mapping["fields"]["action"]):
                raise ValueError("AgiBot yaw rate cannot occupy linear vz slot 84")
            if self.action_mode == RELATIVE_MODE:
                masks["action"], masks["state"], _ = select_arm_representations(masks["action"], masks["state"])
            for kind in ("state", "action"):
                if np.any(masks[kind] & ~np.asarray(self.norms[robot][kind]["dim_mask"], dtype=bool)):
                    raise ValueError(f"Norm has no observations for mapped {kind} dimensions of {source}")
            self.mappings[key] = mapping
        return self.mappings[key]

    def project_physical(self, sample):
        """Map physical fields and apply the selected action representation."""
        source, robot = self._robot(sample["data_path"])
        if robot is None:
            return None
        mapping = self.mapping(sample["data_path"], sample["dataset_info"])
        arrays, physical, masks = {}, {}, {}
        result = dict(norm_group=robot, norm_path=self.paths[robot], norm_status="robot_quantile")
        for kind, fields in (("action", sample["action_fields"]), ("state", sample["state_fields"])):
            arrays.clear()
            for op in mapping["fields"][kind]:
                if op["key"] not in fields:
                    raise ValueError(f"Missing mapped {kind} field {op['key']} in {sample['data_path']}")
                arrays[op["key"]] = fields[op["key"]]
            values, mask, valid = convert(arrays, mapping, kind)
            if not valid.all():
                raise ValueError(f"Invalid finite/rotation checks for {kind} in {sample['data_path']}")
            ignored = self.exclusion_slots.get((source, kind), [])
            mask[ignored], values[:, ignored] = False, 0
            physical[kind], masks[kind] = values, mask
        relative_report = None
        if self.action_mode == RELATIVE_MODE:
            (physical["action"], physical["state"], masks["action"], masks["state"],
             relative_report) = relative_arm_actions(physical["action"], physical["state"],
                                                    masks["action"], masks["state"])
        expected_offsets = self.norms[robot].get("action_offsets")
        if expected_offsets is not None and len(physical["action"]) != len(expected_offsets):
            raise ValueError(f"Action chunk length differs from the empirical norm horizon for {source}")
        result.update(physical, action_dim_mask=masks["action"], state_dim_mask=masks["state"],
                      action_mode=self.action_mode, relative_action_report=relative_report)
        result["mapping_report"] = json.dumps(dict(source=source, robot_group=robot,
            fields=mapping["fields"], excluded=mapping["excluded"]), ensure_ascii=False, sort_keys=True)
        return result

    def process(self, sample):
        if self.projection_only:
            raise ValueError("Projection-only registry cannot normalize training data")
        result = self.project_physical(sample)
        if result is None:
            return None
        robot, relative_report = result["norm_group"], result["relative_action_report"]
        method = "absolute_robot_quantiles"
        for kind in ("action", "state"):
            stats = self.norms[robot][kind]
            if kind == "action" and relative_report is not None:
                stats, method = relative_action_stats(self.norms[robot], relative_report, self.relative_norm_mode)
            mask = result[kind + "_dim_mask"]
            result[kind] = torch.from_numpy(normalize(result[kind], mask, stats))
            result[kind + "_dim_mask"] = torch.from_numpy(mask)
        result.update(action_mode=self.action_mode, action_norm_method=method,
                      relative_action_report=relative_report)
        return result
