"""Bench2Dex physical Camera EEF observations to/from the shared 94-D policy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from world_action_model.transforms.action_codec import RelativeActionCodec
from world_action_model.transforms.action_contract94 import RELATIVE_MODE
from .images import prepare_images
from .normalization import RobotNormRegistry

DEFAULT_ASSETS = Path(__file__).resolve().parent / "assets"
CAMERAS = {"head_color": "cam_stereo_left", "oak_a": "cam_wrist_left", "oak_b": "cam_wrist_right"}


class Bench2DexAdapter:
    """Accept physical EEF state in the converted dataset's named field order.

    State and output are in cam_stereo_left optical coordinates. Simulator FK,
    live camera calibration, IK and command execution remain simulator-owned.
    """

    def __init__(self, dataset_dir, assets=DEFAULT_ASSETS):
        self.dataset_dir, self.assets = Path(dataset_dir), Path(assets)
        self.info = json.loads((self.dataset_dir / "meta/info.json").read_text())
        if self.info.get("codebase_version") != "v2.1":
            raise ValueError("Expected a LeRobot v2.1 task dataset")
        self.task_id = self.dataset_dir.name.removeprefix("task_")
        prompts = json.loads((self.assets / "prompts.json").read_text())
        self.prompt = prompts[self.task_id]
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("Expected a nonempty task prompt")
        registry = RobotNormRegistry(self.assets / "robot_to_norm.json",
            action_mode=RELATIVE_MODE, relative_norm_mode="empirical")
        # Select statistics by task identity, independently of the data location.
        source_id = f"bench2dex_camera_eef_lerobot_v21__task_{self.task_id}"
        self.codec = RelativeActionCodec(registry, source_id, self.info)
        self._validated_policy = None
        width = self.info["features"]["action"]["shape"][0]
        coverage = np.zeros(width, bool)
        for op in self.codec.mapping["fields"]["action"]:
            if op["key"] != "action" or op["mode"] not in {"copy", "rot6d"}:
                raise ValueError("Bench2Dex requires its compact physical xyz/rot6d/hand schema")
            coverage[op["src"]] = True
        if not coverage.all():
            raise ValueError("Incomplete compact Bench2Dex action mapping")

    def encode(self, state, images):
        """state: native physical vector; images: three named HWC uint8 RGB arrays."""
        normalized, anchor = self.codec.encode_state({"observation.state": state})
        sample = {}
        for logical, camera in CAMERAS.items():
            image = np.asarray(images[camera])
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError(f"{camera} must be 480x640 uint8 RGB")
            sample["observation.images." + logical] = image[None]
        canvas = prepare_images(sample, CAMERAS)[0].numpy()
        return dict(image=canvas, state=normalized, action_mask=self.codec.action_mask.copy(),
                    prompt=self.prompt), anchor

    def decode(self, normalized_action, anchor):
        canonical = self.codec.decode(normalized_action, anchor)
        width = self.info["features"]["action"]["shape"][0]
        compact = np.zeros((32, width), np.float32)
        for op in self.codec.mapping["fields"]["action"]:
            compact[:, op["src"]] = canonical[:, op["dst"]]
        return compact

    def validate_policy(self, policy):
        """Check the model action representation before physical decoding."""
        if self._validated_policy is policy:
            return
        metadata = getattr(policy, "inference_metadata", {})
        if (not isinstance(metadata, dict) or type(metadata.get("format_version")) is not int
                or metadata["format_version"] != 1 or metadata.get("action_representation") != RELATIVE_MODE
                or metadata.get("relative_norm_mode") != "empirical"
                or metadata.get("action_dim") != 94 or metadata.get("action_horizon") != 32
                or metadata.get("normalization") != "robot_quantile"
                or metadata.get("include_auxiliary_arm_joints") is not False):
            raise ValueError("Bench2Dex requires an explicitly described relative94 policy")
        self._validated_policy = policy

    def predict(self, policy, state, images):
        self.validate_policy(policy)
        observation, anchor = self.encode(state, images)
        normalized = policy.predict(**observation)
        return self.decode(normalized, anchor)
