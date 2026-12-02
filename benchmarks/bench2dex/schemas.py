"""Explicit source schemas for the Bench2Dex LeRobot adapter."""

from world_action_model.transforms.norm_contract94 import LAYOUT


# These orders describe audited source schemas, not inferred vector widths.
WUJI_HAND_IDS = (1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
WUJI_JOINT_NAMES = tuple(
    f"arm_{side}.{letter}_{joint}"
    for side, letter in (("left", "L"), ("right", "R"))
    for joint in ("SHOULDER_P", "SHOULDER_R", "SHOULDER_Y", "ELBOW_Y", "WRIST_P", "WRIST_Y", "WRIST_R")
)
TAIL_SLOT_ALIASES = {
    LAYOUT["left_gripper"][0]: ("left.gripper", "left.gripper.position", "left_gripper", "left_gripper_position", "left_gripper_width"),
    LAYOUT["right_gripper"][0]: ("right.gripper", "right.gripper.position", "right_gripper", "right_gripper_position", "right_gripper_width"),
    LAYOUT["base_velocity"][0]: ("base.velocity.x", "base_velocity_x", "base_vx"),
    LAYOUT["base_velocity"][0] + 1: ("base.velocity.y", "base_velocity_y", "base_vy"),
    LAYOUT["base_velocity"][0] + 2: ("base.velocity.z", "base_velocity_z", "base_vz"),
    LAYOUT["torso"][0]: ("waist.lift", "waist_lift", "waist_lift_position", "waist.height", "waist_height"),
}


def _wuji_hands(side):
    return [f"hand_{side}.{index}" for index in WUJI_HAND_IDS]


def _named_pose_schemas():
    """Explicit field-name contracts for the audited v2.1 source layouts."""
    tcp = {side: [f"{side}.tcp.{axis}" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")] for side in ("left", "right")}
    flange = {side: [f"arm_{side}.flange_{axis}" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")] for side in ("left", "right")}
    wrist = {side: [f"{side}_wrist_{axis}" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")] for side in ("left", "right")}
    schemas = []

    def add(name, poses, hands, unmapped=()):
        schemas.append(dict(name=name, poses=poses, hands=hands, unmapped=tuple(unmapped)))

    add("ego_tcp54", tcp, {side: _wuji_hands(side) for side in wrist})
    add("wuji_flange54", flange, {side: _wuji_hands(side) for side in wrist})
    add("wrist_raw_hand6", wrist, {side: [f"{side}_hand_raw_{j}" for j in range(6)] for side in wrist})
    add("wrist_raw_hand12", wrist, {side: [f"{side}_hand_raw_{j}" for j in range(12)] for side in wrist})
    add("deco_wrist_hand6", wrist, {side: [f"{side}_hand_source_{j}" for j in range(6)] for side in wrist}, ("active_camera_yaw", "active_camera_pitch"))
    add("brainco_wrist_hand6", wrist, {side: [f"k{side.title()}Hand{finger}" for finger in ("Thumb", "ThumbAux", "Index", "Middle", "Ring", "Pinky")] for side in wrist})
    # Keep the audited per-source order, including the Dex3 asymmetry: frozen
    # per-robot statistics use these slots. The report exposes every assignment.
    dex3_hands = {}
    for side, fingers in (("left", (("Thumb", 3), ("Middle", 2), ("Index", 2))), ("right", (("Thumb", 3), ("Index", 2), ("Middle", 2)))):
        dex3_hands[side] = [f"k{side.title()}Hand{finger}{j}" for finger, count in fingers for j in range(count)]
    add("dex3_wrist_hand7", wrist, dex3_hands)
    body = [f"{side}_{joint}_joint" for side in ("left", "right") for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    body += ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    add("gr00t_wrist_hand7", wrist, {side: [f"{side}_hand_{finger}_{j}_joint" for finger, count in (("index", 2), ("middle", 2), ("thumb", 3)) for j in range(count)] for side in wrist}, body)
    add("trex_wrist_hand22", wrist, {side: [f"{side}_hand_target_q_{j}" for j in range(22)] for side in wrist})
    add("trex_wrist_state_hand22", wrist, {side: [f"{side}_hand_q_{j}" for j in range(22)] for side in wrist})
    return tuple(schemas)


NAMED_POSE_SCHEMAS = _named_pose_schemas()

# Exact source names audited from the current bench2dex v2.1 metadata. Source
# column order may change; the registry order fixes each per-schema hand slot.
BENCH_SCHEMAS = {
  "multi_xarm7_with_ability": {
    "hands": {
      "left": [
        "index_q1",
        "middle_q1",
        "pinky_q1",
        "ring_q1",
        "thumb_q1",
        "thumb_q2"
      ],
      "right": [
        "multi_index_q1",
        "multi_middle_q1",
        "multi_pinky_q1",
        "multi_ring_q1",
        "multi_thumb_q1",
        "multi_thumb_q2"
      ]
    },
    "arms": {
      "left": [
        "xarm_l_joint1",
        "xarm_l_joint2",
        "xarm_l_joint3",
        "xarm_l_joint4",
        "xarm_l_joint5",
        "xarm_l_joint6",
        "xarm_l_joint7"
      ],
      "right": [
        "multi_xarm_r_joint1",
        "multi_xarm_r_joint2",
        "multi_xarm_r_joint3",
        "multi_xarm_r_joint4",
        "multi_xarm_r_joint5",
        "multi_xarm_r_joint6",
        "multi_xarm_r_joint7"
      ]
    }
  },
  "multi_ur5_rh56dfx_with_flange": {
    "hands": {
      "left": [
        "left_index_1_joint",
        "left_little_1_joint",
        "left_middle_1_joint",
        "left_ring_1_joint",
        "left_thumb_1_joint",
        "left_thumb_2_joint"
      ],
      "right": [
        "right_index_1_joint",
        "right_little_1_joint",
        "right_middle_1_joint",
        "right_ring_1_joint",
        "right_thumb_1_joint",
        "right_thumb_2_joint"
      ]
    },
    "arms": {
      "left": [
        "L_arm_shoulder_pan_joint",
        "L_arm_shoulder_lift_joint",
        "L_arm_elbow_joint",
        "L_arm_wrist_1_joint",
        "L_arm_wrist_2_joint",
        "L_arm_wrist_3_joint"
      ],
      "right": [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
      ]
    }
  },
  "multi_ur5_rh5dg2_with_flange": {
    "hands": {
      "left": [
        "left_index_pitch_joint",
        "left_middle_pitch_joint",
        "left_pinky_mcp_joint",
        "left_ring_mcp_joint",
        "left_thumb_yaw_joint",
        "left_index_mcp_joint",
        "left_middle_mcp_joint",
        "left_pinky_pip_joint",
        "left_ring_pip_joint",
        "left_thumb_mcp_joint",
        "left_index_pip_joint",
        "left_middle_pip_joint",
        "left_thumb_dip_joint"
      ],
      "right": [
        "right_index_pitch_joint",
        "right_middle_pitch_joint",
        "right_pinky_mcp_joint",
        "right_ring_mcp_joint",
        "right_thumb_yaw_joint",
        "right_index_mcp_joint",
        "right_middle_mcp_joint",
        "right_pinky_pip_joint",
        "right_ring_pip_joint",
        "right_thumb_mcp_joint",
        "right_index_pip_joint",
        "right_middle_pip_joint",
        "right_thumb_dip_joint"
      ]
    },
    "arms": {
      "left": [
        "L_arm_shoulder_pan_joint",
        "L_arm_shoulder_lift_joint",
        "L_arm_elbow_joint",
        "L_arm_wrist_1_joint",
        "L_arm_wrist_2_joint",
        "L_arm_wrist_3_joint"
      ],
      "right": [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
      ]
    }
  },
  "multi_ur5_schunk_hand_with_flange": {
    "hands": {
      "left": [
        "left_hand_Thumb_Opposition",
        "left_hand_Thumb_Flexion",
        "left_hand_Index_Finger_Proximal",
        "left_hand_Finger_Spread",
        "left_hand_Middle_Finger_Proximal",
        "left_hand_Index_Finger_Distal",
        "left_hand_Pinky",
        "left_hand_Ring_Finger",
        "left_hand_Middle_Finger_Distal"
      ],
      "right": [
        "right_hand_Thumb_Opposition",
        "right_hand_Thumb_Flexion",
        "right_hand_Index_Finger_Proximal",
        "right_hand_Finger_Spread",
        "right_hand_Middle_Finger_Proximal",
        "right_hand_Index_Finger_Distal",
        "right_hand_Pinky",
        "right_hand_Ring_Finger",
        "right_hand_Middle_Finger_Distal"
      ]
    },
    "arms": {
      "left": [
        "L_arm_shoulder_pan_joint",
        "L_arm_shoulder_lift_joint",
        "L_arm_elbow_joint",
        "L_arm_wrist_1_joint",
        "L_arm_wrist_2_joint",
        "L_arm_wrist_3_joint"
      ],
      "right": [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
      ]
    }
  },
  "multi_xarm7_with_leap": {
    "hands": {
      "left": [
        "leap_l_1",
        "leap_l_12",
        "leap_l_5",
        "leap_l_9",
        "leap_l_13",
        "leap_l_2",
        "leap_l_14",
        "leap_l_6",
        "leap_l_10",
        "leap_l_3",
        "leap_l_15",
        "leap_l_7",
        "leap_l_11"
      ],
      "right": [
        "multi_leap_r_1",
        "multi_leap_r_12",
        "multi_leap_r_5",
        "multi_leap_r_9",
        "multi_leap_r_13",
        "multi_leap_r_2",
        "multi_leap_r_14",
        "multi_leap_r_6",
        "multi_leap_r_10",
        "multi_leap_r_3",
        "multi_leap_r_15",
        "multi_leap_r_7",
        "multi_leap_r_11"
      ]
    },
    "arms": {
      "left": [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7"
      ],
      "right": [
        "multi_joint1",
        "multi_joint2",
        "multi_joint3",
        "multi_joint4",
        "multi_joint5",
        "multi_joint6",
        "multi_joint7"
      ]
    }
  },
  "multi_ur5_wuji_with_flange": {
    "hands": {
      "left": [
        "left_finger1_joint1",
        "left_finger2_joint1",
        "left_finger3_joint1",
        "left_finger4_joint1",
        "left_finger5_joint1",
        "left_finger1_joint2",
        "left_finger2_joint2",
        "left_finger3_joint2",
        "left_finger4_joint2",
        "left_finger5_joint2",
        "left_finger1_joint3",
        "left_finger2_joint3",
        "left_finger3_joint3",
        "left_finger4_joint3",
        "left_finger5_joint3",
        "left_finger1_joint4",
        "left_finger2_joint4",
        "left_finger3_joint4",
        "left_finger4_joint4",
        "left_finger5_joint4"
      ],
      "right": [
        "right_finger1_joint1",
        "right_finger2_joint1",
        "right_finger3_joint1",
        "right_finger4_joint1",
        "right_finger5_joint1",
        "right_finger1_joint2",
        "right_finger2_joint2",
        "right_finger3_joint2",
        "right_finger4_joint2",
        "right_finger5_joint2",
        "right_finger1_joint3",
        "right_finger2_joint3",
        "right_finger3_joint3",
        "right_finger4_joint3",
        "right_finger5_joint3",
        "right_finger1_joint4",
        "right_finger2_joint4",
        "right_finger3_joint4",
        "right_finger4_joint4",
        "right_finger5_joint4"
      ]
    },
    "arms": {
      "left": [
        "L_arm_shoulder_pan_joint",
        "L_arm_shoulder_lift_joint",
        "L_arm_elbow_joint",
        "L_arm_wrist_1_joint",
        "L_arm_wrist_2_joint",
        "L_arm_wrist_3_joint"
      ],
      "right": [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
      ]
    }
  },
  "multi_panda_with_orca": {
    "hands": {
      "left": [
        "left_wrist",
        "left_thumb_mcp",
        "left_index_mcp",
        "left_middle_mcp",
        "left_pinky_mcp",
        "left_ring_mcp",
        "left_thumb_abd",
        "left_index_pip",
        "left_middle_pip",
        "left_pinky_pip",
        "left_ring_pip",
        "left_thumb_pip",
        "left_thumb_dip"
      ],
      "right": [
        "right_wrist",
        "right_thumb_mcp",
        "right_index_mcp",
        "right_middle_mcp",
        "right_pinky_mcp",
        "right_ring_mcp",
        "right_thumb_abd",
        "right_index_pip",
        "right_middle_pip",
        "right_pinky_pip",
        "right_ring_pip",
        "right_thumb_pip",
        "right_thumb_dip"
      ]
    },
    "arms": {
      "left": [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7"
      ],
      "right": [
        "multi_panda_joint1",
        "multi_panda_joint2",
        "multi_panda_joint3",
        "multi_panda_joint4",
        "multi_panda_joint5",
        "multi_panda_joint6",
        "multi_panda_joint7"
      ]
    }
  },
  "multi_rm_65_with_revo2": {
    "hands": {
      "left": [
        "left_index_proximal_joint",
        "left_middle_proximal_joint",
        "left_pinky_proximal_joint",
        "left_ring_proximal_joint",
        "left_thumb_metacarpal_joint",
        "left_thumb_proximal_joint"
      ],
      "right": [
        "right_index_proximal_joint",
        "right_middle_proximal_joint",
        "right_pinky_proximal_joint",
        "right_ring_proximal_joint",
        "right_thumb_metacarpal_joint",
        "right_thumb_proximal_joint"
      ]
    },
    "arms": {
      "left": [
        "l_joint1",
        "l_joint2",
        "l_joint3",
        "l_joint4",
        "l_joint5",
        "l_joint6"
      ],
      "right": [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6"
      ]
    }
  },
  "multi_iiwa7_with_sharpa": {
    "hands": {
      "left": [
        "left_index_MCP_FE",
        "left_middle_MCP_FE",
        "left_ring_MCP_FE",
        "left_thumb_CMC_FE",
        "left_index_MCP_AA",
        "left_middle_MCP_AA",
        "left_pinky_MCP_FE",
        "left_ring_MCP_AA",
        "left_thumb_CMC_AA",
        "left_index_PIP",
        "left_middle_PIP",
        "left_pinky_MCP_AA",
        "left_ring_PIP",
        "left_thumb_MCP_FE",
        "left_index_DIP",
        "left_middle_DIP",
        "left_pinky_PIP",
        "left_ring_DIP",
        "left_pinky_DIP",
        "left_thumb_IP"
      ],
      "right": [
        "multi_right_index_MCP_FE",
        "multi_right_middle_MCP_FE",
        "multi_right_ring_MCP_FE",
        "multi_right_thumb_CMC_FE",
        "multi_right_index_MCP_AA",
        "multi_right_middle_MCP_AA",
        "multi_right_pinky_MCP_FE",
        "multi_right_ring_MCP_AA",
        "multi_right_thumb_CMC_AA",
        "multi_right_index_PIP",
        "multi_right_middle_PIP",
        "multi_right_pinky_MCP_AA",
        "multi_right_ring_PIP",
        "multi_right_thumb_MCP_FE",
        "multi_right_index_DIP",
        "multi_right_middle_DIP",
        "multi_right_pinky_PIP",
        "multi_right_ring_DIP",
        "multi_right_pinky_DIP",
        "multi_right_thumb_IP"
      ]
    },
    "arms": {
      "left": [
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
        "A7"
      ],
      "right": [
        "multi_A1",
        "multi_A2",
        "multi_A3",
        "multi_A4",
        "multi_A5",
        "multi_A6",
        "multi_A7"
      ]
    }
  },
  "multi_ur5_shadow_hand_with_flange": {
    "hands": {
      "left": [
        "l_WRJ2",
        "l_WRJ1",
        "l_FFJ4",
        "l_MFJ4",
        "l_RFJ4",
        "l_THJ5",
        "l_FFJ3",
        "l_LFJ4",
        "l_MFJ3",
        "l_RFJ3",
        "l_THJ4",
        "l_FFJ2",
        "l_LFJ3",
        "l_MFJ2",
        "l_RFJ2",
        "l_FFJ1",
        "l_LFJ2",
        "l_MFJ1",
        "l_RFJ1",
        "l_THJ2",
        "l_LFJ1",
        "l_THJ1"
      ],
      "right": [
        "WRJ2",
        "WRJ1",
        "FFJ4",
        "MFJ4",
        "RFJ4",
        "THJ5",
        "FFJ3",
        "LFJ4",
        "MFJ3",
        "RFJ3",
        "THJ4",
        "FFJ2",
        "LFJ3",
        "MFJ2",
        "RFJ2",
        "FFJ1",
        "LFJ2",
        "MFJ1",
        "RFJ1",
        "THJ2",
        "LFJ1",
        "THJ1"
      ]
    },
    "arms": {
      "left": [
        "L_arm_shoulder_pan_joint",
        "L_arm_shoulder_lift_joint",
        "L_arm_elbow_joint",
        "L_arm_wrist_1_joint",
        "L_arm_wrist_2_joint",
        "L_arm_wrist_3_joint"
      ],
      "right": [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
      ]
    }
  },
  "multi_panda_with_allegro": {
    "hands": {
      "left": [
        "joint_12_0",
        "joint_1_0",
        "joint_13_0",
        "joint_5_0",
        "joint_9_0",
        "joint_2_0",
        "joint_14_0",
        "joint_6_0",
        "joint_10_0"
      ],
      "right": [
        "multi_joint_12_0",
        "multi_joint_1_0",
        "multi_joint_13_0",
        "multi_joint_5_0",
        "multi_joint_9_0",
        "multi_joint_2_0",
        "multi_joint_14_0",
        "multi_joint_6_0",
        "multi_joint_10_0"
      ]
    },
    "arms": {
      "left": [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7"
      ],
      "right": [
        "multi_panda_joint1",
        "multi_panda_joint2",
        "multi_panda_joint3",
        "multi_panda_joint4",
        "multi_panda_joint5",
        "multi_panda_joint6",
        "multi_panda_joint7"
      ]
    }
  },
  "multi_jaka_zu7_dexhand021_with_flange": {
    "hands": {
      "left": [
        "l_f_joint1_1",
        "l_f_joint2_1",
        "l_f_joint3_1",
        "l_f_joint4_1",
        "l_f_joint5_1",
        "l_f_joint1_2",
        "l_f_joint2_2",
        "l_f_joint3_2",
        "l_f_joint4_2",
        "l_f_joint5_2",
        "l_f_joint1_3",
        "l_f_joint2_3",
        "l_f_joint3_3",
        "l_f_joint4_3",
        "l_f_joint5_3",
        "l_f_joint1_4",
        "l_f_joint2_4",
        "l_f_joint3_4",
        "l_f_joint4_4",
        "l_f_joint5_4"
      ],
      "right": [
        "r_f_joint1_1",
        "r_f_joint2_1",
        "r_f_joint3_1",
        "r_f_joint4_1",
        "r_f_joint5_1",
        "r_f_joint1_2",
        "r_f_joint2_2",
        "r_f_joint3_2",
        "r_f_joint4_2",
        "r_f_joint5_2",
        "r_f_joint1_3",
        "r_f_joint2_3",
        "r_f_joint3_3",
        "r_f_joint4_3",
        "r_f_joint5_3",
        "r_f_joint1_4",
        "r_f_joint2_4",
        "r_f_joint3_4",
        "r_f_joint4_4",
        "r_f_joint5_4"
      ]
    },
    "arms": {
      "left": [
        "l_joint_1",
        "l_joint_2",
        "l_joint_3",
        "l_joint_4",
        "l_joint_5",
        "l_joint_6"
      ],
      "right": [
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "joint_5",
        "joint_6"
      ]
    }
  }
}
