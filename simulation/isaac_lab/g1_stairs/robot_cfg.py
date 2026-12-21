"""Unitree G1 29-DoF asset of the stair task.

Unitree's official 29-DoF USD with the PD gains of Unitree's deployed
velocity controller (hips 100/2, knees 150/4, ankles 40/2, waist 200/5,
upper body 40/10).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG, UnitreeUsdFileCfg

UNITREE_MODEL_ROOT = Path(os.environ.get("UNITREE_MODEL_ROOT", "/workspace/unitree_model"))
G1_29DOF_USD = UNITREE_MODEL_ROOT / "G1" / "29dof" / "usd" / "g1_29dof_rev_1_0" / "g1_29dof_rev_1_0.usd"

G1_STAIRS_ROBOT_CFG = copy.deepcopy(UNITREE_G1_29DOF_CFG)
G1_STAIRS_ROBOT_CFG.spawn = UnitreeUsdFileCfg(
    usd_path=str(G1_29DOF_USD),
)

# Unitree's shipped G1 29-DoF deployment YAML commands these nominal gains
# on the physical robot. Current upstream simulation source lowered the arm
# derivative gains to 1.0 without changing the deployed policy/controller
# contract. This plant therefore pins the complete nominal PD gain
# map explicitly instead of inheriting that drift.
G1_STAIRS_ROBOT_CFG.actuators["N7520-14.3"].stiffness = {
    ".*_hip_.*": 100.0,
    "waist_yaw_joint": 200.0,
}
G1_STAIRS_ROBOT_CFG.actuators["N7520-14.3"].damping = {
    ".*_hip_.*": 2.0,
    "waist_yaw_joint": 5.0,
}

G1_STAIRS_ROBOT_CFG.actuators["N7520-22.5"].stiffness = {
    ".*_hip_roll_.*": 100.0,
    ".*_knee_.*": 150.0,
}
G1_STAIRS_ROBOT_CFG.actuators["N7520-22.5"].damping = {
    ".*_hip_roll_.*": 2.0,
    ".*_knee_.*": 4.0,
}

G1_STAIRS_ROBOT_CFG.actuators["N5020-16"].stiffness = {
    ".*_shoulder_.*": 40.0,
    ".*_elbow_.*": 40.0,
    ".*_wrist_roll.*": 40.0,
    ".*_ankle_.*": 40.0,
    "waist_.*_joint": 200.0,
}
G1_STAIRS_ROBOT_CFG.actuators["N5020-16"].damping = {
    ".*_shoulder_.*": 10.0,
    ".*_elbow_.*": 10.0,
    ".*_wrist_roll.*": 10.0,
    ".*_ankle_.*": 2.0,
    "waist_.*_joint": 5.0,
}

G1_STAIRS_ROBOT_CFG.actuators["W4010-25"].stiffness = 40.0
G1_STAIRS_ROBOT_CFG.actuators["W4010-25"].damping = 10.0
