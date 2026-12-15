"""Physical navigation operating and deployment limits."""
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
nav = yaml.safe_load((BASE / "g1_gait_yaw_030_navigation.yaml").read_text())
adapter = yaml.safe_load((BASE / "g1_yaw_probe_030_adapter.yaml").read_text())
controller = nav["controller_server"]["ros__parameters"]["FollowPath"]
hard = adapter["g1_navigation_command_adapter"]["ros__parameters"]
FORWARD = float(controller["max_vel_x"])
YAW = float(controller["max_vel_theta"])
HARD_FORWARD = float(hard["max_forward_mps"])
HARD_YAW = float(hard["max_yaw_rate_rps"])
