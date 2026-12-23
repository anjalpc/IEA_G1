"""Flat walking task: Unitree's G1 velocity task with a gait clock, commands
that practise turning, starts and stops, and accurate speed tracking.

Import only after Isaac Lab's AppLauncher has started.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..g1_stairs.robot_cfg import G1_STAIRS_ROBOT_CFG
from . import mdp

_UPSTREAM = importlib.import_module(
    "unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg"
)
UNITREE_ONNX = str(Path(os.environ.get("UNITREE_RL_LAB_ROOT", "/workspace/unitree_rl_lab"))
                   / "deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx")
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
TRUNK = ["pelvis", "torso_link"]          # the head camera sits on the torso


@configclass
class WalkCommandsCfg:
    base_velocity = mdp.WalkCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 6.0),
        rel_standing_envs=0.0,                        # standing is one of the shares
        heading_command=False,
        debug_vis=False,
        # Not sampled (see shares); documents the trained limits.
        ranges=mdp.WalkCommandCfg.Ranges(
            lin_vel_x=(-0.4, 1.1), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-0.8, 0.8)),
    )


@configclass
class WalkObservationsCfg(_UPSTREAM.ObservationsCfg):
    """Unitree's observations with the gait clock appended last."""

    @configclass
    class PolicyCfg(_UPSTREAM.ObservationsCfg.PolicyCfg):
        last_action = ObsTerm(func=mdp.last_action)
        gait_clock = ObsTerm(func=mdp.gait_clock)

    @configclass
    class CriticCfg(_UPSTREAM.ObservationsCfg.CriticCfg):
        gait_clock = ObsTerm(func=mdp.gait_clock)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class WalkRewardsCfg(_UPSTREAM.RewardsCfg):
    """Unitree's rewards. Its own tracking terms stay as the broad pull; they
    pay 85 % at 0.2 rad/s turn error, so narrow terms on the cycle mean are
    added. Its 0.8 s gait term is replaced by our clock."""

    gait = RewTerm(func=mdp.follow_clock, weight=0.5, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)})
    # Unitree's term pays 92 % for a foot that never leaves the ground, so slow
    # walking had 1 cm of space under the sole (20261222 calm run). A fixed 3 cm
    # made short steps land at 0.33 m/s, Unitree's 0.21 (20261222 feet run).
    feet_clearance = RewTerm(func=mdp.lifts_feet, weight=2.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True)})
    hard_landing = RewTerm(func=mdp.hard_landing, weight=-20.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True)})
    # Four times Unitree's: 3.5 deg of back lean at speed. The action change
    # stays at Unitree's -0.05: twice that taught the policy to repeat its own
    # last action until the output ran away (20261222 soft run).
    flat_orientation_l2 = RewTerm(func=mdp.body_tilt, weight=-20.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=TRUNK)})
    # With the pelvis alone in these two terms the rocking moved into the torso:
    # 6.9 deg to the side with every step, Unitree 3.5 (20261223 final2 run).
    base_angular_velocity = RewTerm(func=mdp.body_sway, weight=-1.5, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=TRUNK)})
    # Twice Unitree's: upper arms and wrists were turned out by up to 7 deg more.
    joint_deviation_arms = RewTerm(func=_UPSTREAM.mdp.joint_deviation_l1, weight=-0.2, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*"])})
    # With a width of 0.15 a steady creep of 1 cm/s cost under 1 % (20261223
    # steady run: 11 cm off the spot in 9 s of turning, up to 0.7 deg/s sideways).
    # Weight 2 with 0.05 and 0.03 fixed that, but its ups and downs after pushes
    # drowned the arm and lean costs (20261223 accurate run).
    track_cycle_velocity = RewTerm(func=mdp.track_cycle_velocity, weight=1.5, params={"std": 0.07})
    track_cycle_turn = RewTerm(func=mdp.track_cycle_turn, weight=1.5, params={"std": 0.04})
    # -0.5 cost only 0.011 per second in the first run (20261222 gate, model
    # 1499): the knees went 6 degrees straighter and the walk looked stiff.
    differs_from_unitree = RewTerm(func=mdp.differs_from_unitree, weight=-10.0, params={"onnx_path": UNITREE_ONNX})


@configclass
class WalkEventsCfg(_UPSTREAM.EventCfg):
    """Unitree's randomisation (mass, pushes) with friction per robot and the
    BrainCo hands: 0.39 kg each (URDF) against about 0.17 kg of rubber hand."""

    physics_material = EventTerm(func=mdp.friction_per_robot, mode="startup",
                                 params={"friction_range": (0.3, 1.0)})
    push_robot = EventTerm(func=mdp.push, mode="interval", interval_range_s=(5.0, 5.0),
                           params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})
    hand_mass = EventTerm(func=_UPSTREAM.mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_wrist_yaw_link"),
        "mass_distribution_params": (0.0, 0.3), "operation": "add"})


@configclass
class WalkCurriculumCfg:
    """None: the command term widens its own turn and sideways ranges."""


@configclass
class WalkEnvCfg(_UPSTREAM.RobotEnvCfg):
    observations: WalkObservationsCfg = WalkObservationsCfg()
    commands: WalkCommandsCfg = WalkCommandsCfg()
    rewards: WalkRewardsCfg = WalkRewardsCfg()
    events: WalkEventsCfg = WalkEventsCfg()
    curriculum: WalkCurriculumCfg = WalkCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = G1_STAIRS_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.37, 0.40))
        self.scene.height_scanner = None


def nominal(cfg: WalkEnvCfg) -> None:
    """Perfect world for tests: no randomisation, pushes or sensor noise."""
    for name in ("physics_material", "add_base_mass", "hand_mass", "push_robot"):
        setattr(cfg.events, name, None)
    cfg.observations.policy.enable_corruption = False
