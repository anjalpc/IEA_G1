"""Isaac Lab overrides for fixed-start G1 stair-ascent training.

This deliberately reuses Unitree's pinned G1 velocity environment. Import it
only after Isaac Lab's AppLauncher has started the simulation application.
"""

from __future__ import annotations

import copy
import importlib

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .contracts import (
    BODY_JOINTS,
    FIXED_FORWARD_COMMAND_MPS,
    NOMINAL_RISER_HEIGHT_M,
)
from .isaac_terrain import ThreeStepStairsCfg
from .robot_cfg import G1_STAIRS_ROBOT_CFG
from . import footstep_rewards
from . import terrain_observations
from . import footstep_live


_UPSTREAM = importlib.import_module(
    "unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg"
)

# Isaac Lab @configclass fields are instance attributes after decoration.
# Keep one upstream environment instance as the immutable template for
# scene, command, and reward terms that we deep-copy below.
_UPSTREAM_CFG = _UPSTREAM.RobotEnvCfg()

COURSE_SIZE = (5.75, 1.2)
STAIR_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=COURSE_SIZE,
    border_width=1.0,
    num_rows=8,
    num_cols=16,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "three_step_ascent": ThreeStepStairsCfg(
            proportion=1.0,
            size=COURSE_SIZE,
            # Begin with the exact thesis staircase. The 5–20 cm
            # curriculum will be introduced only after the nominal task
            # passes its smoke and evaluation gates.
            riser_height_range=(
                NOMINAL_RISER_HEIGHT_M,
                NOMINAL_RISER_HEIGHT_M,
            ),
            tread_depth=0.25,
            step_count=3,
            approach_length=2.0,
            platform_length=3.0,
            start_clearance=1.0,
        )
    },
)


@configclass
class StairSceneCfg(_UPSTREAM.RobotSceneCfg):
    """Unitree G1 scene using the exact nominal three-step terrain."""

    terrain = copy.deepcopy(_UPSTREAM_CFG.scene.terrain)
    terrain.terrain_generator = STAIR_TERRAIN_CFG
    terrain.max_init_terrain_level = 0

    # Project-owned mode-5 G1 asset. Keep the upstream actuator, initial-state,
    # SDK-joint, and limit configuration, but load the pinned unitree_ros URDF
    # instead of Unitree RL Lab's placeholder model path.
    robot = G1_STAIRS_ROBOT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    # Visual-only material for clearer evaluation recordings.
    # Collision geometry remains unchanged.
    terrain.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.34, 0.36, 0.39),
        roughness=0.82,
        metallic=0.0,
    )


@configclass
class StairActionsCfg(_UPSTREAM.ActionsCfg):
    """Control the 29 mode-5 body joints, never the BrainCo fingers."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(BODY_JOINTS),
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class StairObservationsCfg(_UPSTREAM.ObservationsCfg):
    """Expose local stair heights to both actor and privileged critic."""

    @configclass
    class PolicyCfg(_UPSTREAM.ObservationsCfg.PolicyCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            history_length=1,
        )

        stair_geometry = ObsTerm(
            func=terrain_observations.stair_geometry,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "foot_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                ),
            },
            clip=(-1.0, 1.0),
            history_length=1,
        )

        # Dynamically enabled only for reference-conditioned experiments.
        reference_joint_position_error = None
        reference_joint_velocity_error = None
        reference_phase = None
        reference_root_position_error = None
        reference_root_orientation_error = None
        reference_root_linear_velocity_error = None
        reference_root_angular_velocity_error = None
        planned_footsteps = None

        def __post_init__(self):
            super().__post_init__()

            # Do not apply one history length to every observation term.
            # Keep five frames of proprioception, but only the current
            # terrain scan.
            self.history_length = None
            self.flatten_history_dim = True
            self.enable_corruption = False

            self.base_ang_vel.history_length = 5
            self.projected_gravity.history_length = 5
            self.velocity_commands.history_length = 5
            self.joint_pos_rel.history_length = 5
            self.joint_vel_rel.history_length = 5
            self.last_action.history_length = 5
            self.last_action.clip = (-5.0, 5.0)
            self.height_scan.history_length = 1
            self.stair_geometry.history_length = 1

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(_UPSTREAM.ObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
            history_length=1,
        )

        stair_geometry = ObsTerm(
            func=terrain_observations.stair_geometry,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "foot_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                ),
            },
            clip=(-1.0, 1.0),
            history_length=1,
        )

        # Dynamically enabled only for reference-conditioned experiments.
        reference_joint_position_error = None
        reference_joint_velocity_error = None
        reference_phase = None
        reference_root_position_error = None
        reference_root_orientation_error = None
        reference_root_linear_velocity_error = None
        reference_root_angular_velocity_error = None
        planned_footsteps = None

        def __post_init__(self):
            super().__post_init__()

            # Privileged critic keeps five frames of proprioception and
            # linear velocity, but only the current terrain scan.
            self.history_length = None
            self.flatten_history_dim = True

            self.base_lin_vel.history_length = 5
            self.base_ang_vel.history_length = 5
            self.projected_gravity.history_length = 5
            self.velocity_commands.history_length = 5
            self.joint_pos_rel.history_length = 5
            self.joint_vel_rel.history_length = 5
            self.last_action.history_length = 5
            self.last_action.clip = (-5.0, 5.0)
            self.height_scan.history_length = 1
            self.stair_geometry.history_length = 1

    critic: CriticCfg = CriticCfg()


@configclass
class StairCommandsCfg(_UPSTREAM.CommandsCfg):
    """Use one deterministic forward command during nominal learning."""

    base_velocity = copy.deepcopy(_UPSTREAM_CFG.commands.base_velocity)
    base_velocity.ranges.lin_vel_x = (
        FIXED_FORWARD_COMMAND_MPS,
        FIXED_FORWARD_COMMAND_MPS,
    )
    base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    base_velocity.limit_ranges = copy.deepcopy(base_velocity.ranges)
    base_velocity.rel_standing_envs = 0.0
    base_velocity.rel_heading_envs = 0.0
    base_velocity.heading_command = False


@configclass
class StairEventsCfg(_UPSTREAM.EventCfg):
    """Begin with a deterministic pose and no pushes or broad randomization."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    reference_state_reset = None
    footstep_reset = None

    base_external_force_torque = None
    physics_material = None
    add_base_mass = None
    push_robot = None


@configclass
class StairCurriculumCfg(_UPSTREAM.CurriculumCfg):
    """Disable all curricula during the exact nominal training phase."""

    terrain_levels = None
    lin_vel_cmd_levels = None


@configclass
class FootstepRewardsCfg:
    """Reward catalogue of the planned-footstep method.

    The experiment YAML (reward_experiment.rewards.stage_plan) selects the
    active subset and its weights; reward_runtime sets every other term to
    None. Term order is the manager order: keep it when editing.
    """

    # Unitree's own velocity-tracking objective and terrain-compatible
    # regularisers (unitree_rl_lab 4960b84), weights from the config.
    track_lin_vel_xy = copy.deepcopy(_UPSTREAM_CFG.rewards.track_lin_vel_xy)
    track_ang_vel_z = copy.deepcopy(_UPSTREAM_CFG.rewards.track_ang_vel_z)
    alive = copy.deepcopy(_UPSTREAM_CFG.rewards.alive)
    upright = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Pelvis roll/pitch as Unitree's base_angular_velocity, plus yaw
    # relative to the command (patch 39).
    base_angular_velocity = RewTerm(func=footstep_rewards.body_rate_l2, weight=-0.05)
    joint_vel = copy.deepcopy(_UPSTREAM_CFG.rewards.joint_vel)
    joint_acc = copy.deepcopy(_UPSTREAM_CFG.rewards.joint_acc)
    action_rate = copy.deepcopy(_UPSTREAM_CFG.rewards.action_rate)
    dof_pos_limits = copy.deepcopy(_UPSTREAM_CFG.rewards.dof_pos_limits)
    energy = copy.deepcopy(_UPSTREAM_CFG.rewards.energy)
    joint_deviation_arms = copy.deepcopy(_UPSTREAM_CFG.rewards.joint_deviation_arms)
    joint_deviation_waists = copy.deepcopy(_UPSTREAM_CFG.rewards.joint_deviation_waists)
    joint_deviation_legs = copy.deepcopy(_UPSTREAM_CFG.rewards.joint_deviation_legs)
    gait = copy.deepcopy(_UPSTREAM_CFG.rewards.gait)
    feet_slide = copy.deepcopy(_UPSTREAM_CFG.rewards.feet_slide)
    undesired_contacts = copy.deepcopy(_UPSTREAM_CFG.rewards.undesired_contacts)

    # Planned-footstep terms (footstep_rewards), weights from the config.
    footstep_acquisition = RewTerm(func=footstep_rewards.cached_acquisition, weight=1.0)
    clock_swing_motion = RewTerm(func=footstep_rewards.cached_directed_swing, weight=1.0)
    footstep_target_progress = RewTerm(func=footstep_rewards.cached_net_progress, weight=1.0)
    footstep_clearance_progress = RewTerm(
        func=footstep_rewards.cached_clearance_progress, weight=1.0
    )
    footstep_failure_termination = RewTerm(
        func=footstep_rewards.cached_failure_event, weight=-1.0
    )
    footstep_stall_termination = RewTerm(func=footstep_rewards.cached_stall_event, weight=-1.0)
    clock_stance_support = RewTerm(func=footstep_rewards.cached_stance_support, weight=1.0)
    uncommanded_yaw = RewTerm(func=footstep_rewards.cached_yaw_drift, weight=-1.0)
    swing_clearance = RewTerm(func=footstep_rewards.cached_swing_clearance, weight=1.0)
    off_beat_step = RewTerm(func=footstep_rewards.cached_off_beat_step, weight=-1.0)
    landing_impact = RewTerm(func=footstep_rewards.cached_landing_impact, weight=-1.0)
    # Patch 64: crouch off the stair plan.
    stance_knee_bend = RewTerm(func=footstep_rewards.cached_stance_knee_bend, weight=-1.0)
    # Patch 71: pelvis pitch beyond 3 deg on level ground.
    level_pitch = RewTerm(func=footstep_rewards.cached_level_pitch, weight=-1.0)
    # Patch 73: stance toe-out beyond 5 deg on level ground.
    level_foot_yaw = RewTerm(func=footstep_rewards.cached_level_foot_yaw, weight=-1.0)
    foot_stumble = RewTerm(
        func=footstep_rewards.foot_stumble,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
            # Patch 99: None keeps Unitree's 4x rule; set from
            # reward_parameters.foot_stumble.horizontal_threshold_n.
            "horizontal_threshold_n": None,
        },
    )
    residual_magnitude = RewTerm(func=footstep_rewards.residual_magnitude, weight=-1.0)
    # Unitree feet_clearance parameters (unitree_rl_lab 4960b84), flat only.
    flat_feet_clearance = RewTerm(
        func=footstep_rewards.flat_feet_clearance,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
        },
    )


@configclass
class StairEnvCfg(_UPSTREAM.RobotEnvCfg):
    """Deterministic training configuration for the nominal staircase."""

    scene: InteractiveSceneCfg = StairSceneCfg(num_envs=4096, env_spacing=6.0)
    observations: StairObservationsCfg = StairObservationsCfg()
    actions: StairActionsCfg = StairActionsCfg()
    commands: StairCommandsCfg = StairCommandsCfg()
    rewards: FootstepRewardsCfg = FootstepRewardsCfg()
    events: StairEventsCfg = StairEventsCfg()
    curriculum: StairCurriculumCfg = StairCurriculumCfg()
    near_riser_snapshot_path: str | None = None
    footstep_progress_diagnostic: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 18.0


@configclass
class StairPlayEnvCfg(StairEnvCfg):
    """Small rendered configuration for cloud smoke tests and evaluation."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 16


@configclass
class FootstepEnvCfg(StairEnvCfg):
    """Isolated footstep observation diagnostic; PPO remains blocked.

    Observation callback owns a policy-step gate, but can mutate footstep state.
    Do not enable PPO rewards until pre-reward lifecycle is established.
    """

    flat_ground_footsteps: bool = False
    # Rolling gait clock for flat tiles (footstep_clock.validate_clock_cfg);
    # set from the experiment YAML by training and replay. None = off.
    footstep_clock: dict | None = None
    # Patch 82: domain_randomization.validate_domain_cfg output; None = off.
    domain_randomization: dict | None = None

    def __post_init__(self):
        super().__post_init__()
        from . import footstep_phase_observation

        # Appended after the pretrained 480-D prefix and 192 terrain channels.
        # Both actor and critic use the same assigned targets and gait clock.
        for group in (self.observations.policy, self.observations.critic):
            group.planned_footsteps = ObsTerm(
                func=footstep_phase_observation.planned_footsteps_with_phase,
                history_length=1,
            )
        self.events.footstep_reset = EventTerm(
            func=footstep_phase_observation.reset_footsteps_with_phase,
            mode="reset",
        )
        # Patch 82: stair position belief error, drawn before the walk-in uses it.
        from . import domain_randomization
        self.events.stair_belief_reset = EventTerm(
            func=domain_randomization.reset_stair_belief, mode="reset")
        # Patch 76: walk in, stop, then climb (no-op unless footstep_clock.walk_in).
        from . import walk_in
        self.events.walk_in_reset = EventTerm(func=walk_in.reset_walk_in, mode="reset")
        from isaaclab.managers import TerminationTermCfg as DoneTerm
        from . import footstep_live_progress

        # Flat envs use the full joystick range; leaving the tile ends the
        # episode as a time-out instead of walking into stairs or off the edge.
        self.terminations.course_exit = DoneTerm(
            func=footstep_live_progress.course_exit, time_out=True,
        )
        # Stair envs that leave the corridor or turn away fail (penalised),
        # so avoiding the stairs is never cheaper than attempting them.
        self.terminations.stair_course_escape = DoneTerm(
            func=footstep_live_progress.stair_course_escape,
        )
        # Stair envs must keep advancing the plan (no inching/standing).
        self.terminations.stair_target_stall = DoneTerm(
            func=footstep_live_progress.stair_target_stall,
        )


@configclass
class FootstepPlayEnvCfg(FootstepEnvCfg):
    """Small separate environment for non-training runtime checks."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 16


@configclass
class FlatFootstepEnvCfg(FootstepEnvCfg):
    """Isolated zero-riser footstep diagnostic; not yet PPO-qualified."""

    flat_ground_footsteps: bool = True

    def __post_init__(self):
        super().__post_init__()
        generator = copy.deepcopy(self.scene.terrain.terrain_generator)
        terrain = generator.sub_terrains["three_step_ascent"]
        terrain.riser_height_range = (0.0, 0.0)
        terrain.riser_heights = (0.0,)
        self.scene.terrain.terrain_generator = generator


@configclass
class FlatFootstepPlayEnvCfg(FlatFootstepEnvCfg):
    """Small zero-riser environment for runtime diagnostics."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 16
