#!/usr/bin/env python3
"""Train the registered G1 stair task with structured metrics."""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import shutil
import sys

from isaaclab.app import AppLauncher


UNITREE_RL_ROOT = Path(os.environ["UNITREE_RL_LAB_ROOT"])
RSL_RL_SCRIPTS = UNITREE_RL_ROOT / "scripts" / "rsl_rl"
sys.path.insert(0, str(RSL_RL_SCRIPTS))
import cli_args  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int)
parser.add_argument("--task", required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> None:
    import gymnasium as gym
    import rsl_rl.runners.on_policy_runner as on_policy_runner_module
    from rsl_rl.runners import OnPolicyRunner

    import unitree_rl_lab.tasks  # noqa: F401
    import simulation.isaac_lab.g1_stairs.register  # noqa: F401

    from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from unitree_rl_lab.utils.export_deploy_cfg import (
        export_deploy_cfg as unitree_export_deploy_cfg,
    )
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

    from simulation.isaac_lab.g1_stairs.evaluation.isaac_training_metrics import (
        InstrumentedRslRlVecEnvWrapper,
        MetricsOnPolicyRunnerMixin,
    )

    from simulation.isaac_lab.g1_stairs.deployment_export import (
        export_deploy_cfg_compatible,
    )

    from simulation.isaac_lab.g1_stairs.policy_initialization import (
        initialize_actor_from_rsl_rl_checkpoint,
        initialize_actor_from_unitree_onnx,
        initialize_zero_residual_actor,
    )

    metrics_dir_value = os.environ.get("IEA_G1_METRICS_DIR")
    run_id = os.environ.get("IEA_G1_RUN_ID")
    resolved_config_value = os.environ.get("IEA_G1_RESOLVED_CONFIG")
    if not metrics_dir_value or not run_id or not resolved_config_value:
        raise RuntimeError(
            "IEA_G1_METRICS_DIR, IEA_G1_RUN_ID, and "
            "IEA_G1_RESOLVED_CONFIG are required"
        )

    from simulation.isaac_lab.g1_stairs.register import FOOTSTEP_TASK_ID

    env_cfg = parse_env_cfg(
        args.task,
        device=args.device,
        num_envs=args.num_envs,
        use_fabric=True,
        entry_point_key="env_cfg_entry_point",
    )
    env_cfg.seed = args.seed

    from simulation.isaac_lab.g1_stairs.reward_runtime import (
        apply_resolved_rewards,
        load_resolved_config,
    )

    resolved_config = load_resolved_config(Path(resolved_config_value))

    from simulation.isaac_lab.g1_stairs.runtime_contract import (
        reject_archived_pre_specialist_runtime,
    )

    reject_archived_pre_specialist_runtime(resolved_config)

    from simulation.isaac_lab.g1_stairs.specialist_runtime import (
        apply_specialist_runtime,
    )

    specialist_summary = apply_specialist_runtime(
        env_cfg,
        resolved_config,
    )
    if specialist_summary is not None:
        print(
            "[INFO] Specialist stair runtime:",
            specialist_summary,
            flush=True,
        )

    observations_cfg = resolved_config.get(
        "observations",
        {},
    )

    # Stage 8 diagnostic only: first two targets are fixed until physical
    # contact progression is independently verified. Do not train with it yet.
    if bool(observations_cfg.get("planned_footsteps_diagnostic", False)):
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.managers import EventTermCfg as EventTerm
        from simulation.isaac_lab.g1_stairs import footstep_live

        env_cfg.observations.policy.planned_footsteps = ObsTerm(
            func=footstep_live.planned_footstep_targets,
            history_length=1,
        )
        env_cfg.events.footstep_reset = EventTerm(
            func=footstep_live.reset_footsteps,
            mode="reset",
        )
        print("[INFO] Footstep observation: diagnostic, no advancement", flush=True)

    if observations_cfg.get(
        "actor_height_scan",
        True,
    ) is False:
        env_cfg.observations.policy.height_scan = None

        print(
            "[INFO] Actor height_scan: disabled",
            flush=True,
        )

    terrain_cfg = resolved_config.get("terrain", {})
    if "riser_heights_m" in terrain_cfg:
        values = terrain_cfg["riser_heights_m"]

        if (
            not isinstance(values, (list, tuple))
            or len(values) < 1
        ):
            raise ValueError(
                "terrain.riser_heights_m must contain at least one height"
            )

        riser_heights_m = tuple(float(value) for value in values)
        if any(
            value < 0.0 or value > 0.20
            for value in riser_heights_m
        ):
            raise ValueError(
                "terrain.riser_heights_m values must be in [0.0, 0.20]"
            )

        if any(
            right <= left
            for left, right in zip(
                riser_heights_m,
                riser_heights_m[1:],
            )
        ):
            raise ValueError(
                "terrain.riser_heights_m must be strictly increasing"
            )

        terrain_generator = (
            env_cfg.scene.terrain.terrain_generator
        )
        stair_cfg = (
            terrain_generator
            .sub_terrains["three_step_ascent"]
        )

        terrain_generator.num_rows = len(riser_heights_m)
        stair_cfg.riser_heights = riser_heights_m
        stair_cfg.difficulty_bins = len(riser_heights_m)

        curriculum_cfg = terrain_cfg.get("curriculum", {})
        if curriculum_cfg is None:
            curriculum_cfg = {}
        if not isinstance(curriculum_cfg, dict):
            raise ValueError("terrain.curriculum must be a mapping")

        curriculum_enabled = bool(
            curriculum_cfg.get("enabled", False)
        )
        if curriculum_cfg.get("type", "clean_climb") != "clean_climb":
            raise ValueError("terrain.curriculum.type must be clean_climb")
        clean_climb = curriculum_cfg.get("type") == "clean_climb"
        if clean_climb and not curriculum_enabled:
            raise ValueError(
                "terrain.curriculum.type clean_climb needs enabled: true"
            )
        if clean_climb:
            # Patch 57: per-env clean-climb curriculum with fixed role shares
            # (terrain_curriculum.clean_climb_levels). The clean-climb events
            # come from the rolling gait clock.
            if not (resolved_config.get("footstep_clock") or {}).get(
                "enabled", False
            ):
                raise ValueError(
                    "terrain.curriculum.type clean_climb needs footstep_clock"
                )
            from isaaclab.managers import CurriculumTermCfg
            from simulation.isaac_lab.g1_stairs import (
                terrain_curriculum,
            )

            clean_params = terrain_curriculum.validate_clean_climb_cfg(
                curriculum_cfg, riser_heights_m
            )
            terrain_generator.curriculum = True
            # Levels are set by the term at the first reset.
            env_cfg.scene.terrain.max_init_terrain_level = 0
            env_cfg.curriculum.terrain_levels = CurriculumTermCfg(
                func=terrain_curriculum.clean_climb_levels,
                params=clean_params,
            )
        elif curriculum_enabled:
            if len(riser_heights_m) < 2:
                raise ValueError(
                    "terrain curriculum requires at least two riser heights"
                )
            terrain_generator.curriculum = True

            initial_max_level = int(
                curriculum_cfg.get("initial_max_level", 1)
            )
            if not 0 <= initial_max_level < len(riser_heights_m):
                raise ValueError(
                    "terrain.curriculum.initial_max_level must index "
                    "terrain.riser_heights_m"
                )
            env_cfg.scene.terrain.max_init_terrain_level = (
                initial_max_level
            )

            from isaaclab.managers import CurriculumTermCfg
            from simulation.isaac_lab.g1_stairs import (
                terrain_curriculum,
            )

            env_cfg.curriculum.terrain_levels = CurriculumTermCfg(
                func=terrain_curriculum.stair_platform_levels,
                params={
                    "platform_margin_m": float(
                        curriculum_cfg.get(
                            "platform_margin_m", 0.10
                        )
                    ),
                    "minimum_upright_gravity_z": float(
                        curriculum_cfg.get(
                            "minimum_upright_gravity_z", 0.75
                        )
                    ),
                    "minimum_base_clearance_m": float(
                        curriculum_cfg.get(
                            "minimum_base_clearance_m", 0.55
                        )
                    ),
                    "require_episode_success": bool(
                        curriculum_cfg.get(
                            "require_strict_success_for_promotion", False
                        )
                    ),
                },
            )
        else:
            terrain_generator.curriculum = (
                len(riser_heights_m) > 1
            )
            env_cfg.scene.terrain.max_init_terrain_level = (
                len(riser_heights_m) - 1
            )

        print(
            "[INFO] Exact training riser heights m:",
            riser_heights_m,
            flush=True,
        )
        if clean_climb:
            print(
                "[INFO] Clean-climb curriculum (roles flat/review/frontier "
                "1/1/2 of 4):",
                env_cfg.curriculum.terrain_levels.params,
                flush=True,
            )
        elif curriculum_enabled:
            print(
                "[INFO] Stair terrain curriculum:",
                {
                    "initial_max_level": initial_max_level,
                    **env_cfg.curriculum.terrain_levels.params,
                },
                flush=True,
            )
        print(
            "[INFO] Stair difficulty_bins:",
            stair_cfg.difficulty_bins,
            flush=True,
        )

    elif "riser_height_range_m" in terrain_cfg:
        values = terrain_cfg[
            "riser_height_range_m"
        ]

        if (
            not isinstance(values, (list, tuple))
            or len(values) != 2
        ):
            raise ValueError(
                "terrain.riser_height_range_m "
                "must contain [min, max]"
            )

        riser_min_m = float(values[0])
        riser_max_m = float(values[1])

        if not (
            0.0
            < riser_min_m
            <= riser_max_m
            <= 0.20
        ):
            raise ValueError(
                "terrain.riser_height_range_m must satisfy "
                "0 < min <= max <= 0.20"
            )

        terrain_generator = (
            env_cfg.scene.terrain.terrain_generator
        )

        stair_cfg = (
            terrain_generator
            .sub_terrains["three_step_ascent"]
        )

        stair_cfg.riser_heights = None
        stair_cfg.riser_height_range = (
            riser_min_m,
            riser_max_m,
        )

        stair_cfg.difficulty_bins = int(
            terrain_generator.num_rows
        )

        terrain_generator.curriculum = True

        env_cfg.scene.terrain.max_init_terrain_level = (
            terrain_generator.num_rows - 1
        )

        print(
            "[INFO] Stair riser_height_range_m:",
            (riser_min_m, riser_max_m),
            flush=True,
        )

        print(
            "[INFO] Stair difficulty_bins:",
            stair_cfg.difficulty_bins,
            flush=True,
        )

    elif "riser_height_m" in terrain_cfg:
        riser_height_m = float(terrain_cfg["riser_height_m"])

        if not 0.0 < riser_height_m <= 0.20:
            raise ValueError(
                "terrain.riser_height_m must be in (0.0, 0.20]"
            )

        stair_cfg = (
            env_cfg.scene.terrain.terrain_generator
            .sub_terrains["three_step_ascent"]
        )
        stair_cfg.riser_heights = None
        stair_cfg.riser_height_range = (
            riser_height_m,
            riser_height_m,
        )

        print(
            "[INFO] Stair riser_height_m:",
            riser_height_m,
            flush=True,
        )

    if "step_count" in terrain_cfg:
        step_count = int(terrain_cfg["step_count"])

        if not 1 <= step_count <= 3:
            raise ValueError(
                "terrain.step_count must be between 1 and 3"
            )

        stair_cfg = (
            env_cfg.scene.terrain.terrain_generator
            .sub_terrains["three_step_ascent"]
        )
        stair_cfg.step_count = step_count

        print(
            "[INFO] Stair step_count:",
            step_count,
            flush=True,
        )

    if "tread_depth_m" in terrain_cfg:
        tread_depth_m = float(
            terrain_cfg["tread_depth_m"]
        )

        if not 0.15 <= tread_depth_m <= 0.40:
            raise ValueError(
                "terrain.tread_depth_m must be "
                "in [0.15, 0.40]"
            )

        stair_cfg = (
            env_cfg.scene.terrain.terrain_generator
            .sub_terrains["three_step_ascent"]
        )

        stair_cfg.tread_depth = (
            tread_depth_m
        )

        print(
            "[INFO] Stair tread_depth_m:",
            tread_depth_m,
            flush=True,
        )

    reset_cfg = resolved_config.get("reset_randomization", {})
    if reset_cfg is None:
        reset_cfg = {}
    if not isinstance(reset_cfg, dict):
        raise ValueError("reset_randomization must be a mapping")

    if bool(reset_cfg.get("enabled", False)):
        distance_range = reset_cfg.get(
            "distance_before_first_riser_m",
            (0.30, 1.00),
        )
        lateral_range = reset_cfg.get(
            "lateral_offset_m",
            (-0.05, 0.05),
        )
        yaw_range = reset_cfg.get(
            "yaw_offset_rad",
            (-0.0872664626, 0.0872664626),
        )

        for label, values in (
            ("distance_before_first_riser_m", distance_range),
            ("lateral_offset_m", lateral_range),
            ("yaw_offset_rad", yaw_range),
        ):
            if (
                not isinstance(values, (list, tuple))
                or len(values) != 2
            ):
                raise ValueError(
                    f"reset_randomization.{label} must contain [min, max]"
                )

        distance_min, distance_max = (
            float(distance_range[0]),
            float(distance_range[1]),
        )
        lateral_min, lateral_max = (
            float(lateral_range[0]),
            float(lateral_range[1]),
        )
        yaw_min, yaw_max = (
            float(yaw_range[0]),
            float(yaw_range[1]),
        )

        stair_cfg = (
            env_cfg.scene.terrain.terrain_generator
            .sub_terrains["three_step_ascent"]
        )
        nominal_distance = float(stair_cfg.start_clearance)

        if not (0.0 < distance_min <= distance_max <= nominal_distance):
            raise ValueError(
                "reset_randomization distance range must satisfy "
                "0 < min <= max <= stair start_clearance"
            )
        if lateral_min > lateral_max:
            raise ValueError(
                "reset_randomization lateral range must be ordered"
            )
        if yaw_min > yaw_max:
            raise ValueError(
                "reset_randomization yaw range must be ordered"
            )

        # reset_root_state_uniform applies these as offsets from each terrain
        # origin.  The origin is nominally start_clearance metres before the
        # first riser, so positive X shortens that approach distance.
        x_offset_min = nominal_distance - distance_max
        x_offset_max = nominal_distance - distance_min

        env_cfg.events.reset_base.params["pose_range"] = {
            "x": (x_offset_min, x_offset_max),
            "y": (lateral_min, lateral_max),
            "yaw": (yaw_min, yaw_max),
        }

        print(
            "[INFO] Stair reset randomization:",
            {
                "distance_before_first_riser_m": (
                    distance_min,
                    distance_max,
                ),
                "x_offset_m": (x_offset_min, x_offset_max),
                "lateral_offset_m": (lateral_min, lateral_max),
                "yaw_offset_rad": (yaw_min, yaw_max),
            },
            flush=True,
        )

    command_cfg = resolved_config.get("command", {})
    if "forward_velocity_mps" in command_cfg:
        forward_velocity_mps = float(
            command_cfg["forward_velocity_mps"]
        )

        if not 0.0 <= forward_velocity_mps <= 0.50:
            raise ValueError(
                "command.forward_velocity_mps must be in [0.0, 0.50]"
            )

        env_cfg.commands.base_velocity.ranges.lin_vel_x = (
            forward_velocity_mps,
            forward_velocity_mps,
        )

        print(
            "[INFO] Forward command m/s:",
            forward_velocity_mps,
            flush=True,
        )

    if "terrain_split" in command_cfg:
        from simulation.isaac_lab.g1_stairs.footstep_mixing import (
            validate_terrain_split,
        )
        from simulation.isaac_lab.g1_stairs.footstep_command_term import (
            build_terrain_split_command_cfg,
        )

        split = validate_terrain_split(command_cfg["terrain_split"])
        env_cfg.commands.base_velocity = build_terrain_split_command_cfg(
            env_cfg.commands.base_velocity, split,
        )
        print("[INFO] Terrain-split velocity command:", split, flush=True)

    from simulation.isaac_lab.g1_stairs.footstep_clock import validate_clock_cfg

    footstep_clock = validate_clock_cfg(resolved_config.get("footstep_clock"))
    if footstep_clock is not None:
        if not hasattr(env_cfg, "footstep_clock"):
            raise RuntimeError("footstep_clock requires a footstep task")
        env_cfg.footstep_clock = footstep_clock
        print("[INFO] Footstep gait clock:", footstep_clock, flush=True)

    from simulation.isaac_lab.g1_stairs.domain_randomization import (
        apply_domain_randomization, validate_domain_cfg)
    domain = validate_domain_cfg(resolved_config.get("domain_randomization"))
    apply_domain_randomization(env_cfg, domain)
    if domain is not None:
        print("[INFO] Domain randomisation:", domain, flush=True)

    from simulation.isaac_lab.g1_stairs.command_runtime import (
        apply_stair_heading_command,
    )

    heading_summary = apply_stair_heading_command(
        env_cfg,
        resolved_config,
    )
    if heading_summary is not None:
        print(
            "[INFO] Stair heading command:",
            heading_summary,
            flush=True,
        )


    stair_schedule_cfg = command_cfg.get(
        "stair_velocity_schedule",
        {},
    )

    if stair_schedule_cfg.get("enabled", False):
        from simulation.isaac_lab.g1_stairs import (
            terrain_observations,
        )

        schedule_params = {
            "approach_velocity_mps": float(
                stair_schedule_cfg[
                    "approach_velocity_mps"
                ]
            ),
            "stair_velocity_mps": float(
                stair_schedule_cfg[
                    "stair_velocity_mps"
                ]
            ),
            "slowdown_start_distance_m": float(
                stair_schedule_cfg[
                    "slowdown_start_distance_m"
                ]
            ),
            "slowdown_end_distance_m": float(
                stair_schedule_cfg[
                    "slowdown_end_distance_m"
                ]
            ),
            "platform_velocity_mps": float(
                stair_schedule_cfg[
                    "platform_velocity_mps"
                ]
            ),
            "platform_accel_distance_m": float(
                stair_schedule_cfg[
                    "platform_accel_distance_m"
                ]
            ),
            "centerline_gain_s": float(
                stair_schedule_cfg.get(
                    "centerline_gain_s",
                    0.0,
                )
            ),
            "max_lateral_velocity_mps": float(
                stair_schedule_cfg.get(
                    "max_lateral_velocity_mps",
                    0.0,
                )
            ),
            "heading_gain_s": float(
                stair_schedule_cfg.get(
                    "heading_gain_s",
                    0.0,
                )
            ),
            "max_yaw_rate_radps": float(
                stair_schedule_cfg.get(
                    "max_yaw_rate_radps",
                    0.0,
                )
            ),
            "stop_after_ascent_start": bool(
                stair_schedule_cfg.get(
                    "stop_after_ascent_start",
                    False,
                )
            ),
        }

        # Preserve the original three command channels and their five-frame
        # history. Only their values become geometry-conditioned.
        observation_groups = [
            env_cfg.observations.policy,
            env_cfg.observations.critic,
        ]
        for observation_group in observation_groups:
            observation_group.velocity_commands.func = (
                terrain_observations.stair_velocity_command
            )
            observation_group.velocity_commands.params = dict(
                schedule_params
            )

        env_cfg.rewards.track_stair_velocity_world.params.update(
            schedule_params
        )

        print(
            "[INFO] Stair velocity schedule:",
            schedule_params,
            flush=True,
        )

    from simulation.isaac_lab.g1_stairs.reference_tracking_runtime import (
        apply_reference_tracking_config,
    )

    reference_tracking_cfg = apply_reference_tracking_config(
        env_cfg,
        resolved_config,
    )

    if reference_tracking_cfg:
        print(
            "[INFO] Reference tracking:",
            reference_tracking_cfg,
            flush=True,
        )

    transition_obs_enabled = bool(
        resolved_config.get("observations", {}).get(
            "preferred_transition_foot",
            False,
        )
    )
    env_cfg.preferred_transition_foot_observation = (
        transition_obs_enabled
    )
    print(
        "[INFO] Preferred transition-foot observation:",
        transition_obs_enabled,
        flush=True,
    )

    observation_cfg = resolved_config.get(
        "observations",
        {},
    )

    env_cfg.foot_riser_distance_observation = bool(
        observation_cfg.get("foot_riser_distance", False)
    )

    foothold_obs_enabled = bool(
        observation_cfg.get(
            "preferred_foothold",
            False,
        )
    )

    foothold_ablation = bool(
        observation_cfg.get(
            "preferred_foothold_ablation",
            False,
        )
    )

    if foothold_obs_enabled and foothold_ablation:
        raise ValueError(
            "preferred_foothold and "
            "preferred_foothold_ablation are mutually exclusive"
        )

    if (
        (foothold_obs_enabled or foothold_ablation)
        and not transition_obs_enabled
    ):
        raise ValueError(
            "preferred foothold channels require "
            "preferred_transition_foot"
        )

    env_cfg.preferred_foothold_observation = (
        foothold_obs_enabled
    )

    env_cfg.preferred_foothold_observation_ablation = (
        foothold_ablation
    )

    coordinated_foothold_xyz = bool(
        observation_cfg.get("coordinated_foothold_xyz", False)
    )
    if coordinated_foothold_xyz and (foothold_obs_enabled or foothold_ablation):
        raise ValueError(
            "coordinated_foothold_xyz cannot be combined with C2 foothold modes"
        )
    env_cfg.coordinated_foothold_observation = coordinated_foothold_xyz

    env_cfg.preferred_foothold_tread_margin_m = float(
        observation_cfg.get(
            "preferred_foothold_tread_margin_m",
            0.015,
        )
    )

    print(
        "[INFO] Preferred foothold observation:",
        foothold_obs_enabled,
        flush=True,
    )

    print(
        "[INFO] Preferred foothold ablation:",
        foothold_ablation,
        flush=True,
    )
    print(
        "[INFO] Coordinated foothold XYZ observation:",
        coordinated_foothold_xyz,
        flush=True,
    )

    if args.task == FOOTSTEP_TASK_ID:
        required = {
            "footstep_acquisition",
            "footstep_target_progress",
            "footstep_clearance_progress",
            "footstep_failure_termination",
            "footstep_stall_termination",
            "upright",
            "action_rate",
            "dof_pos_limits",
            "feet_slide",
            "track_lin_vel_xy",
            "track_ang_vel_z",
            "alive",
            "base_angular_velocity",
            "joint_vel",
            "joint_acc",
            "energy",
            "joint_deviation_arms",
            "joint_deviation_waists",
            "joint_deviation_legs",
            "gait",
            "undesired_contacts",
            "flat_feet_clearance",
            "residual_magnitude",
        }
        clock_stage = resolved_config.get("footstep_clock", {}).get("enabled", False)
        if clock_stage:
            # The clock sets the rhythm; Unitree's fixed 0.8 s gait term
            # would fight every other cycle time. One terrain-relative swing
            # clearance replaces Unitree's flat-only foot clearance and the
            # once-per-tread lift credit.
            required = (required - {"gait", "flat_feet_clearance",
                                    "footstep_clearance_progress"}) | {
                "clock_stance_support", "clock_swing_motion", "uncommanded_yaw",
                "swing_clearance", "foot_stumble", "off_beat_step",
                "landing_impact", "stance_knee_bend", "level_pitch",
                "level_foot_yaw",
            }
        from simulation.isaac_lab.g1_stairs.reward_runtime import (
            active_reward_weights,
        )
        expected_weights = active_reward_weights(resolved_config)
        if set(expected_weights) != required:
            raise RuntimeError(
                "Footstep training reward contract mismatch: "
                + str(sorted(set(expected_weights) ^ required))
            )
        heights = resolved_config["terrain"]["riser_heights_m"]
        if clock_stage and heights == [0.0]:
            pass  # flat clock stage: all tiles flat
        elif len(heights) < 2 or heights[0] != 0.0:
            # Patch 55: the 4 cm cap is lifted (4 cm passed at p54 16200);
            # heights are added one stage at a time, the [0, 0.20] range is
            # checked with terrain.riser_heights_m above.
            raise RuntimeError(
                "Footstep bootstrap must mix flat (0.0 first) with stairs"
            )
        if not resolved_config.get("balance_residual_control", {}).get("enabled", False):
            raise RuntimeError("residual_magnitude requires balance_residual_control")
        if "terrain_split" not in resolved_config.get("command", {}):
            raise RuntimeError("Footstep bootstrap requires command.terrain_split")
        initialization = resolved_config["policy_initialization"]
        # A resumed run continues a footstep run (its own policy, critic and
        # optimizer) for 500 to 15000 more iterations (the curriculum state is
        # not saved, so long unattended runs keep it instead of restarting at
        # the initial level); a fresh run starts from the official prior and
        # trains 500 or 1500.
        resumed = initialization["type"] == "rsl_rl_training_resume"
        iterations = resolved_config["execution"]["maximum_iterations"]
        if resumed and not (isinstance(iterations, int) and 500 <= iterations <= 15000):
            raise RuntimeError("A resumed footstep run must use 500 to 15000 iterations")
        if not resumed and iterations not in (500, 1500):
            raise RuntimeError("A fresh footstep bootstrap must use 500 or 1500 iterations")
        official_onnx = initialization.get("source", {}).get("path")
        residual = resolved_config.get("balance_residual_control", {})
        if resumed:
            source = initialization.get("source", {})
            if not source.get("path") or not source.get("sha256"):
                raise RuntimeError("Footstep resume needs source.path and source.sha256")
            if not residual.get("enabled", False) or not residual.get("teacher_onnx"):
                raise RuntimeError("Footstep resume needs the residual on the ONNX teacher")
        elif initialization["type"] == "zero_residual_actor":
            if not residual.get("enabled", False) or (
                residual.get("teacher_onnx") != official_onnx
            ):
                raise RuntimeError(
                    "Footstep residual must use the official ONNX prior as teacher"
                )
        elif initialization["type"] != "unitree_velocity_onnx_transfer":
            raise RuntimeError("Footstep bootstrap requires official ONNX prior")
        if not resolved_config["reward_experiment"]["strict_runtime_set"]:
            raise RuntimeError("Footstep training requires strict reward selection")

    active_rewards = apply_resolved_rewards(env_cfg, resolved_config)
    print("[INFO] Active reward stage:", resolved_config["reward_experiment"]["active_stage"], flush=True)
    print("[INFO] Active rewards:", active_rewards, flush=True)
    if resolved_config.get("reward_parameters"):
        print(
            "[INFO] Reward parameters:",
            resolved_config["reward_parameters"],
            flush=True,
        )

    agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, args)
    agent_cfg.seed = args.seed
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations

    ppo_cfg = resolved_config.get("ppo", {})

    checkpointing_cfg = resolved_config.get("checkpointing", {})
    if checkpointing_cfg is None:
        checkpointing_cfg = {}
    if not isinstance(checkpointing_cfg, dict):
        raise ValueError("checkpointing must be a mapping")

    checkpoint_interval = int(
        checkpointing_cfg.get(
            "interval_iterations",
            agent_cfg.save_interval,
        )
    )
    if checkpoint_interval <= 0:
        raise ValueError(
            "checkpointing.interval_iterations must be > 0"
        )
    agent_cfg.save_interval = checkpoint_interval

    if "initial_action_noise_std" in ppo_cfg:
        agent_cfg.policy.init_noise_std = float(
            ppo_cfg["initial_action_noise_std"]
        )

    if "entropy_coef" in ppo_cfg:
        entropy_coef = float(ppo_cfg["entropy_coef"])
        if entropy_coef < 0.0:
            raise ValueError("ppo.entropy_coef must be >= 0")
        agent_cfg.algorithm.entropy_coef = entropy_coef
    print("[INFO] PPO entropy_coef:", agent_cfg.algorithm.entropy_coef, flush=True)

    if "learning_rate" in ppo_cfg:
        agent_cfg.algorithm.learning_rate = float(
            ppo_cfg["learning_rate"]
        )

    if "learning_rate_schedule" in ppo_cfg:
        agent_cfg.algorithm.schedule = str(
            ppo_cfg["learning_rate_schedule"]
        )

    if "desired_kl" in ppo_cfg:
        agent_cfg.algorithm.desired_kl = float(
            ppo_cfg["desired_kl"]
        )

    if "num_mini_batches" in ppo_cfg:
        num_mini_batches = int(
            ppo_cfg["num_mini_batches"]
        )
        if num_mini_batches <= 0:
            raise ValueError(
                "ppo.num_mini_batches must be > 0"
            )
        agent_cfg.algorithm.num_mini_batches = num_mini_batches

    if "action_clip" in ppo_cfg:
        action_clip = float(ppo_cfg["action_clip"])

        if action_clip <= 0.0:
            raise ValueError(
                "ppo.action_clip must be > 0"
            )

        agent_cfg.clip_actions = action_clip

    # Left/right symmetry (rsl-rl-lib 3.0.1 PPO symmetry_cfg):
    # - augmentation: every update batch is extended by its mirror image
    #   (patch 40; alone it did not remove the limp of run 20261102_112206,
    #   because mirrored samples reuse the original log-prob and the
    #   saturated residual outputs give PPO no gradient);
    # - mirror loss: MSE between pi(mirror(s)) and mirror(pi(s)) on the
    #   action means, weighted by symmetry_mirror_loss_coeff (patch 41).
    symmetry_augmentation = bool(ppo_cfg.get("symmetry_augmentation", False))
    mirror_loss_coeff = float(ppo_cfg.get("symmetry_mirror_loss_coeff", 0.0))
    if mirror_loss_coeff < 0.0:
        raise ValueError("ppo.symmetry_mirror_loss_coeff must be >= 0")
    symmetry_enabled = symmetry_augmentation or mirror_loss_coeff > 0.0
    if symmetry_enabled:
        from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
        from simulation.isaac_lab.g1_stairs.footstep_symmetry import (
            compute_symmetric_states,
        )
        agent_cfg.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=symmetry_augmentation,
            use_mirror_loss=mirror_loss_coeff > 0.0,
            mirror_loss_coeff=mirror_loss_coeff,
            data_augmentation_func=compute_symmetric_states,
        )
    print("[INFO] PPO symmetry augmentation:", symmetry_augmentation, flush=True)
    print("[INFO] PPO symmetry mirror loss coeff:", mirror_loss_coeff, flush=True)

    print(
        "[INFO] Checkpoint interval:",
        agent_cfg.save_interval,
        flush=True,
    )
    print(
        "[INFO] PPO init_noise_std:",
        agent_cfg.policy.init_noise_std,
        flush=True,
    )
    print(
        "[INFO] PPO learning_rate:",
        agent_cfg.algorithm.learning_rate,
        flush=True,
    )
    print(
        "[INFO] PPO learning_rate_schedule:",
        agent_cfg.algorithm.schedule,
        flush=True,
    )
    print(
        "[INFO] PPO desired_kl:",
        agent_cfg.algorithm.desired_kl,
        flush=True,
    )
    print(
        "[INFO] PPO num_mini_batches:",
        agent_cfg.algorithm.num_mini_batches,
        flush=True,
    )

    log_root = (
        Path("experiments")
        / "g1_stairs"
        / "logs"
        / "rsl_rl"
        / agent_cfg.experiment_name
    )
    # Use the recorded experiment run ID so TensorBoard, metrics,
    # manifests, and checkpoints share one unambiguous identifier.
    log_dir = log_root / run_id
    log_dir = log_dir.resolve()
    print(f"[INFO] Logging experiment in directory: {log_dir}")

    from simulation.isaac_lab.g1_stairs.geometry_episode_runtime import apply_geometry_episode_contract
    apply_geometry_episode_contract(env_cfg, resolved_config)

    from simulation.isaac_lab.g1_stairs.runtime_snapshot import (
        apply_near_riser_snapshot_reset_config,
    )
    snapshot_reset = apply_near_riser_snapshot_reset_config(
        env_cfg,
        resolved_config,
        project_root=Path.cwd(),
    )
    if snapshot_reset["enabled"]:
        print("[INFO] Near-riser snapshot reset:", snapshot_reset, flush=True)

    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if (
        "riser_heights_m" in terrain_cfg
        or "riser_height_range_m" in terrain_cfg
    ):
        from simulation.isaac_lab.g1_stairs.terrain_state import (
            riser_height_per_env,
        )

        terrain_levels = (
            env.unwrapped.scene.terrain.terrain_levels
        )

        unique_levels, level_counts = (
            terrain_levels.unique(
                return_counts=True
            )
        )

        exact_heights = (
            riser_height_per_env(
                env.unwrapped
            ).unique()
        )

        print(
            "[INFO] Terrain levels/counts:",
            list(
                zip(
                    unique_levels.detach().cpu().tolist(),
                    level_counts.detach().cpu().tolist(),
                )
            ),
            flush=True,
        )

        print(
            "[INFO] Exact riser heights present:",
            exact_heights.detach().cpu().tolist(),
            flush=True,
        )

    if symmetry_enabled:
        # The mirror maps assume BODY_JOINTS order for joint observations
        # and actions; refuse to train if the articulation or the action
        # term resolved the joints differently.
        from simulation.isaac_lab.g1_stairs.contracts import BODY_JOINTS
        robot_joints = list(env.unwrapped.scene["robot"].joint_names)
        action_term = env.unwrapped.action_manager.get_term("JointPositionAction")
        action_joints = list(action_term._joint_names)
        if robot_joints != list(BODY_JOINTS) or action_joints != list(BODY_JOINTS):
            raise RuntimeError(
                "symmetry augmentation needs BODY_JOINTS order: robot "
                f"{robot_joints}, action {action_joints}"
            )

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    from simulation.isaac_lab.g1_stairs.balance_residual import (
        wrap_balance_residual_from_config,
    )

    env = wrap_balance_residual_from_config(
        env,
        resolved_config,
        training=True,
    )

    env = InstrumentedRslRlVecEnvWrapper(env)

    if symmetry_enabled:
        # Fail before training if the observation layout differs from the
        # mirror maps (widths 688 / 703) or a group has no mirror.
        from simulation.isaac_lab.g1_stairs.footstep_symmetry import (
            compute_symmetric_states,
        )
        import torch
        from tensordict import TensorDict
        dims = env.unwrapped.observation_manager.group_obs_dim
        probe = TensorDict(
            {key: torch.zeros(2, *shape) for key, shape in dims.items()},
            batch_size=[2],
        )
        # Zero probe: no observation compute, so no history side effects.
        mirrored, _ = compute_symmetric_states(env=env, obs=probe)
        print(
            "[INFO] Symmetry probe OK:",
            {key: tuple(mirrored[key].shape) for key in mirrored.keys()},
            flush=True,
        )

    class MetricsOnPolicyRunner(MetricsOnPolicyRunnerMixin, OnPolicyRunner):
        def save(self, path: str, infos=None):
            print(
                f"[POST_UPDATE] checkpoint_save ENTER path={path}",
                flush=True,
            )
            result = super().save(path, infos=infos)
            print(
                f"[POST_UPDATE] checkpoint_save EXIT path={path}",
                flush=True,
            )
            return result

    runner = MetricsOnPolicyRunner(
        env,
        agent_cfg.to_dict(),
        log_dir=str(log_dir),
        device=agent_cfg.device,
    )

    original_store_code_state = on_policy_runner_module.store_code_state

    def traced_store_code_state(log_dir, repositories):
        print(
            "[POST_UPDATE] store_code_state ENTER "
            f"repositories={repositories}",
            flush=True,
        )
        result = original_store_code_state(log_dir, repositories)
        print("[POST_UPDATE] store_code_state EXIT", flush=True)
        return result

    on_policy_runner_module.store_code_state = traced_store_code_state

    initialization_cfg = resolved_config.get(
        "policy_initialization",
        {},
    )
    initialization_type = initialization_cfg.get("type")

    if initialization_type == "unitree_velocity_onnx_transfer":
        initialize_actor_from_unitree_onnx(
            runner=runner,
            onnx_path=Path(
                initialization_cfg["source"]["path"]
            ),
        )
    elif initialization_type == "rsl_rl_checkpoint_actor_transfer":
        initialize_actor_from_rsl_rl_checkpoint(
            runner=runner,
            checkpoint_path=Path(
                initialization_cfg["source"]["path"]
            ),
        )
    elif initialization_type == "rsl_rl_training_resume":
        if resolved_config.get("ppo", {}).get("observation_normalization", False):
            raise ValueError("This resume path requires observation_normalization=false")
        from simulation.isaac_lab.g1_stairs.training_resume import resume_training
        resume_training(
            runner,
            initialization_cfg["source"]["path"],
            initialization_cfg["source"]["sha256"],
        )
        # ppo.initial_action_noise_std only shapes a new network; a resume
        # restores the std from the checkpoint, so it is capped here.
        noise_cap = resolved_config.get("ppo", {}).get("resume_action_noise_std_cap")
        if noise_cap is not None:
            from simulation.isaac_lab.g1_stairs.contracts import BODY_JOINTS
            from simulation.isaac_lab.g1_stairs.footstep_symmetry import JOINT_PERMUTATION
            from simulation.isaac_lab.g1_stairs.training_resume import cap_action_noise_std
            old_std, new_std = cap_action_noise_std(
                runner.alg.policy, float(noise_cap), JOINT_PERMUTATION)
            print("[RESUME] action noise std capped at", float(noise_cap), flush=True)
            for name, a, b in zip(BODY_JOINTS, old_std, new_std):
                print(f"[RESUME]   {name}: {a:.3f} -> {b:.3f}", flush=True)
        # Patch 65: one-time minimum for the restored std of named joints.
        noise_min = resolved_config.get("ppo", {}).get("resume_action_noise_std_min_by_joint")
        if noise_min:
            from simulation.isaac_lab.g1_stairs.contracts import BODY_JOINTS
            from simulation.isaac_lab.g1_stairs.footstep_symmetry import JOINT_PERMUTATION
            from simulation.isaac_lab.g1_stairs.training_resume import raise_action_noise_std
            unknown = sorted(set(noise_min) - set(BODY_JOINTS))
            if unknown:
                raise ValueError(f"resume_action_noise_std_min_by_joint: unknown joints {unknown}")
            old_std, new_std = raise_action_noise_std(
                runner.alg.policy,
                [float(noise_min.get(name, 0.0)) for name in BODY_JOINTS],
                JOINT_PERMUTATION)
            for name, a, b in zip(BODY_JOINTS, old_std, new_std):
                if a != b:
                    print(f"[RESUME]   std raised {name}: {a:.3f} -> {b:.3f}", flush=True)
    elif initialization_type == "zero_residual_actor":
        initialize_zero_residual_actor(runner)
    elif initialization_type not in (None, "random"):
        raise RuntimeError(
            "Unsupported policy initialization: "
            f"{initialization_type}"
        )

    # Patch 46: mean bound against the residual clip's dead zone and an
    # exploration std floor (policy_shaping.py). Training only.
    ppo_section = resolved_config.get("ppo", {})
    bound_coeff = float(ppo_section.get("action_mean_bound_coeff", 0.0))
    std_floor = float(ppo_section.get("action_std_floor", 0.0))
    # Patch 48: pull left/right pairs so both reach the clip together.
    bound_paired = bool(ppo_section.get("action_mean_bound_paired", False))
    # Patch 49: mirror loss on clipped means (what the robot executes).
    mirror_clipped = bool(ppo_section.get("symmetry_mirror_loss_clipped", False))
    # Patch 54: mirror-symmetric residual actor (policy_symmetry.py).
    symmetric_actor = bool(ppo_section.get("symmetric_actor", False))
    shaping = None
    if bound_coeff > 0.0 or std_floor > 0.0 or mirror_clipped:
        residual_cfg = resolved_config.get("balance_residual_control") or {}
        if "residual_clip" not in residual_cfg:
            raise ValueError("action_mean_bound_coeff/action_std_floor/symmetry_mirror_loss_clipped need balance_residual_control.residual_clip")
        from simulation.isaac_lab.g1_stairs.policy_shaping import PolicyShaping
        from simulation.isaac_lab.g1_stairs.footstep_symmetry import mirror_actions
        from simulation.isaac_lab.g1_stairs.balance_residual import residual_clip_vector
        shaping = PolicyShaping(
            runner.alg.policy,
            residual_clip=residual_clip_vector(residual_cfg, device="cpu"),
            bound_coeff=bound_coeff,
            std_floor=std_floor,
            log_every=int(agent_cfg.algorithm.num_learning_epochs) * int(agent_cfg.algorithm.num_mini_batches),
            partner=mirror_actions if bound_paired else None,
            clip_mirror_means=mirror_clipped,
            symmetric=symmetric_actor,
        )
    from simulation.isaac_lab.g1_stairs.policy_symmetry import apply_from_config as apply_policy_symmetry
    apply_policy_symmetry(runner.alg.policy, resolved_config,
                          raw_hook=shaping.raw_hook if shaping is not None else None)
    print("[INFO] PPO action mean bound coeff:", bound_coeff, "paired:", bound_paired, "std floor:", std_floor,
          "mirror loss clipped:", mirror_clipped, "symmetric actor:", symmetric_actor, flush=True)

    runner.configure_metrics(
        Path(metrics_dir_value),
        run_id,
        checkpointing=checkpointing_cfg,
    )
    runner.add_git_repo_to_log(__file__)

    params_dir = log_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(str(params_dir / "env.yaml"), env_cfg)
    dump_yaml(str(params_dir / "agent.yaml"), agent_cfg)
    export_deploy_cfg_compatible(
        env.unwrapped,
        str(log_dir),
        resolved_config,
        unitree_export_deploy_cfg,
    )
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        params_dir / Path(inspect.getfile(env_cfg.__class__)).name,
    )
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=False,
    )
    env.close()

    completion_marker = Path(metrics_dir_value) / "training_complete.yaml"
    completion_marker.write_text(
        f"status: completed\nrun_id: {run_id}\n",
        encoding="utf-8",
    )
    print(
        f"[INFO] Training completion marker: {completion_marker}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        import traceback

        print(
            f"[FATAL] train_isaac_stairs.py: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()
