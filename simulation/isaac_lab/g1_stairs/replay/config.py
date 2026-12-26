"""Replay and video setup: apply a run's resolved config, and the forward-command ramp probe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Patch 105: replays may use longer staircases than training (1-3 steps).
MAX_REPLAY_STEP_COUNT = 12


@dataclass(frozen=True)
class AppliedReplayConfig:
    riser_height_m: float
    tread_depth_m: float
    step_count: int
    forward_velocity_mps: float
    lateral_velocity_mps: float = 0.0
    yaw_velocity_radps: float = 0.0


def extend_course_for_steps(terrain_generator, stair_cfg, step_count, tread_depth_m) -> float:
    """Patch 105: a replay staircase longer than the course tile gets a longer
    tile (same approach and platform). Returns the extra episode time [s],
    about 1 s per step beyond the trained 3."""
    needed = stair_cfg.approach_length + step_count * tread_depth_m + stair_cfg.platform_length
    if step_count <= 3 or needed <= stair_cfg.size[0]:
        return 0.0
    terrain_generator.size = (needed, terrain_generator.size[1])
    for sub in terrain_generator.sub_terrains.values():
        sub.size = terrain_generator.size
    return 1.0 * (step_count - 3)


# In training and in a trace batch the staircases stand side by side, so the height
# scan (0.5 m to each side of the torso) meets steps there. A lone 1.2 m course has
# floor on both sides: 6 of 10 single robots fell at 20 cm, 0 of 40 in a batch.
LONE_COURSE_WIDTH_M = 2.0


def widen_lone_course(terrain_generator) -> None:
    """One robot alone: a course wide enough that it sees steps to both sides."""
    terrain_generator.size = (terrain_generator.size[0], LONE_COURSE_WIDTH_M)
    for sub in terrain_generator.sub_terrains.values():
        sub.size = terrain_generator.size


def resolved_replay_riser_height(terrain: dict) -> float:
    """Return the fixed recorded riser height when a run has one height."""
    heights = terrain.get("riser_heights_m")
    if heights is not None:
        if not isinstance(heights, (list, tuple)) or not heights:
            raise ValueError("terrain.riser_heights_m must contain at least one height")
        values = tuple(float(value) for value in heights)
        if any(value < 0.0 or value > 0.20 for value in values):
            raise ValueError("terrain.riser_heights_m values must be in [0.0, 0.20]")
        if len(values) == 1:
            return values[0]
    return float(terrain["riser_height_m"])


def apply_resolved_replay_config(env_cfg, path: Path) -> AppliedReplayConfig:
    """Reproduce the recorded environment contract for a replay."""
    from ..mdp.events import apply_domain_randomization, validate_domain_cfg
    from ..footsteps.clock import validate_clock_cfg
    from ..training.reward_stage import apply_resolved_rewards, load_resolved_config

    resolved = load_resolved_config(path)

    # Same rolling gait clock as training, or off.
    footstep_clock = validate_clock_cfg(resolved.get("footstep_clock"))
    if footstep_clock is not None:
        if not hasattr(env_cfg, "footstep_clock"):
            raise RuntimeError("footstep_clock requires a footstep task")
        env_cfg.footstep_clock = footstep_clock

    # Patch 82: domain randomisation as recorded (or set by a replay probe),
    # at full strength instead of the training ramps (patches 85, 106, 111).
    dr = validate_domain_cfg(resolved.get("domain_randomization"))
    if dr is not None:
        dr["ramp_iterations"] = 0
        dr["friction_ramp_iterations"] = 0
        dr["delay_ramp_iterations"] = 0
    apply_domain_randomization(env_cfg, dr)

    if resolved.get("observations", {}).get("actor_height_scan", True) is False:
        env_cfg.observations.policy.height_scan = None

    terrain = resolved.get("terrain", {})
    riser_height_m = resolved_replay_riser_height(terrain)
    tread_depth_m = float(terrain["tread_depth_m"])
    step_count = int(terrain["step_count"])
    required_platform_continuation_m = float(terrain.get("required_platform_continuation_m", 2.0))
    if not 0.0 <= riser_height_m <= 0.20:
        raise ValueError("invalid resolved riser height")
    if not 1 <= step_count <= MAX_REPLAY_STEP_COUNT:
        raise ValueError("invalid resolved step count")

    command = resolved.get("command", {})
    if "forward_velocity_mps" in command:
        forward_velocity_mps = float(command["forward_velocity_mps"])
    else:
        forward_velocity_mps = float(resolved["commands"]["forward_velocity_mps"][0])
    # Unitree's trained forward limit; stair training itself stays <= 0.5.
    if not 0.0 <= forward_velocity_mps <= 1.0:
        raise ValueError("invalid resolved forward velocity")
    # Optional fixed sideways and turn commands for evaluation (default: none;
    # patch 117: simctl --lateral / --yaw, flat replays only, checked by replay.py).
    lateral_velocity_mps, yaw_velocity_radps = fixed_side_and_turn_commands(resolved)

    terrain_generator = env_cfg.scene.terrain.terrain_generator
    stair_cfg = terrain_generator.sub_terrains["three_step_ascent"]
    stair_cfg.riser_height_range = (riser_height_m, riser_height_m)
    stair_cfg.tread_depth = tread_depth_m
    stair_cfg.step_count = step_count
    env_cfg.episode_length_s = float(env_cfg.episode_length_s) + extend_course_for_steps(
        terrain_generator, stair_cfg, step_count, tread_depth_m)
    # Patch 93: deeper treads (simctl traces --tread-depth) keep the course
    # tile, so the platform gets shorter; it must still hold the continuation.
    room = stair_cfg.size[0] - stair_cfg.approach_length - step_count * tread_depth_m
    if room < stair_cfg.platform_length:
        if room < required_platform_continuation_m + 0.5:
            raise ValueError("tread depth leaves no room for the platform continuation")
        stair_cfg.platform_length = room

    velocity = env_cfg.commands.base_velocity
    velocity.ranges.lin_vel_x = (forward_velocity_mps, forward_velocity_mps)
    velocity.limit_ranges.lin_vel_x = (forward_velocity_mps, forward_velocity_mps)
    velocity.ranges.lin_vel_y = (lateral_velocity_mps, lateral_velocity_mps)
    velocity.limit_ranges.lin_vel_y = (lateral_velocity_mps, lateral_velocity_mps)
    velocity.ranges.ang_vel_z = (yaw_velocity_radps, yaw_velocity_radps)
    velocity.limit_ranges.ang_vel_z = (yaw_velocity_radps, yaw_velocity_radps)

    # The exact reward-manager contract of the recorded run.
    apply_resolved_rewards(env_cfg, resolved)

    return AppliedReplayConfig(
        riser_height_m=riser_height_m,
        tread_depth_m=tread_depth_m,
        step_count=step_count,
        forward_velocity_mps=forward_velocity_mps,
        lateral_velocity_mps=lateral_velocity_mps,
        yaw_velocity_radps=yaw_velocity_radps,
    )


def fixed_side_and_turn_commands(resolved: dict) -> tuple[float, float]:
    """(lateral m/s, yaw rad/s) from ``commands``: the first value of each
    range (replays use one fixed command), 0 when absent. Limits: Unitree's
    keyboard deploy values (0.8 m/s sideways, 1.0 rad/s turn)."""
    commands = resolved.get("commands", {}) or {}
    lateral = float((commands.get("lateral_velocity_mps") or [0.0])[0])
    yaw = float((commands.get("yaw_velocity_radps") or [0.0])[0])
    if not -0.8 <= lateral <= 0.8:
        raise ValueError("invalid resolved lateral velocity")
    if not -1.0 <= yaw <= 1.0:
        raise ValueError("invalid resolved yaw velocity")
    return lateral, yaw


def apply_resolved_replay_agent_config(agent_cfg, resolved: dict) -> None:
    """Apply inference-critical PPO settings from a recorded config."""
    ppo = resolved.get("ppo", {})
    if not isinstance(ppo, dict):
        raise ValueError("ppo must be a mapping")
    if "action_clip" in ppo:
        action_clip = float(ppo["action_clip"])
        if action_clip <= 0.0:
            raise ValueError("ppo.action_clip must be > 0")
        agent_cfg.clip_actions = action_clip


def ramp_forward_command(vel_command_b, target_mps, elapsed_s, ramp_s,
                         stop_s=None, stop_ramp_s=0.5):
    """Replay probe: forward command rises linearly from 0 to ``target_mps``
    over ``ramp_s`` seconds of episode time (a joystick pushed forward, not a
    step from standstill). With ``stop_s`` (patch 75c) it falls back to 0
    over ``stop_ramp_s`` from that time (joystick released). Writes
    vel_command_b[:, 0] in place."""
    if ramp_s <= 0.0:
        raise ValueError("command ramp must be > 0 s")
    scale = (elapsed_s / ramp_s).clamp(0.0, 1.0)
    if stop_s is not None:
        if stop_ramp_s <= 0.0:
            raise ValueError("stop ramp must be > 0 s")
        scale = scale * (1.0 - ((elapsed_s - stop_s) / stop_ramp_s).clamp(0.0, 1.0))
    vel_command_b[:, 0] = float(target_mps) * scale
    return vel_command_b
