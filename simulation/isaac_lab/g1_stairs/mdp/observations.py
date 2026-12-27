"""Policy observations: stair geometry channels and the planned-footstep / gait-clock observation."""
from __future__ import annotations

import math

import torch

from ..footsteps.clock import clock_features
from ..footsteps.isaac import course_root_pose, course_tensors, target_observation
from ..footsteps.progress import ensure_coordinator, ensure_rolling_clock
from ..footsteps.targets import NOMINAL_FOOT_SEPARATION_M
from ..terrain.state import riser_height_per_env, stair_cfg


def stair_geometry(env, asset_cfg) -> torch.Tensor:
    """Local stair observation (5 channels, zero off the stairs).

      0 stairs ahead
      1 riser height / 0.20 m
      2 tread depth / 0.25 m
      3 staircase yaw relative to the robot / pi
      4 distance to the next riser, clamped to [0, 1] m
    """

    robot = env.scene[asset_cfg.name]
    cfg = stair_cfg(env)

    riser_height = riser_height_per_env(env)

    tread_depth = float(cfg.tread_depth)
    step_count = int(cfg.step_count)
    first_riser = float(cfg.start_clearance)

    from .events import stair_belief_offset
    belief = stair_belief_offset(env)   # patch 82: believed minus real stair x
    root_x = (
        robot.data.root_pos_w[:, 0]
        - env.scene.env_origins[:, 0]
        - belief
    )

    platform_start = (
        first_riser
        + step_count * tread_depth
    )

    has_stairs = (
        riser_height > 1.0e-8
    ).to(root_x.dtype)

    active = (
        root_x < platform_start
    ).to(root_x.dtype) * has_stairs

    edges = (
        first_riser
        + torch.arange(
            step_count,
            dtype=root_x.dtype,
            device=root_x.device,
        )
        * tread_depth
    )

    distances = (
        edges.unsqueeze(0)
        - root_x.unsqueeze(1)
    )

    upcoming = torch.where(
        distances >= 0.0,
        distances,
        torch.full_like(
            distances,
            torch.inf,
        ),
    )

    next_distance = torch.min(
        upcoming,
        dim=1,
    ).values

    next_distance = torch.where(
        torch.isfinite(next_distance),
        next_distance,
        torch.zeros_like(next_distance),
    )


    next_distance = torch.clamp(
        next_distance,
        0.0,
        1.0,
    )

    qw, qx, qy, qz = (
        robot.data.root_quat_w.unbind(dim=1)
    )

    yaw = torch.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )

    relative_yaw = torch.atan2(
        torch.sin(-yaw),
        torch.cos(-yaw),
    ) / math.pi

    geometry = torch.stack(
        (
            active,
            active * (riser_height / 0.20),
            active * (tread_depth / 0.25),
            active * relative_yaw,
            active * next_distance,
        ),
        dim=1,
    )

    return geometry


def planned_footsteps_with_phase(env) -> torch.Tensor:
    """[N,16] = next-two 14-D targets + 2 gait-clock inputs (sin, cos).

    Without ``footstep_clock`` the clock inputs stay zero (the plan says
    WHERE, the policy chooses WHEN). With it, every tile sees the clock;
    flat tiles see their rolling targets, stair tiles the stair plan. Never
    mutates planner state.
    """
    coord = ensure_coordinator(env)
    flat = bool(getattr(env.cfg, "flat_ground_footsteps", False))
    state = ensure_rolling_clock(env)
    rows = getattr(env, "_g1_rolling_rows", None)
    if state is None or rows is None:
        targets = target_observation(
            env, coord.runtime, position_scale_m=1.0,
            foot_separation_m=NOMINAL_FOOT_SEPARATION_M, flat_ground=flat,
        )
        timing = torch.zeros((env.num_envs, 2), dtype=targets.dtype, device=targets.device)
    else:
        course = course_tensors(
            env, foot_separation_m=NOMINAL_FOOT_SEPARATION_M, flat_ground=flat,
        )
        plan, feet, valid = coord.runtime.targets(**course, flat_ground=flat)
        plan, feet, valid = plan.clone(), feet.clone(), valid.clone()
        plan[rows] = state.targets[rows]
        feet[rows] = state.feet[rows]
        valid[rows] = state.active[rows, None]
        xyz, yaw = course_root_pose(env)
        targets = coord.runtime.observation(
            targets=plan, feet=feet, valid=valid, root_xyz=xyz,
            root_yaw=yaw, position_scale=1.0,
        )
        timing = clock_features(state.phase, state.active).to(targets.dtype)
    result = torch.cat((targets, timing), dim=-1)
    if result.shape != (env.num_envs, 16) or not bool(torch.isfinite(result).all()):
        raise RuntimeError('invalid planned footsteps plus gait phase observation')
    return result


def random_first_foot(count: int, device) -> torch.Tensor:
    """0=left / 1=right with equal probability, one per resetting env."""
    return torch.randint(0, 2, (count,), device=device, dtype=torch.long)


def reset_footsteps_with_phase(env, env_ids, first_foot=None):
    """Isaac reset event; clears target state and clock for selected rows.

    The plan's lead foot is drawn 50/50 per episode unless ``first_foot``
    [len(env_ids)] is given (walk-in climb start, patch 78a). A fixed left lead
    taught a left/right asymmetry (short left steps, leftward turn) that
    leaked into flat walking through the shared network.
    """
    count = env.num_envs if env_ids is None else len(env_ids)
    ensure_coordinator(env).reset(
        env_ids, first_foot=random_first_foot(count, env.device) if first_foot is None else first_foot
    )
    ids = slice(None) if env_ids is None else env_ids
    state = ensure_rolling_clock(env)
    if state is not None:
        state.reset(env_ids, env.cfg.footstep_clock["period_jitter"])
        if first_foot is not None:      # the clock, not the plan, picks the first step
            state.phase[ids] = 0.5 * first_foot.to(state.phase.dtype)

    if hasattr(env, "_g1_footstep_best_distance"):
        env._g1_footstep_best_distance[ids] = float("inf")
    if hasattr(env, "_g1_footstep_progress_target_index"):
        env._g1_footstep_progress_target_index[ids] = -1

    if hasattr(env, "_g1_footstep_peak_clearance"):
        env._g1_footstep_peak_clearance[ids] = 0.0
    if hasattr(env, "_g1_footstep_clearance_target_index"):
        env._g1_footstep_clearance_target_index[ids] = -1
    if hasattr(env, "_g1_footstep_clearance_progress"):
        env._g1_footstep_clearance_progress[ids] = 0.0

    if hasattr(env, "_g1_footstep_net_progress"):
        env._g1_footstep_net_progress[ids] = 0.0
    if hasattr(env, "_g1_footstep_since_advance"):
        env._g1_footstep_since_advance[ids] = 0.0
