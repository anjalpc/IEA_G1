"""Batched, side-effect-free footstep targets for Isaac Lab policies.

The caller supplies course geometry and root poses in LOCAL coordinates.
Target indexes come from a separate contact-driven progress tracker; this
module never fabricates contact or advancement from root displacement.
"""
from __future__ import annotations

import torch

from .footstep_targets import TREAD_TARGET_BACK_M

OBS_WIDTH = 22
METRIC_CONTRACT = "footstep_target_v1"

# Lateral distance between left and right sole centres. Measured from the
# Unitree prior's own stance (flat baseline trace: y = +0.116 / -0.119 m).
NOMINAL_FOOT_SEPARATION_M = 0.235
# Stair tiles: one fixed ground placement before the first riser; the
# rolling approach targets count down to it in equal steps (footstep_clock).
NOMINAL_APPROACH_STEPS = 1
# Sole centre of the last ground placement, this far before the first riser.
# A ~0.19 m sole then leaves ~0.10 m between toe and riser for the other
# foot's swing up. The tread grid (0.125 m) left 3 cm: toes jammed against
# the riser (run 20261030_092747). Earlier approach targets, if any, are one
# tread depth apart behind it.
APPROACH_LAST_GAP_M = 0.20


# Replay probe only (record_view, replay.tread_target_shift_m; patch 74b moved
# tread 1 forward, patch 97 any tread either way). Entry i moves target i
# (0 = tread 1) by that many metres, + towards the next riser; empty in training.
TREAD_TARGET_SHIFT_M: tuple[float, ...] = ()


def tread_target_x(first_riser_x, tread_depth, index, step_count):
    """Course x of the planned sole centre for stair/platform ``index``
    (0 = tread 1): treads TREAD_TARGET_BACK_M behind their centre, platform
    cells (index >= step_count) at their centre, then moved by
    TREAD_TARGET_SHIFT_M (replay probe)."""
    x = first_riser_x + (index + 0.5) * tread_depth
    x = torch.where(index < step_count, x - TREAD_TARGET_BACK_M, x)
    for i, shift in enumerate(TREAD_TARGET_SHIFT_M):
        x = torch.where(index == i, x + shift, x)
    return x


def configure_pre_riser(gap_m: float, radius_m: float, weight: float = 1.0,
                        floor: float | None = None) -> None:
    """Patch 79: pre-riser stance target ``gap_m`` before the first riser and
    its x grading radius; patch 86: pay ``weight`` x (1 .. ``floor``).
    footstep_tread imports the gap by value, so both modules are set
    (relative import: the copies the env uses)."""
    global APPROACH_LAST_GAP_M
    from . import footstep_tread
    APPROACH_LAST_GAP_M = float(gap_m)
    footstep_tread.APPROACH_LAST_GAP_M = float(gap_m)
    footstep_tread.PRE_RISER_RADIUS_M = float(radius_m)
    footstep_tread.PRE_RISER_WEIGHT = float(weight)
    footstep_tread.PRE_RISER_FLOOR = (footstep_tread.TREAD_QUALITY_FLOOR if floor is None
                                      else float(floor))


def approach_target_x(first_riser_x, tread_depth, index):
    """Course x of approach target ``index`` (-1 = last before the riser)."""
    return first_riser_x - APPROACH_LAST_GAP_M + (index + 1) * tread_depth



def speed_conditioned_step_length(
    forward_velocity: torch.Tensor,
    touchdown_interval_s: torch.Tensor,
) -> torch.Tensor:
    """Forward displacement between alternating touchdowns.

    The interval must come from measured or explicitly calibrated gait
    timing. This function does not estimate cadence or move any target.
    """
    if forward_velocity.shape != touchdown_interval_s.shape:
        raise ValueError("velocity and touchdown interval shapes differ")
    if forward_velocity.ndim != 1:
        raise ValueError("expected per-environment vectors")
    if not bool(torch.isfinite(forward_velocity).all()):
        raise ValueError("nonfinite forward velocity")
    if not bool(torch.isfinite(touchdown_interval_s).all()):
        raise ValueError("nonfinite touchdown interval")
    if bool((touchdown_interval_s <= 0).any()):
        raise ValueError("touchdown interval must be positive")
    if bool((forward_velocity < 0).any()):
        raise ValueError("reverse walking is not calibrated")
    return forward_velocity * touchdown_interval_s


def planned_target_batch(*, first_riser_x: torch.Tensor,
                         tread_depth: torch.Tensor, riser_height: torch.Tensor,
                         step_count: int, first_foot: torch.Tensor,
                         target_index: torch.Tensor, centre_y: torch.Tensor,
                         foot_separation: torch.Tensor,
                         flat_ground: bool = False,
                         approach_steps: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [N,2,4] world-course target poses, [N,2] assigned feet,
    and [N,2] validity. First-foot and target index may differ by env.

    Stairs only: ``approach_steps`` ground targets (level 0) precede tread 1,
    the last APPROACH_LAST_GAP_M before the first riser. Runtime target
    index 0 is the first approach target; first_foot is assigned to it.
    """
    if step_count <= 0:
        raise ValueError("step_count must be positive")
    if approach_steps < 0 or (flat_ground and approach_steps):
        raise ValueError("approach_steps must be >= 0 and stairs-only")
    n = target_index.shape[0]
    if any(x.shape != (n,) for x in (first_riser_x, tread_depth, riser_height,
                                    first_foot, centre_y, foot_separation)):
        raise ValueError("all inputs must be per-environment vectors")
    if torch.any(tread_depth <= 0) or torch.any(riser_height < 0):
        raise ValueError("course dimensions must be positive")
    runtime_idx = target_index[:, None] + torch.arange(2, device=target_index.device)
    idx = runtime_idx - approach_steps
    valid = (runtime_idx >= 0) & (idx < step_count + 2)
    if not flat_ground:
        # Mixed training: zero-riser rows are flat tiles with no footstep plan.
        valid = valid & (riser_height > 0)[:, None]
    foot = (first_foot[:, None] + runtime_idx) % 2
    level = torch.where(idx < 0, torch.zeros_like(idx), (idx + 1).clamp(1, step_count))
    if flat_ground:
        x = first_riser_x[:, None] + (idx + 1) * tread_depth[:, None]
        z = torch.zeros_like(x)
    else:
        x = torch.where(
            idx < 0,
            approach_target_x(first_riser_x[:, None], tread_depth[:, None], idx),
            tread_target_x(first_riser_x[:, None], tread_depth[:, None], idx, step_count))
        z = level * riser_height[:, None]
    y = centre_y[:, None] + torch.where(foot == 0, .5, -.5) * foot_separation[:, None]
    yaw = torch.zeros_like(x)
    targets = torch.stack((x, y, z, yaw), dim=-1)
    return torch.where(valid[..., None], targets, torch.zeros_like(targets)), foot, valid


def footstep_observation(*, targets: torch.Tensor, feet: torch.Tensor,
                         valid: torch.Tensor, root_xyz: torch.Tensor,
                         root_yaw: torch.Tensor, phase: torch.Tensor,
                         position_scale: float, step_count: int,
                         target_index: torch.Tensor) -> torch.Tensor:
    """Stage 2-compatible 22-D clock and two target slots; finished slots zero."""
    if position_scale <= 0 or step_count <= 0:
        raise ValueError("position_scale and step_count must be positive")
    n = root_xyz.shape[0]
    if targets.shape != (n, 2, 4) or feet.shape != (n, 2) or valid.shape != (n, 2):
        raise ValueError("invalid target batch shapes")
    if (root_xyz.shape != (n, 3) or root_yaw.shape != (n,) or
            phase.shape != (n,) or target_index.shape != (n,)):
        raise ValueError("invalid root/phase/index shapes")
    if torch.any((phase < 0) | (phase >= 1)):
        raise ValueError("phase must be in [0, 1)")
    delta = targets[..., :3] - root_xyz[:, None, :]
    c, s = torch.cos(root_yaw[:, None]), torch.sin(root_yaw[:, None])
    dx = c * delta[..., 0] + s * delta[..., 1]
    dy = -s * delta[..., 0] + c * delta[..., 1]
    dyaw = torch.atan2(torch.sin(targets[..., 3] - root_yaw[:, None]),
                       torch.cos(targets[..., 3] - root_yaw[:, None]))
    idx = target_index[:, None] + torch.arange(2, device=target_index.device)
    level = (idx + 1).clamp(1, step_count)
    current = torch.zeros_like(dx)
    current[:, 0] = 1
    slots = torch.stack((valid.float(), (feet == 0).float(), (feet == 1).float(),
                         dx / position_scale, dy / position_scale,
                         delta[..., 2] / position_scale, dyaw / torch.pi,
                         level.to(dx.dtype) / step_count,
                         idx.to(dx.dtype) / (step_count + 1), current), dim=-1)
    slots = torch.where(valid[..., None], slots, torch.zeros_like(slots))
    return torch.cat((torch.sin(2 * torch.pi * phase)[:, None],
                      torch.cos(2 * torch.pi * phase)[:, None],
                      slots.reshape(n, -1)), dim=1)


def footstep_scores(*, foot_distance: torch.Tensor, midpoint_distance: torch.Tensor,
                     measured_velocity: torch.Tensor, commanded_velocity: torch.Tensor,
                     swing_force: torch.Tensor, support_force: torch.Tensor,
                     swing_speed: torch.Tensor, swing_phase: torch.Tensor,
                     distance_scale: float, velocity_scale: float,
                     force_scale: float, speed_scale: float) -> dict[str, torch.Tensor]:
    """Bounded positive continuous reward components; not terminal success."""
    if min(distance_scale, velocity_scale, force_scale, speed_scale) <= 0:
        raise ValueError("all reward scales must be positive")
    if not all(x.shape == foot_distance.shape for x in
               (midpoint_distance, measured_velocity, commanded_velocity,
                swing_force, support_force, swing_speed, swing_phase)):
        raise ValueError("reward inputs must have equal shapes")
    if (any(torch.any(x < 0) for x in (foot_distance, midpoint_distance,
                                       swing_force, support_force, swing_speed)) or
            torch.any((swing_phase < 0) | (swing_phase > 1))):
        raise ValueError("invalid unsigned measurements or phase")
    phase = swing_phase
    load = (swing_force / force_scale).clamp(0, 1)
    support = (support_force / force_scale).clamp(0, 1)
    speed = (swing_speed / speed_scale).clamp(0, 1)
    return {
        "footstep_target": torch.exp(-foot_distance / distance_scale),
        "footstep_root_progress": torch.exp(-midpoint_distance / distance_scale),
        "footstep_velocity_tracking": torch.exp(-((measured_velocity - commanded_velocity) / velocity_scale).square()),
        "footstep_force_phase": ((1-phase)*load + phase*(1-load) + support)/2,
        "footstep_velocity_phase": phase*speed + (1-phase)*(1-speed),
    }
