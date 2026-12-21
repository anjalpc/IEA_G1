"""Batched, side-effect-free footstep targets for Isaac Lab policies.

The caller supplies course geometry and root poses in LOCAL coordinates.
Target indexes come from a separate contact-driven progress tracker; this
module never fabricates contact or advancement from root displacement.
"""
from __future__ import annotations

import torch


OBS_WIDTH = 22
METRIC_CONTRACT = "footstep_target_v1"

# Tread targets (planned sole centres) sit this far behind the tread centre.
# A centred 0.18 m sole leaves 3.5 cm between toe and the next riser, and the
# simulated foot touches a riser face ~1.5 cm before its sphere toe does
# (footstep_tread.TOE_CONTACT_REACH_M): run 20261109_112507 model_19200 landed
# tread 2 at heel +4.0..+4.7 cm, and lift-offs with < 3 cm toe gap scuffed the
# riser ahead in 20/30 cases at 4-8 cm (>= 5 cm: 5/36). 1.5 cm back: heel
# +2.0 cm, toe gap 5.0 cm.
TREAD_TARGET_BACK_M = 0.015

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

