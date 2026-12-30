"""Batched footstep targets and the geometric full-sole tread checks."""
from __future__ import annotations

import torch

OBS_WIDTH = 22
METRIC_CONTRACT = "footstep_target_v1"

# Tread targets (planned sole centres) sit this far behind the tread centre.
# A centred 0.18 m sole leaves 3.5 cm between toe and the next riser, and the
# simulated foot touches a riser face ~1.5 cm before its sphere toe does
# (TOE_CONTACT_REACH_M below): run 20261109_112507 model_19200 landed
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


# Replay probe only (replay.py, replay.tread_target_shift_m; patch 74b moved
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
    its x grading radius; patch 86: pay ``weight`` x (1 .. ``floor``)."""
    global APPROACH_LAST_GAP_M, PRE_RISER_RADIUS_M, PRE_RISER_WEIGHT, PRE_RISER_FLOOR
    APPROACH_LAST_GAP_M = float(gap_m)
    PRE_RISER_RADIUS_M = float(radius_m)
    PRE_RISER_WEIGHT = float(weight)
    PRE_RISER_FLOOR = TREAD_QUALITY_FLOOR if floor is None else float(floor)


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


# Training acceptance (full_sole=False). A centre-only rule paid landings
# with the heel 3-8 cm off the tread front, followed by forward replants and
# toe-riser contact (run 20261030_133621: 15 of 17 tread hits).
# 0.03 -> 0.01 (patch 38): with 3 cm allowed, placement drifted back to the
# limit and past it (run 20261101_202412 model_5000: heel median 1.5 cm
# behind the edge, 6/39 landings > 3 cm, 3/10 rollouts without a missed
# stair step vs 10/10 at model_4000/4700). Taller risers need the heel on.
TREAD_HEEL_OVERHANG_M = 0.01     # heel may overhang the tread front edge
SPOT_TOE_CLEARANCE_M = 0.02      # spot: toe this far before the first riser
# Patch 53: a tread hit pays by placement. A binary hit let the policy land at
# the acceptance limit (run 20261106_151951 model_14200, 4 cm: tread 1-2 heel
# median -0.1 cm vs the 1 cm overhang limit, misses at exactly -1.0 cm).
TREAD_QUALITY_FLOOR = 0.5        # pay at the acceptance limit, 1.0 at the planned centre
# The simulated foot touches a riser face when its sphere toe (sole_bounds
# x_max) is ~1.5 cm short of it: run 20261109_112507, all 435 riser-contact
# frames (F_y 0, F_x backwards) with the toe 1.4-2.0 cm behind the riser line;
# loaded feet stop 0.9-1.4 cm short. The URDF foot is four 5 mm spheres, so
# the extra reach comes from the simulated asset (collision or contact offset).
TOE_CONTACT_REACH_M = 0.015
# Patch 79: the pre-riser stance foot (last approach target) is graded by its
# x error over this radius (None: the level_radius grading of patch 72). Set
# from the footstep_clock.pre_riser config via configure_pre_riser.
PRE_RISER_RADIUS_M = None
# Patch 86: pre-riser pay = PRE_RISER_WEIGHT x (1 at the target, PRE_RISER_FLOOR
# at the radius). Under ramped randomisation (patch 85 gate, 139100) the stance
# drifted from 13 to 19 cm with the default 1 x (1 .. 0.5), worth about 2% of
# the episode's acquisition pay (patch 79), and the 20 cm tread-1 heel fell
# from +1.9 to +0.8 cm.
PRE_RISER_WEIGHT = 1.0
PRE_RISER_FLOOR = TREAD_QUALITY_FLOOR
# Patch 91: short tread landings pay 0 when the heel is this far past the
# tread's front edge (None: TREAD_QUALITY_FLOOR at the overhang limit, as
# before). Replays g87-g90, 242 first landings on 20 cm: heel <= -1 cm 59/59
# fell, -1..0 cm 29/48, yet both were paid 0.50-0.58; the fall comes 1.2-1.4 s
# later, about the half-life of the 0.99 discount at 50 Hz. Set from
# footstep_clock.tread_heel_zero_m (configure_tread_heel_zero).
TREAD_HEEL_ZERO_M = None
# Patch 92: long tread landings pay 0 when the toe is this far before the next
# riser line (None: TREAD_QUALITY_FLOOR at the contact reach, as before). With
# only the short side at 0, patch 91 landed treads 2 and 3 2-3 cm long
# (replays g91, 139100 and 145100; p85 139100 +0.3), the toe 1.7-2.0 cm before
# riser 3, where the simulated foot touches it: 10 of 22 strike robots. Set
# from footstep_clock.tread_toe_zero_m (configure_tread_toe_zero).
TREAD_TOE_ZERO_M = None
# Run O: tread landings further than this to the side of their target lose pay,
# down to TREAD_QUALITY_FLOOR at ``level_radius`` like every other target (None:
# the side is not graded, as before). Run N landed treads 1 to 3 9.6, 7.5 and
# 6.2 cm beside their targets at full pay. Set from
# footstep_clock.tread_side_free_m (configure_tread_side_free).
TREAD_SIDE_FREE_M = None
# Patch 98: training acceptance needs the toe at least this far before the
# next riser line on every tread, and before the first riser at the stop (None:
# toe up to the riser line on treads, SPOT_TOE_CLEARANCE_M at the stop, as
# before). p97 139100 landed tread 2 at 12-18 cm with the toe 2.2 cm before
# riser 3 (median), where its grading pay ends, and 26 of 33 riser-3 strike
# events were that loaded toe; the policy lands at whatever limit acceptance
# sets (patches 38, 53). Set from footstep_clock.landing_toe_clearance_m.
LANDING_TOE_CLEARANCE_M = None


def configure_tread_heel_zero(heel_zero_m) -> None:
    """Patch 91: grade short tread landings to 0 at ``heel_zero_m`` (None: off)."""
    global TREAD_HEEL_ZERO_M
    TREAD_HEEL_ZERO_M = None if heel_zero_m is None else float(heel_zero_m)


def configure_landing_toe_clearance(clearance_m) -> None:
    """Patch 98: accept tread and stop landings only with the toe
    ``clearance_m`` before the riser ahead (None: off)."""
    global LANDING_TOE_CLEARANCE_M
    LANDING_TOE_CLEARANCE_M = None if clearance_m is None else float(clearance_m)


def configure_tread_toe_zero(toe_zero_m) -> None:
    """Patch 92: grade long tread landings to 0 with the toe ``toe_zero_m``
    before the next riser line (None: off)."""
    global TREAD_TOE_ZERO_M
    TREAD_TOE_ZERO_M = None if toe_zero_m is None else float(toe_zero_m)


def configure_tread_side_free(side_free_m) -> None:
    """Run O: grade tread landings more than ``side_free_m`` beside their
    target (None: off)."""
    global TREAD_SIDE_FREE_M
    TREAD_SIDE_FREE_M = None if side_free_m is None else float(side_free_m)


def tread_placement_quality(*, sole_bounds, targets, feet, first_riser_x,
                            tread_depth, riser_height, step_count,
                            sole_centre=None, level_radius=None):
    """[N] acquisition pay factor of the assigned foot.

    Treads: 1.0 with the sole centre on the planned target, falling linearly
    with the x error to TREAD_QUALITY_FLOOR at either physical limit:
    backwards where the heel reaches the TREAD_HEEL_OVERHANG_M acceptance
    limit, forwards where the toe reaches the riser ahead
    (TOE_CONTACT_REACH_M short of the tread end), and below. The first
    platform target has the same short side, but no riser ahead: long landings
    are graded as on level ground (patch 129; before, a heel 5 cm past the
    platform edge paid 0 since patch 92, and half of run H's short landings
    with a small command delay were on the platform).

    Other targets (flat tiles, approach, the ground placement before the
    riser, platform): 1.0 when ``level_radius`` is None; else (patch 72) the
    same grading by horizontal distance, TREAD_QUALITY_FLOOR at
    ``level_radius`` (the acceptance radius). Patch 71 model_103600 landed
    3.7 cm short of flat targets (0.33 m/s for 0.35: ~0.8 cm per step,
    settled at 0.8 / 0.2 behind the rolling targets) at full pay, and the
    same gait landed the first 20 cm step 2.3 cm short of a 2.75 cm heel
    budget; the pre-riser placement was overshot by 3-8 cm at full pay on
    every checkpoint, +7-8 cm on every 6 cm failure.
    """
    n = sole_bounds.shape[0]
    target_x = targets[:, 0, 0]
    index = torch.round((target_x - first_riser_x) / tread_depth - 0.5).long()
    tread = ((target_x >= first_riser_x) & (index >= 0) & (index < step_count)
             & (riser_height > 0))
    b = sole_bounds[torch.arange(n, device=sole_bounds.device), feet[:, 0].long()]
    centre_x = 0.5 * (b[:, 0] + b[:, 1])
    half = 0.5 * (b[:, 1] - b[:, 0])
    start = first_riser_x + index.to(target_x.dtype) * tread_depth
    back = target_x - (start - TREAD_HEEL_OVERHANG_M + half)
    ahead = (start + tread_depth - TOE_CONTACT_REACH_M - half) - target_x
    offset = centre_x - target_x
    limit = torch.where(offset < 0, back, ahead)
    error = (offset.abs() / limit.clamp_min(1e-3)).clamp(0.0, 1.0)
    quality = 1.0 - (1.0 - TREAD_QUALITY_FLOOR) * error
    if TREAD_HEEL_ZERO_M is not None:
        # Patch 91: backwards, 1 at the target to 0 with the heel at
        # start + TREAD_HEEL_ZERO_M (and below); forwards unchanged.
        zero = target_x - (start + TREAD_HEEL_ZERO_M + half)
        short = (1.0 - (-offset) / zero.clamp_min(1e-3)).clamp(0.0, 1.0)
        quality = torch.where(offset < 0, short, quality)
    if TREAD_TOE_ZERO_M is not None:
        # Patch 92: forwards, 1 at the target to 0 with the toe at
        # start + tread_depth - TREAD_TOE_ZERO_M (and beyond).
        zero = (start + tread_depth - TREAD_TOE_ZERO_M - half) - target_x
        long = (1.0 - offset / zero.clamp_min(1e-3)).clamp(0.0, 1.0)
        quality = torch.where(offset > 0, long, quality)
    level_long = 1.0 - (1.0 - TREAD_QUALITY_FLOOR) * (offset / (level_radius or 0.125)).clamp(0.0, 1.0)
    quality = torch.where((index == step_count - 1) & (offset > 0), level_long, quality)
    if TREAD_SIDE_FREE_M is not None and level_radius is not None:
        side = 0.5 * (b[:, 2] + b[:, 3]) - targets[:, 0, 1]
        beside = ((side.abs() - TREAD_SIDE_FREE_M) / (level_radius - TREAD_SIDE_FREE_M)).clamp(0.0, 1.0)
        quality = quality * (1.0 - (1.0 - TREAD_QUALITY_FLOOR) * beside)
    other = torch.ones_like(quality)
    if level_radius is not None:
        c = sole_centre[torch.arange(n, device=sole_centre.device), feet[:, 0].long(), :2]
        distance = torch.linalg.vector_norm(c - targets[:, 0, :2], dim=-1)
        other = 1.0 - (1.0 - TREAD_QUALITY_FLOOR) * (distance / level_radius).clamp(0.0, 1.0)
    if PRE_RISER_RADIUS_M is not None:
        # Patch 79: the pre-riser stance decides both big steps after it
        # (126600 walk-stop replays: centre 15.3-17.3 cm before the riser
        # climbed, <= 15.0 landed tread 2 and the top short, >= 18.0 tread 1).
        pre = (riser_height > 0) & ((target_x - (first_riser_x - APPROACH_LAST_GAP_M)).abs() < 1e-3)
        x_error = (centre_x - target_x).abs()
        graded = PRE_RISER_WEIGHT * (
            1.0 - (1.0 - PRE_RISER_FLOOR) * (x_error / PRE_RISER_RADIUS_M).clamp(0.0, 1.0))
        other = torch.where(pre, graded, other)
    return torch.where(tread, quality, other)


def qualified_tread_mask(*, sole_bounds, vertical_force, targets, feet, valid,
                         first_riser_x, tread_depth, riser_height, step_count,
                         half_width, margin_m=0.005, height_tolerance_m=0.01,
                         support_force_n=30.0, approach_steps=0, full_sole=True):
    """Return [N,2] valid support on CURRENT target's level/tread.

    full_sole=True: the whole sole lies inside the cell (strict, evaluation).
    full_sole=False (training advancement): treads: heel at most
    TREAD_HEEL_OVERHANG_M over the front edge and, below a further riser, toe
    not past it; spot: centre on the cell and toe SPOT_TOE_CLEARANCE_M before
    the first riser (both toe limits LANDING_TOE_CLEARANCE_M when set, patch
    98); platform targets: centre at or past their cell start
    (an overshoot on the platform still completes the plan; patch 59 for the
    first platform target).
    Both require the sole flat on that level, loaded, and inside the course.

    Target XYZ denotes a planned sole centre. The active stair level comes from
    the current target's height; platform targets are checked against the
    platform surface. Only the assigned foot may pass. Approach targets are
    level-0 ground cells of one tread depth centred on the target, checked
    exactly like treads.
    """
    if approach_steps < 0:
        raise ValueError('approach_steps must be non-negative')
    n = sole_bounds.shape[0]
    if sole_bounds.shape != (n, 2, 6) or vertical_force.shape != (n, 2):
        raise ValueError('invalid sole/contact shapes')
    if targets.shape != (n, 2, 4) or feet.shape != (n, 2) or valid.shape != (n, 2):
        raise ValueError('invalid target shapes')
    for v in (first_riser_x, tread_depth, riser_height):
        if v.shape != (n,):
            raise ValueError('course parameters must be per-environment')
    if step_count < 1 or half_width <= 0 or margin_m < 0 or height_tolerance_m <= 0 or support_force_n <= 0:
        raise ValueError('invalid geometry or support parameters')
    if bool((tread_depth <= 2 * margin_m).any()) or bool((riser_height < 0).any()):
        raise ValueError('invalid stair dimensions')
    target_z = targets[:, 0, 2]
    target_x = targets[:, 0, 0]
    # Use target sequence's actual X to distinguish the two platform goals.
    # Both have the same upper-platform height but different tread intervals.
    # Approach targets sit on their own grid (approach_target_x).
    on_stairs = target_x >= first_riser_x
    index_float = torch.where(
        on_stairs, (target_x - first_riser_x) / tread_depth - 0.5,
        (target_x - first_riser_x + APPROACH_LAST_GAP_M) / tread_depth - 1.0)
    index = torch.round(index_float).long()
    # Tread targets sit TREAD_TARGET_BACK_M behind their centre.
    on_grid = torch.where(
        on_stairs,
        tread_target_x(first_riser_x, tread_depth, index, step_count) - target_x,
        (index_float - index.to(index_float.dtype)) * tread_depth)
    good_index = ((on_grid.abs() < 1e-3 * tread_depth)
                  & (on_stairs | (index < 0))
                  & (index >= -approach_steps) & (index < step_count + 2))
    level = torch.where(index < 0, torch.zeros_like(index), (index + 1).clamp(1, step_count))
    plausible_height = ((target_z - level.to(target_z.dtype) * riser_height).abs() <= height_tolerance_m)
    good_level = good_index & plausible_height
    # Stair and platform cells are the real treads; approach cells are one
    # tread depth centred on the target.
    start = torch.where(on_stairs, first_riser_x + index.to(target_x.dtype) * tread_depth,
                        target_x - 0.5 * tread_depth)
    end = start + tread_depth
    x_min, x_max, y_min, y_max, z_min, z_max = sole_bounds.unbind(-1)
    if full_sole:
        in_cell = ((x_min >= (start[:, None] + margin_m)) &
                   (x_max <= (end[:, None] - margin_m)))
    else:
        centre_x = 0.5 * (x_min + x_max)
        in_cell = (centre_x >= start[:, None]) & (centre_x <= end[:, None])
        k = index[:, None]
        tread = (k >= 0) & (k < step_count)
        heel_on = x_min >= start[:, None] - TREAD_HEEL_OVERHANG_M
        clearance = LANDING_TOE_CLEARANCE_M
        toe_clear = (k >= step_count - 1) | (x_max <= end[:, None] - (clearance or 0.0))
        spot_toe = x_max <= first_riser_x[:, None] - (
            SPOT_TOE_CLEARANCE_M if clearance is None else clearance)
        in_cell = torch.where(
            tread, heel_on & toe_clear,
            torch.where(k < 0, in_cell & spot_toe,
                        torch.where(k >= step_count,
                                    centre_x >= start[:, None], in_cell)))
    good = (in_cell &
            (y_min >= (-half_width + margin_m)) &
            (y_max <= (half_width - margin_m)) &
            ((z_min - target_z[:, None]).abs() <= height_tolerance_m) &
            ((z_max - target_z[:, None]).abs() <= height_tolerance_m) &
            (vertical_force >= support_force_n))
    assigned = torch.arange(2, device=feet.device)[None, :] == feet[:, 0, None]
    # Zero-riser rows are flat tiles in mixed training: nothing to qualify.
    stairs = (riser_height > 0)[:, None]
    return good & assigned & good_level[:, None] & valid[:, :1] & stairs


def contact_landing_mask(*, sole_centre, supported, targets, feet, first_riser_x,
                         tread_depth, riser_height, step_count, judged):
    """[N,2] the loaded target foot stands on its target: centre within half a
    tread of it along x (on the platform also further on), and within half a
    riser (at least 2 cm) in height. ``judged`` [N]: rows to judge. The
    deployment sequence judges landings this way.

    The tread check wants a sole flat within 1 cm and the toe 2 cm before the
    riser; Unitree's walk touches down 1.1 cm tilted, so with half the residual
    the plan refused 53 of 390 good floor landings and asked for the step again
    (run N 158100, replays gP, 2026-12-29). On eight steps it refused landings
    whose toes were 1 to 2 cm up at touchdown and flat 0.1 s later; a landing
    counts only at touchdown, so 31 of 49 falls began there (gS, 2026-12-30).
    """
    target = targets[:, 0]
    offset = sole_centre - target[:, None, :3]
    tolerance = (0.5 * riser_height).clamp_min(0.02)
    assigned = feet[:, :1] == torch.arange(2, device=feet.device)[None]
    platform = target[:, 0] > first_riser_x + step_count * tread_depth
    judged = judged & (riser_height > 0)
    half = 0.5 * tread_depth[:, None]
    return (judged[:, None] & assigned & supported
            & (offset[..., 0] >= -half) & ((offset[..., 0] <= half) | platform[:, None])
            & (offset[..., 2].abs() <= tolerance[:, None]))


def qualified_flat_mask(
    *, sole_centre, sole_bounds, vertical_force, targets, feet, valid,
    half_width, xy_tolerance_m=0.08, ground_tolerance_m=0.025,
    support_force_n=30.0,
):
    """Qualify assigned-foot placement on flat ground.

    Geometric/contact-force approximation, not contact-patch proof.
    New touchdown detection remains the FootstepRuntime's responsibility.
    """
    n = sole_centre.shape[0]
    if (
        sole_centre.shape != (n, 2, 3)
        or sole_bounds.shape != (n, 2, 6)
        or vertical_force.shape != (n, 2)
        or targets.shape != (n, 2, 4)
        or feet.shape != (n, 2)
        or valid.shape != (n, 2)
    ):
        raise ValueError("invalid flat landing shapes")
    if min(half_width, xy_tolerance_m, ground_tolerance_m, support_force_n) <= 0:
        raise ValueError("invalid flat landing parameters")

    target = targets[:, 0, :3]
    xy_error = torch.linalg.vector_norm(
        sole_centre[..., :2] - target[:, None, :2], dim=-1
    )
    ground_error = (
        sole_bounds[..., 4] - target[:, None, 2]
    ).abs()

    lateral_ok = (
        (sole_bounds[..., 2] >= -half_width)
        & (sole_bounds[..., 3] <= half_width)
    )
    assigned = (
        torch.arange(2, device=feet.device)[None, :]
        == feet[:, 0, None]
    )

    return (
        assigned
        & valid[:, :1]
        & (xy_error <= xy_tolerance_m)
        & (ground_error <= ground_tolerance_m)
        & lateral_ok
        & (vertical_force >= support_force_n)
    )
