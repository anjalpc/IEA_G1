"""Gait clock: swing / double-support phase and rolling footstep targets on flat tiles."""
from __future__ import annotations

import math

import torch

# Nominal cadence: one touchdown per planned footstep at the fixed forward
# command. Step period = step length / command = 0.25 m / 0.35 m/s ~= 0.71 s.
# Single source of truth for the clock and the flat-ground step length.
NOMINAL_STEP_LENGTH_M = 0.25
NOMINAL_SINGLE_SUPPORT_S = 0.50
NOMINAL_DOUBLE_SUPPORT_S = 0.20


class FootstepGaitClock:
    """Per-environment stance/swing clock synchronized to target assignments.

    Interval order for each assigned foot:
        first double support -> assigned-foot swing -> final double support.
    A new verified touchdown can synchronize the clock to the next target.
    A missed target cannot advance the planner solely because time expires.
    """

    def __init__(self, *, num_envs: int, device: str | torch.device,
                 single_support_s: float, double_support_s: float):
        for name, value in (("single_support_s", single_support_s),
                            ("double_support_s", double_support_s)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.single_support_s = float(single_support_s)
        self.double_support_s = float(double_support_s)
        self.elapsed_s = torch.zeros(num_envs, device=device)

    @property
    def step_period_s(self) -> float:
        return 2 * (self.single_support_s + self.double_support_s)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.elapsed_s[slice(None) if env_ids is None else env_ids] = 0.0

    def update(self, *, dt: float, acquired: torch.Tensor | None = None) -> None:
        """Advance once per policy step; acquisition resets corresponding phase.

        On target miss the clock cycles but the target index remains unchanged.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if acquired is not None:
            if acquired.shape != (self.num_envs,) or acquired.dtype != torch.bool:
                raise ValueError("acquired must be per-environment bool")
            if acquired.device != self.device:
                raise ValueError("acquired device mismatch")
        # The periodic gait is independent of target acquisition.
        self.elapsed_s = torch.remainder(self.elapsed_s + dt, self.step_period_s)

    def features(self, *, target_foot: torch.Tensor,
                 valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return [N,2] clock, [N,2] desired swing, [N,2] desired stance.

        Foot columns are [left, right]; double support requests both in stance.
        Clock is 2-D sine/cosine. Opposite target-foot assignment shifts it
        by half a gait cycle, preserving the alternating-foot convention.
        """
        if target_foot.shape != (self.num_envs,) or valid.shape != (self.num_envs,):
            raise ValueError("target_foot and valid must be per-environment vectors")
        if valid.dtype != torch.bool or target_foot.device != self.device or valid.device != self.device:
            raise ValueError("invalid validity dtype or device")
        if torch.any(valid & ((target_foot != 0) & (target_foot != 1))):
            raise ValueError("valid target foot must be left (0) or right (1)")

        # Two double-support and two alternating single-support phases.
        # Target assignment does not determine which leg swings.
        angle = 2 * torch.pi * self.elapsed_s / self.step_period_s
        clock = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
        ds = self.double_support_s
        ss = self.single_support_s
        left_swing = (self.elapsed_s >= ds) & (self.elapsed_s < ds + ss)
        right_swing = ((self.elapsed_s >= ss + 2 * ds)
                       & (self.elapsed_s < 2 * (ss + ds)))
        swing = torch.stack((left_swing, right_swing), dim=-1) & valid[:, None]
        # No valid target (plan complete): stand, both feet in stance.
        stance = ~swing
        return (torch.where(valid[:, None], clock, torch.zeros_like(clock)),
                swing.to(self.elapsed_s.dtype),
                stance.to(self.elapsed_s.dtype))


DOUBLE_SUPPORT_FRACTION = 0.15   # of one cycle, each of the two
SINGLE_SUPPORT_FRACTION = 0.35   # of one cycle, each swing
STAND_SPEED_MPS = 0.1            # below this and STAND_YAW_RATE: stand
STAND_YAW_RATE_RADPS = 0.1
PERIOD_SLOW_SPEED_MPS = 0.1      # period_slow_s applies at or below this speed
PERIOD_FAST_SPEED_MPS = 0.6      # period_fast_s applies at or above this speed
# Uncommanded rotation: yaw-rate error averaged over each full gait cycle.
# The in-step pelvis twist cancels over a cycle; a steady drift does not.
# Rates only: no heading is stored, a past turn is never undone.
YAW_DRIFT_STD_RADPS = 0.035       # 2 deg/s cycle-average error costs 1.0
APPROACH_STEP_TOLERANCE = 0.25    # last approach step may be this much longer than normal
MAX_RISER_M = 0.20                # highest riser the course generator builds


def validate_clock_cfg(cfg) -> dict | None:
    """Return the normalised ``footstep_clock`` config, or None if disabled.

    ``period_stairs_per_m`` and ``period_stairs_rise_from_m`` are optional
    (default 0: one stair cycle for every riser, as before patch 57).
    """
    if cfg in (None, {}):
        return None
    if not isinstance(cfg, dict):
        raise ValueError("footstep_clock must be a mapping")
    if not bool(cfg.get("enabled", False)):
        return None
    required = {"enabled", "period_slow_s", "period_fast_s", "period_stairs_s",
                "period_jitter", "max_stride_m"}
    optional = {"period_stairs_per_m", "period_stairs_rise_from_m", "period_level_s",
                "level_rewards_off", "level_rewards_start_s", "level_rewards_paid_after_climb",
                "walk_in", "pre_riser", "tread_heel_zero_m",
                "tread_toe_zero_m", "tread_side_free_m", "landing_toe_clearance_m", "approach_step_tolerance",
                "other_foot_after_climb", "floor_landing_by_contact",
                "stair_landing_by_contact"}
    unknown = set(cfg) - required - optional
    if unknown:
        raise ValueError(f"unknown footstep_clock keys: {sorted(unknown)}")
    if not required <= set(cfg):
        raise ValueError(f"footstep_clock needs keys {sorted(required)}")
    slow, fast = float(cfg["period_slow_s"]), float(cfg["period_fast_s"])
    if not 0.4 <= fast <= slow <= 2.0:
        raise ValueError("footstep_clock needs 0.4 <= period_fast_s <= period_slow_s <= 2.0")
    stairs = float(cfg["period_stairs_s"])
    if not 0.6 <= stairs <= 2.0:
        raise ValueError("footstep_clock.period_stairs_s must be in [0.6, 2.0]")
    per_m = float(cfg.get("period_stairs_per_m", 0.0))
    if not 0.0 <= per_m <= 5.0:
        raise ValueError("footstep_clock.period_stairs_per_m must be in [0, 5] s/m")
    rise_from = float(cfg.get("period_stairs_rise_from_m", 0.0))
    if not 0.0 <= rise_from <= MAX_RISER_M:
        raise ValueError("footstep_clock.period_stairs_rise_from_m must be in [0, 0.20]")
    if stairs + per_m * (MAX_RISER_M - rise_from) > 2.0:
        raise ValueError("footstep_clock: the stair cycle on a 20 cm riser must be <= 2.0 s")
    jitter = float(cfg["period_jitter"])
    if not 0.0 <= jitter <= 0.3:
        raise ValueError("footstep_clock.period_jitter must be in [0, 0.3]")
    stride = float(cfg["max_stride_m"])
    if not 0.2 <= stride <= 0.8:
        raise ValueError("footstep_clock.max_stride_m must be in [0.2, 0.8]")
    level = cfg.get("period_level_s")
    if level is not None and not 0.4 <= float(level) <= 2.0:
        raise ValueError("footstep_clock.period_level_s must be in [0.4, 2.0]")
    out_level = {} if level is None else {"period_level_s": float(level)}
    tolerance = cfg.get("approach_step_tolerance")
    if tolerance is not None:
        if not 0.0 <= float(tolerance) <= 0.75:
            raise ValueError("footstep_clock.approach_step_tolerance must be in [0, 0.75]")
        out_level["approach_step_tolerance"] = float(tolerance)
    for key in ("other_foot_after_climb", "floor_landing_by_contact", "stair_landing_by_contact"):
        if key in cfg:
            if not isinstance(cfg[key], bool):
                raise ValueError(f"footstep_clock.{key} must be true or false")
            out_level[key] = cfg[key]
    off = cfg.get("level_rewards_off", False)
    if not isinstance(off, bool):
        raise ValueError("footstep_clock.level_rewards_off must be true or false")
    if off:
        out_level["level_rewards_off"] = True
    start = float(cfg.get("level_rewards_start_s", 0.0))
    if not 0.0 <= start <= 3.0 or (start > 0.0 and not off):
        raise ValueError("footstep_clock.level_rewards_start_s must be in [0, 3] and needs level_rewards_off")
    if start > 0.0:
        out_level["level_rewards_start_s"] = start
    after = cfg.get("level_rewards_paid_after_climb", False)
    if not isinstance(after, bool) or (after and not off):
        raise ValueError("footstep_clock.level_rewards_paid_after_climb must be true or false and needs level_rewards_off")
    if after:
        out_level["level_rewards_paid_after_climb"] = True
    pre = cfg.get("pre_riser")
    if pre is not None:
        if (not isinstance(pre, dict) or not {"gap_m", "radius_m"} <= set(pre)
                or set(pre) - {"gap_m", "radius_m", "weight", "floor"}):
            raise ValueError("footstep_clock.pre_riser needs gap_m and radius_m (optional weight, floor)")
        gap, radius = float(pre["gap_m"]), float(pre["radius_m"])
        weight, floor = float(pre.get("weight", 1.0)), float(pre.get("floor", 0.5))
        # Patch 91: down to 11 cm (sole 18.1 cm: toe 2 cm before the riser,
        # outside the 1.5 cm contact reach); 137100 stands about 13 cm back.
        if (not 0.11 <= gap <= 0.20 or not 0.01 <= radius <= 0.125
                or not 1.0 <= weight <= 20.0 or not 0.0 <= floor <= 0.5):
            raise ValueError("footstep_clock.pre_riser: gap_m in [0.11, 0.20], radius_m in [0.01, 0.125], "
                             "weight in [1, 20], floor in [0, 0.5]")
        out_level["pre_riser"] = {"gap_m": gap, "radius_m": radius, "weight": weight, "floor": floor}
    zero = cfg.get("tread_heel_zero_m")
    if zero is not None:
        # Patch 91: the planned tread-1 heel is about +1.95 cm, so the zero
        # point must stay behind it.
        if not -0.01 <= float(zero) <= 0.015:
            raise ValueError("footstep_clock.tread_heel_zero_m must be in [-0.01, 0.015]")
        out_level["tread_heel_zero_m"] = float(zero)
    toe = cfg.get("tread_toe_zero_m")
    if toe is not None:
        # Patch 92: the simulated toe touches a riser 1.4-2.0 cm before it,
        # and the planned toe is about 5 cm before the next riser.
        if not 0.015 <= float(toe) <= 0.04:
            raise ValueError("footstep_clock.tread_toe_zero_m must be in [0.015, 0.04]")
        out_level["tread_toe_zero_m"] = float(toe)
    side = cfg.get("tread_side_free_m")
    if side is not None:
        if not 0.0 <= float(side) <= 0.10:
            raise ValueError("footstep_clock.tread_side_free_m must be in [0, 0.10]")
        out_level["tread_side_free_m"] = float(side)
    clearance = cfg.get("landing_toe_clearance_m")
    if clearance is not None:
        # Patch 98: the simulated toe touches a riser 1.4-2.0 cm before it;
        # the planned toe is about 4.75 cm before the next riser.
        if not 0.02 <= float(clearance) <= 0.04:
            raise ValueError("footstep_clock.landing_toe_clearance_m must be in [0.02, 0.04]")
        out_level["landing_toe_clearance_m"] = float(clearance)
    from ..mdp.walk_in import validate_walk_in_cfg
    walk_in = validate_walk_in_cfg(cfg.get("walk_in"))
    if walk_in is not None:
        out_level["walk_in"] = walk_in
    return {**out_level, "enabled": True, "period_slow_s": slow, "period_fast_s": fast,
            "period_stairs_s": stairs, "period_stairs_per_m": per_m,
            "period_stairs_rise_from_m": rise_from,
            "period_jitter": jitter, "max_stride_m": stride}


def stair_period(riser_height, scale, cfg):
    """[N] stair cycle time: ``period_stairs_s`` up to
    ``period_stairs_rise_from_m``, ``period_stairs_per_m`` longer per metre of
    riser above it, times the episode's jitter scale (patch 57).

    A higher riser needs a higher, longer swing; on the fixed 1.25 s cycle
    the 6 cm climbs were clean between 1.14 and 1.23 s and scuffed the
    tread nose from 1.24 s on (run 20261109_083412 model_18200), so the
    verified heights keep their cycle and only higher risers get longer.
    """
    if riser_height.shape != scale.shape:
        raise ValueError("riser height and scale shapes differ")
    extra = (riser_height - cfg.get("period_stairs_rise_from_m", 0.0)).clamp_min(0.0)
    return scale * (cfg["period_stairs_s"] + cfg.get("period_stairs_per_m", 0.0) * extra)


def walk_period(forward_speed, scale, level, cfg):
    """[N] cycle time of rolling rows. Without ``period_level_s``:
    speed_period everywhere. With it (patch 67): level rows (flat tiles,
    and stair tiles after the climb) walk a fixed ``period_level_s`` cycle
    (times jitter, same stride cap), the rhythm of the frozen Unitree
    teacher, whose own gait keeps ~0.57 s at every speed (3.5 steps/s
    measured at 0.35 / 0.5 / 0.6 m/s, run 20261116_170635 gate replays);
    the stair approach keeps speed_period, whose longer steps lead into one
    foot per tread. No per-episode jitter on level rows: the teacher's
    rhythm does not vary, and with jitter its own walk drifts in and out of
    the clock's phase (0.56 s teacher vs 0.59 s clock: lift-off phase slid
    0.02-0.11 per cycle, replay ck_tea_035), which the clock terms charge.
    """
    period = speed_period(forward_speed, scale, cfg)
    if "period_level_s" not in cfg:
        return period
    fixed = torch.minimum(torch.full_like(period, cfg["period_level_s"]),
                          cfg["max_stride_m"] / forward_speed.abs().clamp_min(1e-6))
    return torch.where(level, fixed, period)


def speed_period(forward_speed, scale, cfg):
    """[N] cycle time for the commanded forward speed: linear from
    period_slow_s (<= 0.1 m/s) to period_fast_s (>= 0.6 m/s), times the
    episode's jitter scale, then shortened if the stride (speed x cycle)
    would exceed max_stride_m."""
    if forward_speed.shape != scale.shape:
        raise ValueError("speed and scale shapes differ")
    speed = forward_speed.abs()
    blend = ((speed - PERIOD_SLOW_SPEED_MPS)
             / (PERIOD_FAST_SPEED_MPS - PERIOD_SLOW_SPEED_MPS)).clamp(0.0, 1.0)
    period = scale * (cfg["period_slow_s"] + blend * (cfg["period_fast_s"] - cfg["period_slow_s"]))
    return torch.minimum(period, cfg["max_stride_m"] / speed.clamp_min(1e-6))


def moving(command):
    """[N] True when the command asks for walking rather than standing."""
    return ((command[:, 0].abs() >= STAND_SPEED_MPS)
            | (command[:, 1].abs() >= STAND_SPEED_MPS)
            | (command[:, 2].abs() >= STAND_YAW_RATE_RADPS))


def clock_schedule(phase):
    """Return ([N,2] scheduled swing [left,right], [N] assigned foot).

    The assigned foot is the one swinging now, or next in double support:
    left from the start of the cycle until its swing ends, then right.
    """
    if bool(((phase < 0) | (phase >= 1)).any()):
        raise ValueError("phase must be in [0, 1)")
    ds, ss = DOUBLE_SUPPORT_FRACTION, SINGLE_SUPPORT_FRACTION
    left = (phase >= ds) & (phase < ds + ss)
    right = (phase >= 2 * ds + ss) & (phase < 1.0)
    assigned = torch.where(phase < ds + ss, 0, 1).to(torch.long)
    return torch.stack((left, right), dim=-1), assigned


def follow_plan_foot(phase, was_swinging, plan_foot, rows):
    """[N] phase shifted half a cycle where a swing window has just opened
    for a foot the plan is not waiting for (after a miss the same foot
    swings again). Only rows in ``rows`` are touched; inside a swing nothing
    moves (an early hit already switches the plan to the next foot)."""
    swing, assigned = clock_schedule(phase)
    opened = swing.any(dim=-1) & ~was_swinging
    shift = rows & opened & (assigned != plan_foot)
    return torch.where(shift, torch.remainder(phase + 0.5, 1.0), phase)


def resync_phase(phase, gate, done, prev_supported, supported, reset):
    """Patch 75b probe: (phase [N], done [N]). Once per episode, at the first
    lift-off after the residual gate opens (gate > 0), the phase jumps to the
    start of that foot's swing window, so the clock matches the gait the
    residual takes over. ``reset`` rows clear ``done``."""
    ds, ss = DOUBLE_SUPPORT_FRACTION, SINGLE_SUPPORT_FRACTION
    done = done & ~reset
    lifted = prev_supported & ~supported
    armed = (gate > 0) & ~done
    left = armed & lifted[:, 0]
    right = armed & lifted[:, 1] & ~left
    phase = torch.where(left, torch.full_like(phase, ds),
                        torch.where(right, torch.full_like(phase, 2 * ds + ss), phase))
    return phase, done | left | right


def own_window(phase, foot):
    """[N] True during ``foot``'s swing window and the double support after
    it (left: phase 0.15-0.65, right: 0.65-1.0 and 0.0-0.15)."""
    ds, ss = DOUBLE_SUPPORT_FRACTION, SINGLE_SUPPORT_FRACTION
    left = (phase >= ds) & (phase < 2 * ds + ss)
    return torch.where(foot == 0, left, ~left)


def approach_steps_left(distance, step_len, tolerance=APPROACH_STEP_TOLERANCE):
    """[N] whole steps (>= 1) from the stance foot to the first stair
    placement ``distance`` ahead; a single last step may be longer than
    ``step_len`` by the fraction ``tolerance``. A passed placement counts as
    one step."""
    return torch.ceil(distance / step_len.clamp_min(1e-3) - tolerance).clamp_min(1.0)


OFF_BEAT_MIN_MOVE_M = 0.05       # a re-plant on the spot is not a step

# Rolling targets start from the stance foot's own previous target, moved a
# fraction ROLLING_ANCHOR_BLEND towards where that foot actually landed. Run
# 20261104_111123 model_9200 landed every flat step ~5 cm past its target
# (inside the 8 cm acquisition tolerance); with targets restarting from the
# landed foot (blend 1) the overshoot carried forward at no cost (0.49 m/s
# for 0.35 commanded) and footstep_target_progress paid for it. With blend b
# a steady overshoot o per step settles at o / b from the targets, so it
# keeps every hit only while o <= 0.08 b: 1.6 cm per step (~10% of a 0.15 m
# step) at 0.2. Errors fade over ~1/b steps (no position tracking: Unitree's
# 1 cm short steps and +-2 cm step noise keep >= 99% of hits in a 1-D
# simulation, the 9200 habit 25%). Beyond ROLLING_REANCHOR_M (a push, a
# stumble) the next target restarts from the stance foot.
ROLLING_ANCHOR_BLEND = 0.2
ROLLING_REANCHOR_M = 0.12


def rolling_origin(stance_xy, previous_xy, previous_valid):
    """[N,2] where the next rolling step starts: the stance foot's previous
    target moved ROLLING_ANCHOR_BLEND towards the stance foot when that
    target exists and is within ROLLING_REANCHOR_M, else the stance foot."""
    offset = stance_xy - previous_xy
    near = torch.linalg.vector_norm(offset, dim=-1) <= ROLLING_REANCHOR_M
    blended = previous_xy + ROLLING_ANCHOR_BLEND * offset
    return torch.where((previous_valid & near)[:, None], blended, stance_xy)

# Landing impact: sole downward speed at touchdown that costs nothing. The
# Unitree prior lands at 0.20 m/s (p90 0.24); run 20261031_212003 model_3700
# landed at 0.48 m/s on flat and 0.81 m/s on stairs (p90 1.0, peak normal
# force up to 6 body weights).
LANDING_FREE_SPEED_MPS = 0.3
# Swing height credit is capped from this fraction of the swing window
# down to 0 at its end: hovering high late in the window pays nothing.
# Run 20261031_180640 model_3100 held the sole 3-4 cm up for ~60% of the
# window and dropped it in the last tenth (touchdown 0.71 m/s on flat).
# Toes cross the risers at 0.07-0.42 of the window (model_3700), below it.
SWING_CAP_START = 0.5


def swing_progress(phase):
    """[N,2] progress through each foot's own swing window, in [0, 1);
    0 outside it."""
    ds, ss = DOUBLE_SUPPORT_FRACTION, SINGLE_SUPPORT_FRACTION
    left = (phase - ds) / ss
    right = (phase - (2 * ds + ss)) / ss
    progress = torch.stack((left, right), dim=-1)
    inside = (progress >= 0) & (progress < 1)
    return torch.where(inside, progress, torch.zeros_like(progress))


def late_swing_cap(progress):
    """[N,2] cap on swing height credit: 1 up to SWING_CAP_START of the
    window, then linear to 0 at its end."""
    return ((1.0 - progress) / (1.0 - SWING_CAP_START)).clamp(0.0, 1.0)


def landing_impact(prev_supported, supported, prev_vz, vz, rows):
    """[N] touchdown cost summed over feet: ((v - free) / free)^2 for the
    sole downward speed v above LANDING_FREE_SPEED_MPS, v the larger of this
    step's and the previous step's (contact may already have slowed it).
    [N,2] inputs; ``rows`` [N] where landings count."""
    landed = ~prev_supported & supported & rows[:, None]
    down = torch.maximum(-prev_vz, -vz).clamp_min(0.0)
    excess = ((down - LANDING_FREE_SPEED_MPS) / LANDING_FREE_SPEED_MPS).clamp_min(0.0)
    return (excess.square() * landed).sum(dim=-1)


def off_beat_steps(prev_supported, supported, liftoff_on_turn, liftoff_x,
                   foot_x, on_turn, rows):
    """Count off-beat steps and update the lift-off bookkeeping.

    All per-foot inputs are [N,2]; ``on_turn`` is True for the foot the clock
    is giving its turn (its swing window or the double support before it),
    ``rows`` [N] the rows where off-beat steps count. A step is off-beat
    when its foot lifted off outside its turn and moved at least
    OFF_BEAT_MIN_MOVE_M by touchdown. Returns ([N] count, liftoff_on_turn,
    liftoff_x)."""
    lifted = prev_supported & ~supported
    landed = ~prev_supported & supported
    liftoff_on_turn = torch.where(lifted, on_turn, liftoff_on_turn)
    liftoff_x = torch.where(lifted, foot_x, liftoff_x)
    moved = (foot_x - liftoff_x).abs() >= OFF_BEAT_MIN_MOVE_M
    off = landed & ~liftoff_on_turn & moved & rows[:, None]
    return off.sum(dim=-1).to(foot_x.dtype), liftoff_on_turn, liftoff_x


def missed_touchdown(prev_supported, supported, assigned_foot, rows, valid, hit):
    """[N] True where the foot whose target it is touched down without a hit.

    The first touchdown is the attempt (patch 52): every plan hit lands on
    the touchdown frame, so a later re-plant onto the same target is a
    correction, not a clean step. ``prev_supported``/``supported`` [N,2],
    ``assigned_foot`` [N] (0 left, 1 right), ``rows``/``valid``/``hit`` [N]."""
    landed = (~prev_supported & supported).gather(1, assigned_foot.long()[:, None]).squeeze(1)
    return rows & valid & landed & ~hit


def clock_features(phase, active):
    """[N,2] sin/cos of the cycle; zero while standing."""
    angle = 2 * math.pi * phase
    clock = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
    return torch.where(active[:, None], clock, torch.zeros_like(clock))


def yaw_drift_cost(cycle_yaw_error):
    """[N] cost >= 0: 0 when the cycle-average turn rate matches the command.

    Quadratic up to YAW_DRIFT_STD_RADPS, linear beyond (Huber), so the
    gradient never vanishes. The former 1 - exp(-q^2) saturated above
    ~4 deg/s: run 20261031_180640 model_3499 drifted 6 deg/s on flat with
    the cost at 1.0 on 100% of frames and nothing pulling it back.
    """
    q = (cycle_yaw_error / YAW_DRIFT_STD_RADPS).abs()
    return torch.where(q < 1.0, q * q, 2.0 * q - 1.0)


def follow_heading(heading, yaw, yaw_rate_command, dt, period_s):
    """[N] heading that rolling targets are laid along (patch 56).

    Follows the commanded turn at once and the measured root yaw with a
    one-cycle time constant, so the pelvis twist of each step (+-2.9 deg,
    phase-locked to the gait at p54 16200) does not swing the targets: laid
    along the instantaneous yaw, the 22-24 cm lane offset rotated each new
    target ~1.1 cm forward (flat +11% over the command) and locked in the
    heading offset of the first step. Still body-relative: a real heading
    change is followed within about one cycle, nothing older is kept.
    """
    predicted = heading + yaw_rate_command * dt
    error = torch.atan2(torch.sin(yaw - predicted), torch.cos(yaw - predicted))
    gain = (dt / period_s.clamp_min(dt)).clamp(max=1.0)
    out = predicted + gain * error
    return torch.atan2(torch.sin(out), torch.cos(out))


def heading_targets(stance_xy, swing_foot, root_yaw, command, period_s,
                    foot_separation_m, step_len=None):
    """[N,2,4] targets (x, y, z=0, yaw) and [N,2] feet for the next two steps.

    Slot 0: the swing foot, one step (speed x cycle / 2, or ``step_len``)
    ahead of the stance foot in its own lane, along the commanded heading at
    its touchdown (half a cycle after assignment). Slot 1: the following
    step of the other foot. A sideways command shifts each step by
    vy x cycle / 2.
    """
    n = stance_xy.shape[0]
    if (stance_xy.shape != (n, 2) or swing_foot.shape != (n,) or root_yaw.shape != (n,)
            or command.shape != (n, 3) or period_s.shape != (n,)):
        raise ValueError("invalid heading target shapes")
    if foot_separation_m <= 0:
        raise ValueError("foot_separation_m must be positive")
    side = torch.where(swing_foot == 0, 1.0, -1.0).to(stance_xy.dtype)
    half = 0.5 * period_s
    if step_len is None:
        step_len = command[:, 0] * half
    elif step_len.shape != (n,):
        raise ValueError("invalid step length shape")
    shift = command[:, 1] * half

    def step(origin, yaw, lane):
        forward = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
        left = torch.stack((-torch.sin(yaw), torch.cos(yaw)), dim=-1)
        return (origin + step_len[:, None] * forward
                + (lane * foot_separation_m + shift)[:, None] * left)

    yaw1 = root_yaw + command[:, 2] * half
    yaw2 = yaw1 + command[:, 2] * half
    first = step(stance_xy, yaw1, side)
    second = step(first, yaw2, -side)
    zero = torch.zeros_like(root_yaw)
    targets = torch.stack((
        torch.cat((first, zero[:, None], yaw1[:, None]), dim=-1),
        torch.cat((second, zero[:, None], yaw2[:, None]), dim=-1),
    ), dim=1)
    feet = torch.stack((swing_foot, 1 - swing_foot), dim=-1)
    return targets, feet


class RollingClockState:
    """Per-env clock phase, cycle time and the current rolling targets."""

    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.phase = torch.zeros(num_envs, device=self.device)
        self.period_scale = torch.ones(num_envs, device=self.device)
        self.period_s = torch.ones(num_envs, device=self.device)
        self.assigned = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.window = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.acquired = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.targets = torch.zeros((num_envs, 2, 4), device=self.device)
        self.feet = torch.zeros((num_envs, 2), dtype=torch.long, device=self.device)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.swinging = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.on_plan = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        # Stair plan completed: the row walks on like a flat tile.
        self.climbed = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        # [N,2] foot reached its target in its current swing window: the
        # swing is over, the rest of the window counts as stance.
        self.landed = torch.zeros((num_envs, 2), dtype=torch.bool, device=self.device)
        # Off-beat step bookkeeping: support last step, and per foot whether
        # its last lift-off was on its turn and where it lifted off.
        self.prev_supported = torch.zeros((num_envs, 2), dtype=torch.bool, device=self.device)
        self.liftoff_on_turn = torch.ones((num_envs, 2), dtype=torch.bool, device=self.device)
        # Landing impact bookkeeping: sole vertical speed last step, and
        # whether prev_supported is from this episode (not the reset).
        self.prev_sole_vz = torch.zeros((num_envs, 2), device=self.device)
        self.prev_toe_x = torch.zeros((num_envs, 2), device=self.device)
        self.swing_side = torch.zeros((num_envs, 2, 4), device=self.device)  # rewards.swing_sideways
        self.contact_armed = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.liftoff_x = torch.zeros((num_envs, 2), device=self.device)
        # An off-beat step happened since the last stair hit: the next hit
        # advances the plan but pays no acquisition.
        self.off_beat_since_hit = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.yaw_error_sum = torch.zeros(num_envs, device=self.device)
        self.yaw_error_time = torch.zeros(num_envs, device=self.device)
        self.cycle_yaw_error = torch.zeros(num_envs, device=self.device)
        self.heading = torch.zeros(num_envs, device=self.device)        # patch 56
        self.heading_valid = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        # Patch 57: clean-climb events this episode (mdp.curriculums.VIOLATIONS)
        # and the frames left to watch each foot for a nose landing.
        self.violations = torch.zeros((num_envs, 3), dtype=torch.bool, device=self.device)
        self.nose_window = torch.zeros((num_envs, 2), dtype=torch.long, device=self.device)

    def reset(self, env_ids, jitter):
        """New cycle-time scale per episode (1 +- jitter); random lead foot
        via half-cycle offset."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None \
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        count = ids.numel()
        self.period_scale[ids] = torch.empty(count, device=self.device).uniform_(
            1.0 - jitter, 1.0 + jitter)
        self.phase[ids] = 0.5 * torch.randint(0, 2, (count,), device=self.device).float()
        self.assigned[ids] = -1
        self.window[ids] = 0
        self.acquired[ids] = False
        self.targets[ids] = 0.0
        self.active[ids] = False
        self.swinging[ids] = False
        self.on_plan[ids] = False
        self.climbed[ids] = False
        self.landed[ids] = False
        self.prev_supported[ids] = False
        self.prev_sole_vz[ids] = 0.0
        self.contact_armed[ids] = False
        self.liftoff_on_turn[ids] = True
        self.liftoff_x[ids] = 0.0
        self.off_beat_since_hit[ids] = False
        self.yaw_error_sum[ids] = 0.0
        self.yaw_error_time[ids] = 0.0
        self.cycle_yaw_error[ids] = 0.0
        self.heading_valid[ids] = False     # set from the root yaw on first use
        self.violations[ids] = False
        self.nose_window[ids] = 0

    def end_swing(self, rows, foot):
        """Phase of ``rows`` [N] to the end of ``foot``'s [N] swing window: the
        other foot is next."""
        ended = torch.where(foot == 0, DOUBLE_SUPPORT_FRACTION + SINGLE_SUPPORT_FRACTION, 0.0)
        self.phase = torch.where(rows, ended.to(self.phase.dtype), self.phase)

    def advance(self, dt, rows, yaw_rate_error=None):
        """Move the phase of walking rows by dt.

        ``yaw_rate_error`` [N] (measured minus commanded, rad/s) is averaged
        over each cycle; the average is held for the next cycle. Rows not
        walking clear it.
        """
        step = torch.where(rows, dt / self.period_s, torch.zeros_like(self.phase))
        previous = self.phase
        self.phase = torch.remainder(self.phase + step, 1.0)
        if yaw_rate_error is not None:
            self.yaw_error_sum = torch.where(
                rows, self.yaw_error_sum + yaw_rate_error * dt, torch.zeros_like(self.yaw_error_sum))
            self.yaw_error_time = torch.where(
                rows, self.yaw_error_time + dt, torch.zeros_like(self.yaw_error_time))
            wrapped = rows & (self.phase < previous)
            average = self.yaw_error_sum / self.yaw_error_time.clamp_min(dt)
            self.cycle_yaw_error = torch.where(
                wrapped, average,
                torch.where(rows, self.cycle_yaw_error, torch.zeros_like(average)))
            self.yaw_error_sum = torch.where(wrapped, torch.zeros_like(average), self.yaw_error_sum)
            self.yaw_error_time = torch.where(wrapped, torch.zeros_like(average), self.yaw_error_time)


# Patch 68: footstep and clock rewards that are not paid on level ground
# (flat tiles, and stair tiles after the climb) when level_rewards_off is set.
LEVEL_UNPAID = ("_g1_footstep_acquisition_paid", "_g1_footstep_net_progress",
                "_g1_footstep_stance_support", "_g1_footstep_directed_swing",
                "_g1_footstep_swing_clearance", "_g1_footstep_off_beat",
                "_g1_footstep_stance_knee_bend")


def unpay_level_ground(env, level):
    """Zero the footstep / clock reward caches on ``level`` rows [N].

    Patch 68. On flat ground these terms (target hits paid per touchdown,
    clock-window contact and swing scores, swing clearance) were 10.5 of the
    15.1 flat reward per second at run 20261117_112347 model_102200 and the
    policy met them with low (0.5 cm), short, toe-up swings that touched down
    4-5 cm short and then skidded back 1-5 cm unloaded (peak 94 cm/s),
    pelvis speed swinging 0.16-0.51 m/s within each step. The frozen Unitree
    teacher alone walks flat ground smoothly (pelvis speed sd 0.01 m/s, roll
    rate 13 deg/s, turn +-0.05 deg/s) but hits few clock targets, so these
    terms rank it below any clock-compliant gait. Off on level ground, what
    remains (velocity tracking, residual_magnitude, posture and smoothness
    terms) is best served by the teacher's own walk; the stair approach and
    the stairs keep every term.
    """
    for name in LEVEL_UNPAID:
        value = getattr(env, name, None)
        if value is None:
            continue
        if value.dtype == torch.bool:
            setattr(env, name, value & ~level)
        else:
            setattr(env, name, torch.where(level, torch.zeros_like(value), value))
