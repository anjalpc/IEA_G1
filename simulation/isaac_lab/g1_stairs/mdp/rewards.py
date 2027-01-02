"""Paper-inspired, tensor-only footstep objectives; no old stair reward dependencies.

Learning Bipedal Walking on Planned Footsteps:
step acquisition/progress, foot force/velocity phase, posture/height.
These are diagnostic raw scores, NOT registered reward terms or calibrated weights.
"""
import torch


def clock_contact_scores(force_z, sole_xyz, sole_vel_xyz, targets, feet, valid,
                         swing, stance, *, threshold_n=30.0, speed_scale=0.3):
    """Signed periodic GRF and foot-speed scores for BOTH legs.

    Positive GRF: scheduled stance; negative GRF: scheduled swing.
    Positive speed: scheduled swing; negative speed: scheduled stance.
    Target assignment does not determine which leg receives gait credit.
    Swing/stance masks fully define the mode: after the plan is complete the
    clock requests double stance (stand still, both feet loaded), as in the
    reference STANDING mode. Reset rows are zeroed by the caller.
    """
    n = force_z.shape[0]
    if (force_z.shape != (n, 2) or sole_xyz.shape != (n, 2, 3)
            or sole_vel_xyz.shape != (n, 2, 3) or targets.shape != (n, 2, 4)
            or feet.shape != (n, 2) or valid.shape != (n, 2)
            or swing.shape != (n, 2) or stance.shape != (n, 2)):
        raise ValueError("invalid contact/footstep tensor shapes")
    if threshold_n <= 0 or speed_scale <= 0:
        raise ValueError("invalid force or speed scale")
    if valid.dtype != torch.bool:
        raise ValueError("valid must be boolean")

    # Bounded physical magnitudes. Both legs contribute independently.
    force = (force_z.clamp_min(0) / threshold_n).clamp(max=1)
    speed = (
        torch.linalg.vector_norm(sole_vel_xyz, dim=-1) / speed_scale
    ).clamp(max=1)

    force_score = ((stance - swing) * force).sum(dim=1) / 2
    speed_score = ((swing - stance) * speed).sum(dim=1) / 2
    return force_score, speed_score


# Stage 19 intentionally does not change PPO reward registration, losses, or training.

"""Isolation contract for a NEW paper-inspired task (not legacy reward retuning).

Registration is intentionally blocked until physics touchdown and reward-activation
diagnostics are verified. No existing 76-term rewards may be inherited implicitly.
"""
REQUIRED_NEW_FAMILIES = (
    "footstep_acquisition",
    "footstep_target_progress",
    "clock_stance_support",
    "clock_swing_motion",
    "body_orientation_height",
    "upper_body_alignment",
)

def _per_event(env, value):
    """Cancel the reward manager's dt so weight == reward per event/metre unit.

    Same convention as geometry_failure_termination_event. Use only for
    one-step events and non-recycling increments, never for per-step rates.
    """
    return value / float(env.step_dt)


def cached_acquisition(env):
    """Qualified assigned-foot touchdown; 1.0 per acquisition after dt scaling.

    Pays ``_g1_footstep_acquisition_paid`` when the hook sets it (stair hits
    after an off-beat step are not paid), else every advance."""
    value = getattr(env, "_g1_footstep_acquisition_paid", None)
    if value is None:
        value = getattr(env, "_g1_footstep_last_advanced", None)
    if value is None:
        raise RuntimeError("footstep acquisition reward evaluated before physics hook")
    if value.shape != (env.num_envs,):
        raise RuntimeError("invalid cached acquisition shape")
    value = value.float()
    quality = getattr(env, "_g1_footstep_acquisition_quality", None)
    if quality is not None:
        # Patch 53: stair tread hits pay by placement (footsteps.targets).
        value = value * quality
    return _per_event(env, value)


def cached_directed_swing(env):
    """Read target-directed swing measurement; never update coordinator."""
    value = getattr(env, "_g1_footstep_directed_swing", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing post-physics swing measurement")
    return value


def new_target_progress(previous_distance, current_distance, best_distance, valid, *, scale_m=0.10):
    """One-way improvement against best distance reached for the CURRENT target.

    Returns (score, updated_best).  Distance increases never pay, and
    retracing previously rewarded ground cannot pay again. The caller must
    reset best distance only when the target changes or an episode resets.
    """
    if (previous_distance.shape != current_distance.shape
            or previous_distance.shape != best_distance.shape
            or previous_distance.shape != valid.shape):
        raise ValueError("progress tensors have different shapes")
    if scale_m <= 0:
        raise ValueError("scale_m must be positive")
    if not torch.isfinite(previous_distance).all() or not torch.isfinite(current_distance).all():
        raise ValueError("nonfinite target distance")
    if not torch.isfinite(best_distance).all():
        raise ValueError("nonfinite best distance")
    if valid.dtype != torch.bool:
        raise ValueError("valid must be boolean")
    new_best = torch.minimum(best_distance, current_distance)
    improvement = (best_distance - new_best).clamp(min=0)
    reward = torch.where(valid, improvement / scale_m, torch.zeros_like(improvement))
    return reward, torch.where(valid, new_best, best_distance)


def cached_net_progress(env):
    """Non-recycling progress; 1.0 per 0.10 m of new best distance after dt scaling."""
    value = getattr(env, "_g1_footstep_net_progress", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached footstep net progress")
    return _per_event(env, value)


def cached_yaw_drift(env):
    """Uncommanded rotation cost >= 0 (cycle-averaged yaw-rate error, Huber)."""
    value = getattr(env, "_g1_footstep_yaw_drift", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached yaw drift")
    return value


def cached_stance_support(env):
    """Observed support during assigned gait-clock stance."""
    value = getattr(env, "_g1_footstep_stance_support", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached stance support")
    return value


# Swing clearance (gait-clock stages). Full credit when the swinging sole
# is this far above what it has to clear. Over a higher target level: 5 cm
# above it (at 2 cm risers with the prior's ~1.5 cm lift the toe jammed,
# run 20261030_092747). On level ground: 2 cm, the Unitree prior's own lift
# (1.2-1.8 cm at 0.25-0.6 m/s, model_0 sweeps 20261028); 5 cm there made
# the residual fight the prior on every flat step (run 20261031_083022:
# flat lift 5-6.7 cm, pitch rate sd 26 vs 7 deg/s for the prior).
SWING_CLEARANCE_MARGIN_M = 0.05
SWING_CLEARANCE_FLAT_MARGIN_M = 0.02
# Swing clearance ground is also read this far ahead of the modelled toe:
# the real foot touches a riser 1.5 cm before it (TOE_CONTACT_REACH_M), plus
# 0.5 cm so the credit drops just before contact, not at it.
SWING_TOE_LOOKAHEAD_M = 0.02


def stair_ground_height(x, first_riser_x, tread_depth, riser_height, step_count):
    """[N,K] terrain height at course x: 0 before the first riser, tread k
    at k risers, the platform at step_count risers. Zero on flat tiles."""
    level = torch.floor((x - first_riser_x[:, None]) / tread_depth[:, None]) + 1.0
    return level.clamp(0.0, float(step_count)) * riser_height[:, None]


def swing_ground(centre_x, toe_x, first_riser_x, tread_depth, riser_height, step_count,
                 lookahead_m=SWING_TOE_LOOKAHEAD_M):
    """[N,K] ground a swing sole is measured from: the higher of the terrain
    under its centre and ``lookahead_m`` ahead of its toe. A toe about to
    reach the next riser is paid only for height above that tread (patch 60:
    up first, then forward)."""
    return torch.maximum(
        stair_ground_height(centre_x, first_riser_x, tread_depth, riser_height, step_count),
        stair_ground_height(toe_x + lookahead_m, first_riser_x, tread_depth,
                            riser_height, step_count))

def swing_clearance(sole_bottom, ground, goal, swing, cap=None,
                    *, margin_m=SWING_CLEARANCE_MARGIN_M,
                    flat_margin_m=SWING_CLEARANCE_FLAT_MARGIN_M):
    """[N] in [0, 1]: lift of each scheduled swing sole above the ground
    under it, as a fraction of the lift needed to clear ``goal`` + margin
    (``flat_margin_m`` when the goal is the ground itself).

    All inputs [N,2]; ``swing`` is the clock's swing schedule (0/1). Lift is
    measured from the ground, not the goal, so a high riser still gives a
    signal from the first centimetre. A loaded or still foot gets nothing:
    only the clock's swing foot counts, and higher than the margin pays no
    more. ``cap`` [N,2] (optional) limits the credit per foot (late in the
    window: a gradual descent pays as much as hovering).
    """
    if not (sole_bottom.shape == ground.shape == goal.shape == swing.shape):
        raise ValueError("swing clearance tensors have different shapes")
    if margin_m <= 0 or flat_margin_m <= 0:
        raise ValueError("margins must be positive")
    rise = (goal - ground).clamp_min(0.0)
    need = rise + torch.where(rise > 1e-3, torch.full_like(rise, margin_m),
                              torch.full_like(rise, flat_margin_m))
    fraction = ((sole_bottom - ground) / need).clamp(0.0, 1.0)
    if cap is not None:
        if cap.shape != fraction.shape:
            raise ValueError("swing clearance cap has a different shape")
        fraction = torch.minimum(fraction, cap)
    return (fraction * swing).sum(dim=-1)


def foot_stumble(env, sensor_cfg, horizontal_threshold_n=None):
    """Unitree's feet_stumble (unitree_rl_lab mdp): 1 per step while a foot's
    horizontal contact force exceeds 4x its vertical force (a foot pushing
    into a vertical face). Event scaled: weight = cost per contact step.

    Run 20261031_083022 (model_2499): active in 1.2% of stair steps (swing
    toes driven into riser faces, up to 1.8 kN), never on flat ground or for
    the Unitree prior.

    Patch 99: with ``horizontal_threshold_n`` set (reward_parameters in the
    experiment YAML), a foot counts when its
    horizontal force alone exceeds it, loaded or not. net_forces_w holds
    normal forces only (no friction), so horizontal force means a riser face
    or tread edge. p97 139100 at 12-18 cm: the 4x rule saw 6 of the 65 frames
    trace_report counts as strikes (horizontal > 50 N with the toe at a riser;
    loaded toes pressing riser 3: 88 N against 227 N vertical, medians); loaded
    feet on flat ground never exceed 50 N (0 of 26,872 frames).
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    horizontal = torch.linalg.vector_norm(forces[..., :2], dim=-1)
    if horizontal_threshold_n is None:
        hit = (horizontal > 4.0 * forces[..., 2].abs()) & (horizontal > 1.0)
    else:
        hit = horizontal > float(horizontal_threshold_n)
    return _per_event(env, hit.any(dim=-1).to(forces.dtype))


def cached_off_beat_step(env):
    """Stair-plan steps lifted off outside their foot's turn; 1.0 per step
    after dt scaling."""
    value = getattr(env, "_g1_footstep_off_beat", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached off-beat steps")
    return _per_event(env, value)


def body_rate_l2(env, command_name="base_velocity"):
    """Pelvis rate cost [N]: roll^2 + pitch^2 + (yaw - commanded yaw)^2 in
    rad^2/s^2 (body frame).

    Isaac Lab's ang_vel_xy_l2 (Unitree's base_angular_velocity) leaves yaw
    out, and uncommanded_yaw averages over a gait cycle, so a step-by-step
    pelvis twist cost nothing: run 20261102_090334 model_5600 twisted
    3.4 deg sd (yaw rate sd 35 deg/s) vs Unitree 0.2 deg (2 deg/s). Yaw is
    measured against the command, so commanded turning stays free.
    """
    w = env.scene["robot"].data.root_ang_vel_b
    yaw_cmd = env.command_manager.get_command(command_name)[:, 2]
    return w[:, 0].square() + w[:, 1].square() + (w[:, 2] - yaw_cmd).square()


def cached_landing_impact(env):
    """Touchdown impact cost (sum over landing feet of the squared excess
    downward speed); per event after dt scaling."""
    value = getattr(env, "_g1_footstep_landing_impact", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached landing impact")
    return _per_event(env, value)


def cached_swing_clearance(env):
    """Clock swing-foot clearance in [0, 1], per second."""
    value = getattr(env, "_g1_footstep_swing_clearance", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached swing clearance")
    return value

# Patch 64: stance knees bent beyond this off the stair plan are charged.
# Scheduled-stance knee, flat, model_35200 (natural gait): median 0.20,
# p99 0.36 rad; model_81200: median 0.51 rad.
STANCE_KNEE_LIMIT_RAD = 0.35


def stance_knee_bend(knee_pos, stance, rows, limit=STANCE_KNEE_LIMIT_RAD):
    """Crouch measure [N]: knee flexion beyond ``limit`` [rad], summed over
    the feet the clock schedules as stance, on ``rows`` only.

    Patch 64. The flat, approach and platform gait sank into a crouch as the
    stair curriculum went up (flat stance knee 0.20 rad at model_35200 ->
    0.58 at model_81200, step 16 -> 13.4 cm, 0.38 -> 0.32 m/s at 0.35
    command, stance knee torque 7.5 -> 11.9 Nm). residual_magnitude cannot
    hold the posture (patch 63): the teacher follows the crouched state, so
    executed - teacher stays small. This measures the posture itself. Mean
    per step on flat: 0.001 rad at model_35200, 0.19 rad at model_81200.
    Scheduled stance, not contact, so unloading a foot does not avoid it.
    Not charged on the stair plan, where deep stance flexion is the climb.
    """
    excess = torch.clamp(knee_pos - limit, min=0.0) * stance.to(knee_pos.dtype)
    return torch.where(rows, excess.sum(dim=-1), torch.zeros_like(excess[:, 0]))


def cached_stance_knee_bend(env):
    """Stance knee flexion beyond the limit off the stair plan, per second."""
    value = getattr(env, "_g1_footstep_stance_knee_bend", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached stance knee bend")
    return value


# Patch 71: pelvis pitch free up to this on level ground. Unitree teacher
# alone on flat: -0.1 deg; model_94100 6.8, 91700 9.8, 96100 13.4 deg.
LEVEL_PITCH_DEADBAND_RAD = 0.0524  # 3 deg


def level_pitch(projected_gravity_b, rows, deadband=LEVEL_PITCH_DEADBAND_RAD):
    """Pelvis pitch beyond ``deadband`` [rad], either sign, on ``rows`` [N].

    Patch 71. Pitch = asin(gravity x in the pelvis frame), + = forward lean.
    Linear, unlike upright (flat_orientation_l2, quadratic): at 13 deg the
    upright term charged 0.16/s per extra degree while the lean bought about
    0.24/s per degree on the paid platform (model_91700 -> 96100: swing-leg
    residual 1.80 -> 0.85 action units, residual_magnitude +0.33/s, target
    hits +0.32/s, upright -0.35/s; doc g1-p70-lean-mechanism). The lean is
    made at the stance hip and adds leg reach in place of residual. Level
    ground only (flat tiles, platform after the climb): the stair approach
    keeps its forward pitch (+2.2 deg before the 20 cm step at 91700, 10/10).
    """
    g_x = projected_gravity_b[:, 0].clamp(-1.0, 1.0)
    excess = torch.clamp(torch.asin(g_x).abs() - deadband, min=0.0)
    return torch.where(rows, excess, torch.zeros_like(excess))


def cached_level_pitch(env):
    """Pelvis pitch beyond the deadband on level ground, per second."""
    value = getattr(env, "_g1_footstep_level_pitch", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached level pitch")
    return value


# Patch 73: stance foot yaw against the pelvis free up to this on level
# ground. Level stance toe-out p90: model_91700 4.3 deg, 94100 mean -1.3;
# treads 3.8-5.1 deg at every checkpoint since 91700.
LEVEL_FOOT_YAW_DEADBAND_RAD = 0.0873  # 5 deg


def _yaw_wxyz(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def level_foot_yaw(foot_quat_w, root_quat_w, supported, rows,
                   deadband=LEVEL_FOOT_YAW_DEADBAND_RAD):
    """Stance foot yaw against the pelvis beyond ``deadband`` [rad], either
    sign, summed over the feet in contact, on ``rows`` [N].

    Patch 73. Level-ground toe-out grew 2.8 deg (91700) -> 6.3 (103600) ->
    10.4 (108600) -> 11.3 (114100) at the hip yaw, while tread toe-out held
    3.8-5.1 deg and did not separate strict from failed climbs (doc
    g1-stair-clock-resume-run-20261120-100022-findings). Flat excess per
    frame: 0.001 rad at 91700, 0.140 at 114100. Same rows as level_pitch.
    """
    rel = _yaw_wxyz(foot_quat_w) - _yaw_wxyz(root_quat_w)[:, None]
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))
    excess = torch.clamp(rel.abs() - deadband, min=0.0) * supported.to(rel.dtype)
    return torch.where(rows, excess.sum(dim=-1), torch.zeros_like(excess[:, 0]))


def cached_level_foot_yaw(env):
    """Stance foot yaw beyond the deadband on level ground, per second."""
    value = getattr(env, "_g1_footstep_level_foot_yaw", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached level foot yaw")
    return value


# Run M: height wanted over a step edge when the toe gets there. Runs K and L
# pass the 20 cm edges at about 2 cm, which is all swing_clearance pays for there.
EDGE_CLEARANCE_M = 0.04
# The real toe touches a riser 1.5 cm before the sole edge does. Not the 2 cm of
# swing_clearance: a foot deep on a tread (toe 2 to 4 cm from the next riser) must
# be free to rise there, or landing deep would cost.
EDGE_TOE_AHEAD_M = 0.015


def edge_clearance(prev_toe_x, toe_x, sole_bottom, swinging, target_z, first_riser_x,
                   tread_depth, riser_height, step_count, rows,
                   *, clearance_m=EDGE_CLEARANCE_M, toe_ahead_m=EDGE_TOE_AHEAD_M):
    """[N] cost of passing step edges too low, one event per foot and edge: 0 with
    the sole ``clearance_m`` above the edge or higher, 1 level with it or lower.

    An edge counts in the step in which the swinging toe, ``toe_ahead_m`` ahead of
    the sole, comes over it. Edges above the
    foot's own target are left out: a foot landing deep on a tread nears the next
    riser without passing it. Feet inputs [N,2], course inputs [N].
    """
    cost = torch.zeros_like(toe_x)
    for k in range(step_count):
        edge_x = (first_riser_x + k * tread_depth)[:, None] - toe_ahead_m
        edge_z = ((k + 1) * riser_height)[:, None]
        passed = (prev_toe_x < edge_x) & (toe_x >= edge_x) & (target_z > edge_z - 0.005)
        missing = ((clearance_m - (sole_bottom - edge_z)) / clearance_m).clamp(0.0, 1.0)
        cost = cost + missing * passed
    return (cost * swinging).sum(dim=-1) * rows


def cached_edge_clearance(env):
    """Step edges passed too low; at most 1.0 per edge after dt scaling."""
    value = getattr(env, "_g1_footstep_edge_clearance", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached edge clearance")
    return _per_event(env, value)


# Run R: room between the front of the standing shin and the edge of the next step.
# Front of the shin in the knee frame (x forward, z up), convex hull of left_knee_link.STL;
# the right one is its mirror image.
SHIN_FRONT_XZ_M = ((0.064, 0.01), (0.059, -0.08), (0.055, -0.14), (0.033, -0.315))
SHIN_CONTACT_REACH_M = 0.01      # the simulator reports contact this far before the mesh touches
SHIN_MARGIN_M = 0.02


def shin_clearance(knee_xyz, knee_quat_w, supported, first_riser_x, tread_depth,
                   riser_height, step_count, rows, *, margin_m=SHIN_MARGIN_M):
    """[N] cost of a standing shin close to a step edge, summed over feet: 0 with
    ``margin_m`` of room or more, 1 in contact.

    Run Q touched the next edge with the standing shin in every 20 cm climb (up to
    574 N, about 0.3 s after landing): the back leg pushed off less than in run N,
    the hips were 2 to 3 cm lower and the front knee bent more. undesired_contacts
    charged 0.4 per climb for it and nothing before the contact.
    ``knee_xyz`` [N,2,3] in course coordinates, ``knee_quat_w`` [N,2,4].
    """
    w, x, y, z = knee_quat_w.unbind(-1)
    # Knee-frame x and z axes, each with its course x and z component.
    xx, xz = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * z - w * y)
    zx, zz = 2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y)
    gap = torch.full_like(w, float("inf"))
    for k in range(step_count):
        dx = (first_riser_x + k * tread_depth)[:, None] - knee_xyz[..., 0]
        dz = ((k + 1) * riser_height)[:, None] - knee_xyz[..., 2]
        ahead, up = dx * xx + dz * xz, dx * zx + dz * zz
        front = torch.full_like(w, float("inf"))         # a convex front is its lowest line
        for (xa, za), (xb, zb) in zip(SHIN_FRONT_XZ_M, SHIN_FRONT_XZ_M[1:]):
            front = torch.minimum(front, xa + (up - za) * (xb - xa) / (zb - za))
        beside = (up < SHIN_FRONT_XZ_M[0][1]) & (up > SHIN_FRONT_XZ_M[-1][1])
        room = torch.where(beside, ahead - front - SHIN_CONTACT_REACH_M, gap)
        gap = torch.minimum(gap, room)
    cost = (1.0 - gap / margin_m).clamp(0.0, 1.0)
    return (cost * supported).sum(dim=-1) * rows


def cached_shin_clearance(env):
    """Standing shins close to the next step edge, per second."""
    value = getattr(env, "_g1_footstep_shin_clearance", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached shin clearance")
    return value


# Run O: sideways detour of a swing that is free. Unitree's own walk makes 0.5 cm
# (99% below 0.7), run N 2 to 3.5 cm before the stairs and 4 to 18 cm on them.
SWING_SIDE_FREE_M = 0.01
SWING_SIDE_SCALE_M = 0.02        # beyond it, cost 1 per this much on level ground,
SWING_SIDE_SCALE_PER_RISE = 0.4  # plus this share of the height the foot climbs
SWING_SIDE_MAX = 2.0


def swing_sideways(y, z, supported, prev_supported, swing, rows):
    """[N] cost of swings that leave the way between lift-off and landing sideways,
    one event per landing, summed over feet; and the updated swing state.

    The detour is how far the sole swung beyond both its lift-off and its landing
    place, left plus right: 0 for a foot that moves over steadily, wherever it
    lands (tread_placement_quality grades the place). ``swing`` [N,2,4] holds the
    lift-off y, lowest y, highest y and lift-off height; ``y``, ``z`` [N,2] are
    course coordinates of the sole, ``rows`` [N] where landings count.
    """
    lift, low, high, lift_z = swing.unbind(-1)
    low, high = torch.minimum(low, y), torch.maximum(high, y)
    detour = (high - torch.maximum(lift, y)) + (torch.minimum(lift, y) - low)
    scale = SWING_SIDE_SCALE_M + SWING_SIDE_SCALE_PER_RISE * (z - lift_z).abs()
    cost = ((detour - SWING_SIDE_FREE_M) / scale).clamp(0.0, SWING_SIDE_MAX)
    landed = supported & ~prev_supported & rows[:, None]
    standing = torch.stack((y, y, y, z), dim=-1)
    moving = torch.stack((lift, low, high, lift_z), dim=-1)
    return (cost * landed).sum(dim=-1), torch.where(supported[..., None], standing, moving)


def cached_swing_sideways(env):
    """Sideways detours of the swinging feet; at most 2.0 per landing after dt scaling."""
    value = getattr(env, "_g1_footstep_swing_sideways", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached swing sideways")
    return _per_event(env, value)


# Run L: torso side roll free up to this. Unitree's own walk-in rolls the torso
# 3.6 deg from peak to peak (mean absolute 1.3), run K's climb 20 to 22.
TORSO_ROLL_DEADBAND_RAD = 0.0524  # 3 deg


def torso_roll(torso_quat_w, rows, deadband=TORSO_ROLL_DEADBAND_RAD):
    """Side tilt of the torso against vertical beyond ``deadband`` [rad], either
    side, on ``rows`` [N]. Forward lean is not charged (normal on stairs).

    upright and base_angular_velocity read the pelvis, below the three waist
    joints, so the learned waist roll added to the torso roll at no cost
    (doc g1-runL-audit-and-plan: 0.030 rad per frame in run K's climb).
    """
    w, x, y, z = torso_quat_w.unbind(-1)
    tilt = torch.asin((2.0 * (w * x + y * z)).clamp(-1.0, 1.0)).abs()
    excess = torch.clamp(tilt - deadband, min=0.0)
    return torch.where(rows, excess, torch.zeros_like(excess))


def cached_torso_roll(env):
    """Torso side roll beyond the deadband in the last steps and the climb, per second."""
    value = getattr(env, "_g1_footstep_torso_roll", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached torso roll")
    return value


# Sole clearance above the riser edge that earns full lift credit. The
# Unitree prior's swing sole clearance is ~1.5-2 cm, so a lift capped at
# exactly the riser height still stubs the edge.
TREAD_LIFT_MARGIN_M = 0.03


def tread_lift(sole_bottom_z, target_z, riser_height, plan_index, step_count,
               *, margin_m=TREAD_LIFT_MARGIN_M):
    """Assigned-sole lift above the level it climbs from, for tread targets.

    Returns (lift [N] in [0, goal], goal [N]) with goal = riser + margin.
    Ground-approach and platform targets (no riser to cross) return 0, and
    lift is measured from the tread below, not from the ground.
    """
    if not (sole_bottom_z.shape == target_z.shape == riser_height.shape
            == plan_index.shape):
        raise ValueError("tread lift tensors have different shapes")
    if margin_m <= 0:
        raise ValueError("margin_m must be positive")
    is_tread = (plan_index >= 0) & (plan_index < step_count) & (riser_height > 0)
    goal = riser_height + margin_m
    lift = torch.minimum((sole_bottom_z - (target_z - riser_height)).clamp_min(0), goal)
    return torch.where(is_tread, lift, torch.zeros_like(lift)), goal


def cached_clearance_progress(env):
    """New peak tread lift (riser + margin); at most 1.0 per tread after dt scaling."""
    value = getattr(env, "_g1_footstep_clearance_progress", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached footstep clearance")
    return _per_event(env, value)


def flat_feet_clearance(env, asset_cfg, target_height, std, tanh_mult):
    """Unitree's foot_clearance_reward, flat tiles only.

    It targets an absolute world height. It must not depend on position
    within a stair tile: it is ~1 whenever the feet are still or near the
    target height, so paying it only before the riser would reward stopping
    there. Stair envs get 0; their lift comes from footstep clearance.
    """
    from unitree_rl_lab.tasks.locomotion import mdp
    from ..terrain.state import riser_height_per_env

    value = mdp.foot_clearance_reward(env, asset_cfg, target_height, std, tanh_mult)
    return value * (riser_height_per_env(env) <= 0).to(value.dtype)


def cached_stall_event(env):
    """Stair plan stall (target time limit); 1.0 per stall after dt scaling.

    Added on top of the generic failure penalty. Note: under gamma 0.99
    a stall penalty 4 s ahead is heavily discounted, so it only discourages
    stalling near the limit; it does not make an unclimbable riser worth
    attempting.
    """
    value = getattr(env, "_g1_footstep_stall_event", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached stall event")
    return _per_event(env, value)


def cached_failure_event(env):
    """Non-timeout termination; 1.0 per failure after dt scaling."""
    value = getattr(env, "_g1_footstep_failure_event", None)
    if value is None or value.shape != (env.num_envs,):
        raise RuntimeError("missing cached failure event")
    return _per_event(env, value)


def residual_magnitude(env):
    """Squared size of the correction applied on top of the frozen Unitree
    action, in raw action units (x 0.25 rad), summed over the 29 joints.

    Executed minus teacher action, i.e. what actually reached the robot
    after clipping. With a negative weight the correction stays near zero
    wherever it earns nothing (flat walking stays Unitree's) and is spent
    only where it pays (lift and placement at the stairs).
    """
    teacher = getattr(env, "_g1_balance_teacher_action", None)
    executed = getattr(env, "_g1_balance_executed_action", None)
    if teacher is None or executed is None:
        raise RuntimeError(
            "residual_magnitude needs the frozen-teacher residual wrapper"
        )
    if teacher.shape != executed.shape or teacher.shape[0] != env.num_envs:
        raise RuntimeError("invalid teacher/executed action shapes")
    return torch.sum(torch.square(executed - teacher), dim=1)
