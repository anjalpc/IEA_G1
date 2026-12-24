"""Patch 82: domain randomisation for the stair task (replay probe first).

The stair task trains in a perfect world (StairEventsCfg sets friction, mass
and push events to None, observation noise off). This module switches on the
Unitree teacher's own ranges (unitree_rl_lab 4960b84 g1/29dof
velocity_env_cfg.EventCfg: friction 0.3-1.0, torso mass -1..+3 kg, push
+-0.5 m/s every 5 s, policy observation noise) and adds a stair position
belief error: the plan, the stair observation and the stair steering use
stairs shifted by an offset drawn per episode, while physics and the
evaluator keep the real stairs, and so do rewards and tread acceptance
(patch 83, real_stair_frame).

Config (top level): domain_randomization: {friction: bool, mass: bool,
push: bool, obs_noise: bool, stair_offset_m: [lo, hi]}. Offset +d means the
robot believes the stairs are d further away than they are.

Patch 85: friction_range / mass_range_kg override Unitree's ranges, and
ramp_iterations > 0 grows pushes, observation noise (height scan included)
and the stair offset linearly from ramp_start to full strength over that many
training iterations of this launch (env.common_step_counter). Friction and
mass are drawn once at start-up and are not ramped. Full-strength
randomisation from iteration 0 (patch 84) made the policy stand about 6 cm
further back from riser 1 and lose 18-20 cm (g1-p84 findings).

Patch 106: friction is one value per robot, the same on every collision shape
(was Unitree's bucket term, a separate draw per shape, so one foot could grip
at 1.0 at the heel and 0.5 at the toe). The value is drawn once per robot from
friction_range and, with friction_ramp_iterations > 0, eased in from 1.0 (the
stairs' own friction, combined by multiply) to the drawn value over that many
training iterations. Replays use the drawn value directly.

Patch 111: command and sensor delay in training. With delay_random, every
robot draws its own delay at each reset, uniform in 0..action_delay_steps
(commands) and 0..obs_delay_steps (joint and IMU readings), independently.
With delay_ramp_iterations > 0 a drawn delay is kept with probability rising
from 0 to 1 over that many iterations (otherwise 0), so the share of delayed
robots grows gradually. Without delay_random (replay probes) every robot has
the full delay.

Patch 129: action_delay_ms may be a range [lo, hi] in steps of 5 ms: every
robot draws its own command delay at each reset. With delay_ramp_iterations the
size of every delay grows from 0 to the drawn value (not the share of delayed
robots, as in run J): run H earns less from failing 20 cm climbs at 10 ms than
from standing still, but more at 5 ms (g1-runK-audit-and-design).
"""

from __future__ import annotations

import functools

import torch

KEYS = {"friction", "mass", "push", "obs_noise", "stair_offset_m", "height_scan_noise_m",
        "friction_range", "mass_range_kg", "ramp_iterations", "ramp_start", "fixed_scale",
        "ramp_max", "friction_ramp_iterations", "action_delay_steps",
        "motor_strength_scale", "pd_gain_scale", "com_offset_x_m", "armature_scale",
        "obs_delay_steps", "delay_random", "delay_ramp_iterations", "action_delay_ms"}
# Patch 110: proprioceptive terms a real robot reads late (joint encoders, IMU).
SENSOR_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel")
STEPS_PER_ITERATION = 24      # agent_cfg.StairPPORunnerCfg.num_steps_per_env
PUSH_TERM = "push_robot"
MAX_OFFSET_M = 0.05
MAX_SCAN_NOISE_M = 0.10
FRICTION_STEP = 0.05          # ramped friction is re-written in 5 % steps (CPU material write)


# Older experiment configs carry an all-false block with these names (inherited
# into every resolved config); they map onto the keys above.
LEGACY = {"rigid_body_material": "friction", "added_mass": "mass", "pushes": "push",
          "observation_noise": "obs_noise"}
LEGACY_IGNORED = {"enabled"}
LEGACY_UNSUPPORTED = {"action_latency"}


def validate_domain_cfg(cfg):
    """Normalised dict, or None when nothing is randomised. Unknown keys raise."""
    if not cfg:
        return None
    if not isinstance(cfg, dict):
        raise ValueError("domain_randomization must be a mapping")
    unknown = set(cfg) - KEYS - set(LEGACY) - LEGACY_IGNORED - LEGACY_UNSUPPORTED
    if unknown:
        raise ValueError(f"unknown domain_randomization keys {sorted(unknown)}")
    if any(bool(cfg.get(k)) for k in LEGACY_UNSUPPORTED):
        raise ValueError("domain_randomization.action_latency is not implemented")
    out = {k: bool(cfg.get(k, False)) for k in ("friction", "mass", "push", "obs_noise")}
    for old, new in LEGACY.items():
        out[new] = out[new] or bool(cfg.get(old, False))
    lo, hi = (float(v) for v in cfg.get("stair_offset_m", (0.0, 0.0)))
    if not -MAX_OFFSET_M <= lo <= hi <= MAX_OFFSET_M:
        raise ValueError(f"stair_offset_m must satisfy -{MAX_OFFSET_M} <= lo <= hi <= {MAX_OFFSET_M}")
    out["stair_offset_m"] = (lo, hi)
    # Patch 84: uniform noise per height-scan ray (m). The scan is part of the
    # policy group, so it is applied only with obs_noise (enable_corruption).
    scan = float(cfg.get("height_scan_noise_m", 0.0))
    if not 0.0 <= scan <= MAX_SCAN_NOISE_M:
        raise ValueError(f"height_scan_noise_m must be in [0, {MAX_SCAN_NOISE_M}]")
    if scan > 0.0 and not out["obs_noise"]:
        raise ValueError("height_scan_noise_m needs obs_noise (policy-group corruption)")
    out["height_scan_noise_m"] = scan
    out["friction_range"] = _pair(cfg, "friction_range", (0.3, 1.0), 0.05, 2.0)
    out["mass_range_kg"] = _pair(cfg, "mass_range_kg", (-1.0, 3.0), -5.0, 5.0)
    fric_ramp = int(cfg.get("friction_ramp_iterations", 0))
    if fric_ramp < 0 or (fric_ramp and not out["friction"]):
        raise ValueError("friction_ramp_iterations must be >= 0 and needs friction")
    out["friction_ramp_iterations"] = fric_ramp
    # Patch 109: sim-to-real probes (late commands, weaker or stronger motors,
    # softer or stiffer joints); 0 / 1.0 / 1.0 is the nominal robot.
    delay = int(cfg.get("action_delay_steps", 0))
    if not 0 <= delay <= 3:
        raise ValueError("action_delay_steps must be in [0, 3]")
    out["action_delay_steps"] = delay
    # Patch 127: a command delay shorter than one policy step (20 ms), in physics
    # steps of 5 ms (the real G1 measured about 5 ms): one number for every robot,
    # or a range to draw from (patch 129). Stored as (lowest, highest).
    delay_ms = cfg.get("action_delay_ms", 0)
    delay_ms = tuple(delay_ms) if isinstance(delay_ms, (list, tuple)) else (delay_ms, delay_ms)
    if len(delay_ms) != 2 or any(v not in (0, 5, 10, 15) for v in delay_ms) or delay_ms[0] > delay_ms[1]:
        raise ValueError("action_delay_ms must be 0, 5, 10 or 15, or a range [lo, hi] of them "
                         "(use action_delay_steps for 20 ms and more)")
    if delay_ms[1] and delay:
        raise ValueError("give action_delay_ms or action_delay_steps, not both")
    out["action_delay_ms"] = delay_ms = tuple(int(v) for v in delay_ms)
    for key in ("motor_strength_scale", "pd_gain_scale"):
        s = float(cfg.get(key, 1.0))
        if not 0.5 <= s <= 1.5:
            raise ValueError(f"{key} must be in [0.5, 1.5]")
        out[key] = s
    ramp = int(cfg.get("ramp_iterations", 0))
    start = float(cfg.get("ramp_start", 0.0))
    if ramp < 0 or not 0.0 <= start <= 1.0:
        raise ValueError("ramp_iterations must be >= 0 and ramp_start in [0, 1]")
    out["ramp_iterations"], out["ramp_start"] = ramp, start
    # Patch 91: the ramp stops at ramp_max and holds there (training and the
    # run's own replays). Full strength broke the 20 cm climb in p84 and p86;
    # 0.5 kept it (p85 139100, g90).
    top = float(cfg.get("ramp_max", 1.0))
    if not 0.0 < top <= 1.0 or start > top:
        raise ValueError("ramp_max must be in (0, 1] and >= ramp_start")
    out["ramp_max"] = top
    # Patch 89: constant strength (replay dose-response); overrides the ramp.
    fixed = cfg.get("fixed_scale")
    if fixed is not None and not 0.0 < float(fixed) <= 1.0:
        raise ValueError("fixed_scale must be in (0, 1]")
    out["fixed_scale"] = None if fixed is None else float(fixed)
    # Patch 110: torso centre of mass moved forward (+) or back (m), joint
    # armature (rotor inertia) scaled, sensor readings late by whole policy steps.
    com = float(cfg.get("com_offset_x_m", 0.0))
    if not -0.05 <= com <= 0.05:
        raise ValueError("com_offset_x_m must be in [-0.05, 0.05]")
    arm = float(cfg.get("armature_scale", 1.0))
    if not 0.5 <= arm <= 3.0:
        raise ValueError("armature_scale must be in [0.5, 3.0]")
    obs_delay = int(cfg.get("obs_delay_steps", 0))
    if not 0 <= obs_delay <= 3:
        raise ValueError("obs_delay_steps must be in [0, 3]")
    out["com_offset_x_m"], out["armature_scale"], out["obs_delay_steps"] = com, arm, obs_delay
    out["delay_random"] = bool(cfg.get("delay_random", False))
    if out["delay_random"] and not (delay or obs_delay):
        raise ValueError("delay_random needs action_delay_steps or obs_delay_steps > 0")
    delay_ramp = int(cfg.get("delay_ramp_iterations", 0))
    if delay_ramp < 0 or (delay_ramp and not (out["delay_random"] or delay_ms[1])):
        raise ValueError("delay_ramp_iterations must be >= 0 and needs delay_random or action_delay_ms")
    out["delay_ramp_iterations"] = delay_ramp
    robot_probe = (delay or delay_ms[1] or obs_delay or com or out["motor_strength_scale"] != 1.0
                   or out["pd_gain_scale"] != 1.0 or arm != 1.0)
    if not any(out[k] for k in ("friction", "mass", "push", "obs_noise")) and lo == hi == 0.0 and not robot_probe:
        return None
    return out


def _pair(cfg, key, default, lo, hi):
    a, b = (float(v) for v in cfg.get(key, default))
    if not lo <= a <= b <= hi:
        raise ValueError(f"{key} must satisfy {lo} <= low <= high <= {hi}")
    return (a, b)


def ramp_scale(dr, step: int) -> float:
    """Randomisation strength in [ramp_start, ramp_max] after ``step`` env
    steps (``fixed_scale`` when set). The ramp reaches ramp_max after
    ramp_iterations and holds; with no ramp (replays) it is ramp_max."""
    if dr.get("fixed_scale") is not None:
        return dr["fixed_scale"]
    top = dr.get("ramp_max", 1.0)
    if not dr["ramp_iterations"]:
        return top
    progress = min(step / (STEPS_PER_ITERATION * dr["ramp_iterations"]), 1.0)
    return dr["ramp_start"] + (top - dr["ramp_start"]) * progress


def apply_domain_randomization(env_cfg, dr) -> None:
    """Switch the Unitree teacher's randomisation terms back on (as upstream)."""
    if dr is None:
        return
    from ..env_cfg import _UPSTREAM

    scale_actuators(env_cfg.scene.robot.actuators, dr["motor_strength_scale"], dr["pd_gain_scale"],
                    dr["armature_scale"])
    if dr["com_offset_x_m"]:
        from isaaclab.envs import mdp
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        x = dr["com_offset_x_m"]
        env_cfg.events.g1_com_offset = EventTermCfg(
            func=mdp.randomize_rigid_body_com, mode="startup",
            params={"com_range": {"x": (x, x)}, "asset_cfg": SceneEntityCfg("robot", body_names="torso_link")})
    if dr["obs_delay_steps"]:
        for name in SENSOR_TERMS:
            term = getattr(env_cfg.observations.policy, name)
            term.func = SensorDelay(term.func, dr["obs_delay_steps"])
    upstream = _UPSTREAM.EventCfg()
    # Friction (patch 106) is written by reset_stair_belief, not an upstream term.
    if dr["mass"]:
        term = upstream.add_base_mass
        term.params["mass_distribution_params"] = dr["mass_range_kg"]
        env_cfg.events.add_base_mass = term
    if dr["push"]:
        env_cfg.events.push_robot = upstream.push_robot
    if dr["obs_noise"]:
        env_cfg.observations.policy.enable_corruption = True
    if dr.get("height_scan_noise_m", 0.0) > 0.0:
        from isaaclab.utils.noise import AdditiveUniformNoiseCfg
        n = dr["height_scan_noise_m"]
        env_cfg.observations.policy.height_scan.noise = AdditiveUniformNoiseCfg(n_min=-n, n_max=n)
    env_cfg.domain_randomization = dr


def stair_belief_offset(env):
    """[N] believed minus real first-riser x, or 0.0 when off."""
    offset = getattr(env, "_g1_stair_belief_offset", None)
    return 0.0 if offset is None else offset


def reset_stair_belief(env, env_ids) -> None:
    """Reset event: apply the ramp (patch 85), then draw the stair position
    error per episode."""
    dr = getattr(env.cfg, "domain_randomization", None)
    if not dr:
        return
    scale = ramp_scale(dr, int(env.common_step_counter))
    if scale != getattr(env, "_g1_dr_scale", None):
        _apply_scale(env, dr, scale)
        env._g1_dr_scale = scale
    if dr["friction"]:
        _apply_friction(env, dr)
    _draw_delays(env, dr, env_ids)
    lo, hi = dr["stair_offset_m"]
    if lo == 0.0 and hi == 0.0:
        return
    if getattr(env, "_g1_stair_belief_offset", None) is None:
        env._g1_stair_belief_offset = torch.zeros(env.num_envs, device=env.device)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    draw = torch.empty(len(ids), device=env.device).uniform_(lo * scale, hi * scale)
    env._g1_stair_belief_offset[ids] = draw


def _scaled(value, s):
    """A gain or limit given as a number or as {joint pattern: number}, times s."""
    if value is None or s == 1.0:
        return value
    if isinstance(value, dict):
        return {k: v * s for k, v in value.items()}
    return value * s


def scale_actuators(actuators, strength, gains, armature=1.0) -> None:
    """Patch 109: effort limits times ``strength``, PD stiffness and damping times
    ``gains``. Patch 110: joint armature times ``armature``."""
    for act in actuators.values():
        act.effort_limit_sim = _scaled(act.effort_limit_sim, strength)
        act.stiffness = _scaled(act.stiffness, gains)
        act.damping = _scaled(act.damping, gains)
        if armature != 1.0 and act.armature is None:
            raise ValueError("armature_scale needs an armature set in the actuator config (None means USD)")
        act.armature = _scaled(act.armature, armature)


class LagBuffer:
    """Patch 111: the last ``max_steps + 1`` values; ``read(delay)`` gives each
    robot the value from ``delay[i]`` pushes ago. Robots marked ``fresh`` (first
    step of an episode) have their history refilled with the current value."""

    def __init__(self, max_steps: int):
        self.max_steps, self.history = max_steps, None

    def push(self, now, fresh, replace_newest=False):
        now = now.detach().clone()
        if self.history is None:
            self.history = [now.clone() for _ in range(self.max_steps + 1)]
        elif replace_newest:
            self.history[-1] = now
        else:
            self.history = self.history[1:] + [now]
        for old in self.history:
            old[fresh] = now[fresh]

    def read(self, delay):
        stacked = torch.stack(self.history)                       # [max+1, N, ...]
        rows = torch.arange(stacked.shape[1], device=stacked.device)
        return stacked[self.max_steps - delay.to(stacked.device), rows].clone()


def robot_delays(env, attr: str, max_steps: int):
    """[N] per-robot delay in policy steps (patch 111); the full delay until drawn."""
    d = getattr(env, attr, None)
    return torch.full((env.num_envs,), max_steps, dtype=torch.long) if d is None else d


def delay_share(dr, step: int) -> float:
    """Progress of the delay ramp, 0 to 1 (1 without a ramp): the probability that
    a delay in whole steps is kept (patch 111), the size of a delay in ms (patch 129)."""
    ramp = dr.get("delay_ramp_iterations", 0)
    return 1.0 if not ramp else min(step / (STEPS_PER_ITERATION * ramp), 1.0)


def _draw_delays(env, dr, env_ids) -> None:
    """Per-robot command and sensor delays for the robots being reset."""
    lo, hi = dr["action_delay_ms"]
    if not (dr.get("action_delay_steps") or dr.get("obs_delay_steps") or hi):
        return
    ids = torch.arange(env.num_envs) if env_ids is None else env_ids.cpu()
    share = delay_share(dr, int(env.common_step_counter))
    if hi:
        if getattr(env, "_g1_action_delay_ms", None) is None:
            env._g1_action_delay_ms = torch.zeros(env.num_envs, dtype=torch.long)
        drawn = torch.randint(lo // 5, hi // 5 + 1, (len(ids),))
        # share x drawn, rounded up or down at random to whole 5 ms steps
        env._g1_action_delay_ms[ids] = 5 * torch.floor(share * drawn + torch.rand(len(ids)) * (share < 1.0)).long()
    for attr, key in (("_g1_action_delay", "action_delay_steps"), ("_g1_obs_delay", "obs_delay_steps")):
        top = dr[key]
        if getattr(env, attr, None) is None:
            setattr(env, attr, torch.full((env.num_envs,), top, dtype=torch.long))
        if not dr["delay_random"]:
            continue
        draw = torch.randint(0, top + 1, (len(ids),))
        draw[torch.rand(len(ids)) >= share] = 0
        getattr(env, attr)[ids] = draw


class SensorDelay:
    """Patch 110: an observation term whose value arrives late. Patch 111: by
    each robot's own delay (env._g1_obs_delay, at most ``steps``). The history
    advances once per env step (common_step_counter); a second call in the same
    step replaces the newest entry."""

    def __init__(self, func, steps: int):
        self.func, self.steps, self.buffer, self.counter = func, steps, LagBuffer(steps), None
        functools.update_wrapper(self, func)  # keeps the signature the manager checks

    def __call__(self, env, *args, **kwargs):
        now = self.func(env, *args, **kwargs)
        step = int(env.common_step_counter)
        fresh = env.episode_length_buf == 0
        self.buffer.push(now, fresh, replace_newest=step == self.counter)
        self.counter = step
        return self.buffer.read(robot_delays(env, "_g1_obs_delay", self.steps))


def friction_scale(dr, step: int) -> float:
    """Friction ramp progress in [0, 1], rounded down to FRICTION_STEP (1 without a ramp)."""
    ramp = dr.get("friction_ramp_iterations", 0)
    if not ramp:
        return 1.0
    progress = min(step / (STEPS_PER_ITERATION * ramp), 1.0)
    return round(int(progress / FRICTION_STEP + 1e-9) * FRICTION_STEP, 6)


def friction_values(draw, scale):
    """Per-robot friction: 1.0 at scale 0, the drawn value at scale 1."""
    return 1.0 - scale * (1.0 - draw)


def _apply_friction(env, dr) -> None:
    """Write one friction value per robot to all its shapes when the ramp moves."""
    scale = friction_scale(dr, int(env.common_step_counter))
    if scale == getattr(env, "_g1_friction_scale", None):
        return
    if getattr(env, "_g1_friction_draw", None) is None:
        lo, hi = dr["friction_range"]
        env._g1_friction_draw = torch.empty(env.num_envs).uniform_(lo, hi)
    mu = friction_values(env._g1_friction_draw, scale)
    view = env.scene["robot"].root_physx_view
    materials = view.get_material_properties()          # [N, shapes, 3] on the CPU
    materials[:, :, 0] = mu[:, None]
    materials[:, :, 1] = mu[:, None]
    view.set_material_properties(materials, torch.arange(env.num_envs))
    env._g1_friction_scale = scale


def scale_noise(noise, base, scale) -> None:
    """Set a uniform noise cfg to ``scale`` times its full range ``base``."""
    noise.n_min, noise.n_max = base[0] * scale, base[1] * scale


def _apply_scale(env, dr, scale) -> None:
    """Pushes and policy observation noise at ``scale`` of full strength
    (both are read from their cfgs at every call)."""
    if dr["push"]:
        params = env.event_manager.get_term_cfg(PUSH_TERM).params
        base = getattr(env, "_g1_push_range", None)
        if base is None:
            base = env._g1_push_range = {k: tuple(v) for k, v in params["velocity_range"].items()}
        params["velocity_range"] = {k: (v[0] * scale, v[1] * scale) for k, v in base.items()}
    if dr["obs_noise"]:
        bases = getattr(env, "_g1_noise_range", None)
        terms = env.observation_manager._group_obs_term_cfgs["policy"]
        if bases is None:
            bases = env._g1_noise_range = [
                (t.noise.n_min, t.noise.n_max) if hasattr(getattr(t, "noise", None), "n_min") else None
                for t in terms]
        for term, base in zip(terms, bases):
            if base is not None:
                scale_noise(term.noise, base, scale)


def real_stair_frame(course, targets, offset, plan_rows):
    """Patch 83: course and targets for judging feet against the real stairs.

    The plan, the observations, the walk-in stop and the gate use the
    believed stairs (``course`` from course_tensors). Rewards and tread
    acceptance must use the real ones, or a landing that follows the
    believed plan is paid even when it misses the real tread (replays of
    137100 with a 3 cm error: 7/70 and 6/70 clean). Stair-plan targets
    (``plan_rows`` [N]) move by the error so they sit on the real treads
    and keep the grid the tread checks rely on; rolling-clock targets are
    relative to the feet and stay. Returns the inputs unchanged when off.
    """
    if not torch.is_tensor(offset):
        if offset != 0.0:
            raise ValueError("stair belief offset must be a tensor or 0.0")
        return course, targets
    real = dict(course)
    real["first_riser_x"] = course["first_riser_x"] - offset
    shift = torch.where(plan_rows, offset, torch.zeros_like(offset))
    targets = targets.clone()
    targets[..., 0] -= shift[:, None]
    return real, targets
