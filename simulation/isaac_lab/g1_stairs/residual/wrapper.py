"""Frozen balance-teacher plus bounded trainable residual control.

This module deliberately sits outside Isaac Lab's ActionManager.  The
specialist environment therefore keeps its validated 29-DoF
JointPositionAction contract while RSL-RL learns only a bounded correction to
a frozen, feedback-controlled balance policy.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from ..contracts import BODY_JOINTS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_unitree_onnx_teacher(
    onnx_path: str | Path,
    *,
    device: str | torch.device,
    observation_dim: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Frozen official Unitree velocity actor (480 -> 29) as the teacher.

    The teacher reads only the leading ``observation_dim`` policy channels,
    which must be the Unitree locomotion prefix of the runtime observation.
    """
    from .initialization import LOCOMOTION_OBS_DIM, load_frozen_unitree_actor

    if int(observation_dim) != LOCOMOTION_OBS_DIM:
        raise ValueError(
            f"Unitree ONNX teacher reads {LOCOMOTION_OBS_DIM} channels, "
            f"got teacher_observation_dim={observation_dim}"
        )
    path = Path(onnx_path).resolve()
    actor = load_frozen_unitree_actor(path, str(device))
    metadata = {
        "teacher_type": "unitree_onnx",
        "source": str(path),
        "source_sha256": _sha256(path),
        "observation_dim": LOCOMOTION_OBS_DIM,
        "observation_slice": "prefix",
        "action_dim": len(BODY_JOINTS),
        "frozen": True,
    }
    return actor, metadata


def teacher_observation(policy_obs: torch.Tensor, expected_dim: int) -> torch.Tensor:
    """The teacher reads the leading ``expected_dim`` channels (Unitree's 480-D
    observation); the stair channels after them are for the residual only."""
    if policy_obs.ndim != 2:
        raise RuntimeError(
            f"policy observations must be rank-2, got {tuple(policy_obs.shape)}"
        )
    width = int(policy_obs.shape[1])
    if width < expected_dim:
        raise RuntimeError(
            f"teacher needs a {expected_dim}-channel prefix, runtime={width}"
        )
    return policy_obs[:, :expected_dim]


class MirrorAveragedTeacher(torch.nn.Module):
    """Frozen teacher made exactly left/right symmetric: (T(s) + M T(M s)) / 2.

    The Unitree velocity actor is not equivariant on the residual policy's
    states (run 20261103_160202 model_8200: ankle roll bias ~0.1 rad), and
    the residual learned a lopsided correction for it (right turn ~5 deg/s
    once the residual is averaged) whose side effect was the knee limp.
    Averaged, the teacher's own gait is unchanged (model_0: stance knee
    0.25/0.25, drift 0.1 deg/s) and mirror augmentation of the residual
    becomes physically consistent. Reads the 480-D Unitree prefix only.
    """

    def __init__(self, teacher):
        super().__init__()
        from ..footsteps.symmetry import mirror_actions, mirror_teacher_obs
        self.teacher = teacher
        self._mirror_obs = mirror_teacher_obs
        self._mirror_actions = mirror_actions

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.teacher(obs) + self._mirror_actions(self.teacher(self._mirror_obs(obs))))


def residual_scale_vector(
    scale_by_joint: dict[str, float],
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return scale vector in canonical BODY_JOINTS order."""

    missing = [name for name in BODY_JOINTS if name not in scale_by_joint]
    extra = sorted(set(scale_by_joint) - set(BODY_JOINTS))
    if missing or extra:
        parts = []
        if missing:
            parts.append("missing: " + ", ".join(missing))
        if extra:
            parts.append("unknown: " + ", ".join(extra))
        raise ValueError("invalid residual joint scale map (" + "; ".join(parts) + ")")

    values = [float(scale_by_joint[name]) for name in BODY_JOINTS]
    if any(value < 0.0 for value in values):
        raise ValueError("residual joint scales must be >= 0")

    return torch.tensor(values, device=device, dtype=dtype)


def residual_clip_vector(
    control: dict,
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """[29] residual clip in BODY_JOINTS order (raw action units).

    ``residual_clip`` everywhere; ``residual_clip_by_joint`` overrides single
    joints. Left and right must match: the symmetric actor clips f(s) and
    f(M s) with the same vector (residual/symmetry.py).

    Patch 64: per joint because only the swing knee and hip pitch run out of
    correction on tall risers (run 20261115_092331 model_81200: first-step
    knee command pinned at teacher + 2 and at the executed clip from 16 cm
    up, foot apex 19.2 cm at every riser), while waist, hip roll / yaw and
    arm outputs sit beyond the clip most of the time and must stay bounded.
    """
    base = float(control.get("residual_clip", 1.0))
    by_joint = control.get("residual_clip_by_joint") or {}
    if not isinstance(by_joint, dict):
        raise ValueError("residual_clip_by_joint must be a mapping")
    unknown = sorted(set(by_joint) - set(BODY_JOINTS))
    if unknown:
        raise ValueError("unknown residual_clip_by_joint joints: " + ", ".join(unknown))
    values = [float(by_joint.get(name, base)) for name in BODY_JOINTS]
    if any(value <= 0.0 for value in values):
        raise ValueError("residual clips must be > 0")
    clip = dict(zip(BODY_JOINTS, values))
    for name in BODY_JOINTS:
        if name.startswith("left_") and clip[name] != clip["right_" + name[len("left_"):]]:
            raise ValueError(f"residual clip of {name} differs from its right partner")
    return torch.tensor(values, device=device, dtype=dtype)


def clamp_abs(value: torch.Tensor, clip) -> torch.Tensor:
    """Clamp to +-clip; ``clip`` is a number or a tensor broadcast over joints."""
    clip = torch.as_tensor(clip, device=value.device, dtype=value.dtype)
    return torch.maximum(torch.minimum(value, clip), -clip)


def compose_balance_residual_action(
    teacher_action: torch.Tensor,
    residual_action: torch.Tensor,
    *,
    residual_scale: torch.Tensor,
    residual_clip: float | torch.Tensor,
    executed_clip: float,
) -> torch.Tensor:
    """Compose teacher + bounded residual in raw 29-D action units.

    ``residual_clip``: one number or one per joint ([29], residual_clip_vector).
    """

    if teacher_action.shape != residual_action.shape:
        raise ValueError(
            "teacher/residual action shape mismatch: "
            f"{tuple(teacher_action.shape)} vs {tuple(residual_action.shape)}"
        )
    if teacher_action.ndim != 2 or teacher_action.shape[1] != len(BODY_JOINTS):
        raise ValueError(
            f"expected teacher/residual actions [N, {len(BODY_JOINTS)}]"
        )
    if residual_scale.shape != (len(BODY_JOINTS),):
        raise ValueError(
            f"residual_scale must have shape ({len(BODY_JOINTS)},)"
        )
    clip = torch.as_tensor(residual_clip, device=residual_action.device, dtype=residual_action.dtype)
    if clip.shape not in ((), (len(BODY_JOINTS),)) or not bool((clip > 0.0).all()) or executed_clip <= 0.0:
        raise ValueError("residual_clip (scalar or one per joint) and executed_clip must be > 0")
    if not torch.isfinite(teacher_action).all():
        raise RuntimeError("balance teacher produced non-finite action")
    if not torch.isfinite(residual_action).all():
        raise RuntimeError("residual policy produced non-finite action")

    bounded_residual = clamp_abs(residual_action, clip)
    executed = teacher_action + bounded_residual * residual_scale
    return executed.clamp(-executed_clip, executed_clip)


def _policy_observation(observations: Any) -> torch.Tensor:
    """Resolve the actor observation from RSL-RL's observation container.

    RSL-RL 2.3 uses ``TensorDict`` for grouped observations.  TensorDict is
    intentionally handled by its mapping-like ``get`` API rather than by an
    ``isinstance(..., dict)`` check.  The tuple/list fallback keeps this
    wrapper compatible with older adapter layers that may return
    ``(observations, extras)``.
    """

    if isinstance(observations, torch.Tensor):
        return observations

    getter = getattr(observations, "get", None)
    if callable(getter):
        for key in ("policy", "obs"):
            value = getter(key, None)
            if isinstance(value, torch.Tensor):
                return value

    if isinstance(observations, (tuple, list)):
        for value in observations:
            try:
                return _policy_observation(value)
            except RuntimeError:
                continue

    raise RuntimeError(
        "frozen balance residual controller could not resolve policy observation tensor; "
        f"container_type={type(observations).__module__}.{type(observations).__qualname__}"
    )


def floor_step_scale(on_plan, climbed, target_z, riser_height, fraction):
    """[N] part of the residual that is used: ``fraction`` while the next foothold
    is on the floor before the stairs, 1 on the stairs and after the climb.

    Unitree's walk swings the foot straight, the residual turns the leg out: from
    a stop at 0.4 m the foot of run N 158100 goes 4 cm sideways, 1 cm at one half.
    """
    floor = ~climbed & (~on_plan | (target_z < 0.5 * riser_height))
    return torch.where(floor, fraction, 1.0)


def residual_gate_weight(previous, active, reset, dt, fade_s):
    """Residual weight [N] for the stair-tile gate (patch 66, replay option).

    1 while ``active`` (a stair tile not yet climbed); after the climb it
    falls linearly to 0 over ``fade_s`` seconds, so the platform and flat
    tiles end on the frozen Unitree teacher alone; 0 from the start on flat
    tiles (``reset`` rows that are not active).
    """
    if fade_s <= 0.0:
        raise ValueError("residual gate fade must be > 0 s")
    faded = (previous - dt / fade_s).clamp_min(0.0)
    off = torch.where(reset, torch.zeros_like(previous), faded)
    return torch.where(active, torch.ones_like(previous), off)


def residual_gate_walk_in_weight(previous, active, reset, dt, fade_in_s, fade_out_s):
    """Residual weight [N] for the walk-in gate (patch 75a, replay option).

    0 at reset (teacher alone); rises linearly to 1 over ``fade_in_s`` while
    ``active`` (stairs ahead within the walk-in distance, not yet climbed),
    falls linearly to 0 over ``fade_out_s`` otherwise (after the climb).
    """
    if fade_in_s <= 0.0 or fade_out_s <= 0.0:
        raise ValueError("residual gate fades must be > 0 s")
    previous = torch.where(reset, torch.zeros_like(previous), previous)
    up = (previous + dt / fade_in_s).clamp_max(1.0)
    down = (previous - dt / fade_out_s).clamp_min(0.0)
    return torch.where(active, up, down)


ARM_JOINTS = tuple(n for n in BODY_JOINTS if "shoulder" in n or "elbow" in n or "wrist" in n)


def hold_arm_actions(executed, held, weight, arm_mask):
    """Patch 95 (replay probe): arm joints blended from the executed action
    to ``held`` by the residual gate weight; other joints unchanged.

    executed, held [N,29]; weight [N] in [0, 1]; arm_mask [29] bool.
    """
    w = (weight[:, None] * arm_mask[None, :].to(executed.dtype))
    return executed * (1.0 - w) + held * w


WAIST_ROLL = BODY_JOINTS.index("waist_roll_joint")
NEWEST_GRAVITY = slice(27, 30)  # projected gravity in the policy observation, last of 5 frames


def level_waist_residual(residual, teacher, gravity, fraction, *, scale, clip, default_rad, action_scale):
    """Patch 133: raw waist roll residual [N] that moves the waist roll command
    ``fraction`` of the way to a level torso (waist roll = minus pelvis roll),
    inside the policy's own limit +-``clip``.

    residual, teacher: raw waist roll values [N]; gravity: [N,3] in the pelvis frame.
    """
    pelvis_roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    level = (-pelvis_roll - default_rad) / action_scale
    command = teacher + residual.clamp(-clip, clip) * scale
    return (((1.0 - fraction) * command + fraction * level - teacher) / scale).clamp(-clip, clip)


KNEE_JOINTS = ("left_knee_joint", "right_knee_joint")


KNEE_HARD_STOP_RAD = -0.087
STEPS_PER_ITERATION = 24  # agent_cfg num_steps_per_env, as domain_randomization


def ramped(start, final, ramp_iterations, step):
    """Patches 103/104: value after ``step`` env steps, linear from ``start``
    (chosen so the first iterations match the resumed policy) to ``final``
    over ``ramp_iterations``, then held; no ramp (replays) gives final."""
    if not ramp_iterations:
        return final
    progress = min(step / (STEPS_PER_ITERATION * ramp_iterations), 1.0)
    return start + (final - start) * progress


def floor_knee_actions(executed, floor_raw, knee_ids):
    """Patch 102: knee commands kept at or above ``floor_raw`` (raw action
    units), other joints unchanged. A knee target beyond the hard stop
    (-0.087 rad) only loads the stop: 142600 commanded a median -0.10 rad at
    its locks (6.6% of climb frames, 2/3 of them on the ground before riser 1).

    executed [N,29]; floor_raw float; knee_ids list of column indices.
    """
    out = executed.clone()
    out[:, knee_ids] = out[:, knee_ids].clamp_min(floor_raw)
    return out


def start_raw_mask(moving_s, moving, reset, dt, start_s):
    """Raw-teacher start (patch 66e): returns (new moving time [N], use raw [N]).

    The mirror-averaged teacher cannot pick a first foot from a symmetric
    standing start: T(s) steps one leg, M T(M s) the other, the average lifts
    neither. Flat replays at 0.35-0.6 m/s held both feet down for 0.5 s while
    the pelvis ran 8-12 cm ahead of them; at 1.0 m/s 10/10 fell. The raw
    teacher steps within 0.2 s. So the raw teacher drives the first
    ``start_s`` seconds after a move command begins (from standing or reset),
    then the averaged one.

    Patch 78b: the raw side is drawn 50/50 per move (start_side_draw): T(s)
    or its mirror M T(M s). Each is one decisive Unitree start; a fixed T(s)
    always led with the same leg and kicked the heading one way (+1.2..+1.4
    deg at 1.5 s, run 20261116_170635 v100 test).
    """
    if start_s <= 0.0:
        raise ValueError("raw-teacher start must be > 0 s")
    moving_s = torch.where(moving & ~reset, moving_s + dt, torch.zeros_like(moving_s))
    return moving_s, moving & (moving_s <= start_s)


STEP_LIFT_MIN_S = 0.10   # a foot unloaded this long counts as lifted (not a weight shift)
STEP_ARM_S = 0.10        # ignore unloading in the first 0.1 s of a move (spawn settling)


def start_step_done(unloaded_s, done, moving_s, supported, dt):
    """Patch 81: has the first step of this move been taken? Returns (new
    per-foot unloaded time [N, 2], done [N]). A step = a foot unloaded for at
    least STEP_LIFT_MIN_S, then loaded again. Cleared when a move starts."""
    fresh = moving_s <= dt * 1.5
    armed = (moving_s > STEP_ARM_S)[:, None]
    lifted = unloaded_s >= STEP_LIFT_MIN_S
    landed = (lifted & supported).any(dim=-1)
    unloaded_s = torch.where(~supported & armed, unloaded_s + dt, torch.zeros_like(unloaded_s))
    done = torch.where(fresh, torch.zeros_like(done), done | landed)
    unloaded_s = torch.where(fresh[:, None], torch.zeros_like(unloaded_s), unloaded_s)
    return unloaded_s, done


def start_side_draw(side, moving_s, dt, draw):
    """[N] raw-start side (0 = T(s), 1 = M T(M s)): redrawn from ``draw``
    on the first step of a move (moving time back to one step), else kept."""
    fresh = (moving_s > 0.0) & (moving_s <= dt * 1.5)
    return torch.where(fresh, draw.to(side.dtype), side)


class FrozenBalanceResidualWrapper:
    """Interpret RSL-RL actions as bounded residuals around a frozen teacher."""

    def __init__(
        self,
        wrapped,
        *,
        teacher_onnx: str | Path,
        teacher_observation_dim: int | None = None,
        scale_by_joint: dict[str, float],
        residual_clip: float | torch.Tensor = 1.0,
        executed_clip: float = 5.0,
        teacher_symmetry: str = "off",
        residual_gate: str = "off",
        residual_gate_fade_s: float = 0.8,
        teacher_start_raw_s: float = 0.0,
        teacher_start_until_step: bool = False,
        residual_gate_walk_in_m: float = 0.6,
        residual_gate_fade_in_s: float = 0.4,
        residual_gate_resync_clock: bool = False,
        arm_hold_during_climb: bool = False,
        knee_target_floor_rad: float | None = None,
        knee_floor_ramp_iterations: int = 0,
        arm_hold_fraction: float | None = None,
        arm_hold_ramp_iterations: int = 0,
        waist_level_fraction: float | None = None,
        waist_level_ramp_iterations: int = 0,
        floor_step_fraction: float | None = None,
        action_delay_steps: int = 0,
        action_delay_ms: tuple[int, int] = (0, 0),
    ) -> None:
        self._wrapped = wrapped
        # Patch 109 (sim-to-real probe): the executed action reaches the joints
        # this many policy steps late (20 ms each). Patch 109b: delayed inside the
        # joint action term, so the policy still observes its own last command
        # (as on the robot), not the delayed one.
        # Patch 111: per robot (env._g1_action_delay, at most action_delay_steps).
        if not 0 <= int(action_delay_steps) <= 3:
            raise ValueError("action_delay_steps must be in [0, 3]")
        self._action_delay_max = int(action_delay_steps)
        # Patch 127: or late by part of a policy step (5, 10 or 15 ms), patch 129:
        # each robot by its own env._g1_action_delay_ms, up to this maximum.
        self._action_delay_ms = int(action_delay_ms[1])
        self._delay_installed = False
        # Patch 102: lowest knee target [rad]; None keeps the old behaviour.
        self._knee_floor_rad = None if knee_target_floor_rad is None else float(knee_target_floor_rad)
        if self._knee_floor_rad is not None and not -0.087 <= self._knee_floor_rad <= 0.3:
            raise ValueError("knee_target_floor_rad must be in [-0.087, 0.3] (hard stop to default pose)")
        self._knee_floor_ramp = int(knee_floor_ramp_iterations)
        if self._knee_floor_ramp < 0 or (self._knee_floor_ramp and self._knee_floor_rad is None):
            raise ValueError("knee_floor_ramp_iterations must be >= 0 and needs knee_target_floor_rad")
        self._knee_default = None
        # Patch 95: replay probe. Arms held at their pose when the climb gate
        # starts to open, blended in with the gate (arm swing during the climb
        # is 4-5 times the walk-in swing; does it carry balance?).
        # Patch 104: hold only a fraction of the way (arm_hold_fraction in [0, 1],
        # 1.0 = patch 95), optionally ramped in from 0 during training.
        if arm_hold_fraction is not None and arm_hold_during_climb:
            raise ValueError("give arm_hold_during_climb or arm_hold_fraction, not both")
        self._arm_fraction = 1.0 if arm_hold_during_climb else (None if arm_hold_fraction is None else float(arm_hold_fraction))
        if self._arm_fraction is not None and not 0.0 <= self._arm_fraction <= 1.0:
            raise ValueError("arm_hold_fraction must be in [0, 1]")
        self._arm_ramp = int(arm_hold_ramp_iterations)
        if self._arm_ramp < 0 or (self._arm_ramp and self._arm_fraction is None):
            raise ValueError("arm_hold_ramp_iterations must be >= 0 and needs arm_hold_fraction")
        self._arm_hold = self._arm_fraction is not None
        if self._arm_hold and residual_gate != "after_stop":
            raise ValueError("arm hold needs residual_gate after_stop")
        self._arm_held = None
        # Patch 133: waist roll command moved this fraction of the way to a level torso.
        self._waist_level = None if waist_level_fraction is None else float(waist_level_fraction)
        if self._waist_level is not None and not 0.0 <= self._waist_level <= 1.0:
            raise ValueError("waist_level_fraction must be in [0, 1]")
        if self._waist_level is not None and residual_gate != "after_stop":
            raise ValueError("waist_level_fraction needs residual_gate after_stop")
        self._waist_ramp = int(waist_level_ramp_iterations)
        if self._waist_ramp < 0 or (self._waist_ramp and self._waist_level is None):
            raise ValueError("waist_level_ramp_iterations must be >= 0 and needs waist_level_fraction")
        self._waist_terms = None
        # Patch 136: part of the residual used for steps on the floor before the stairs.
        self._floor_step = None if floor_step_fraction is None else float(floor_step_fraction)
        if self._floor_step is not None and not 0.0 <= self._floor_step <= 1.0:
            raise ValueError("floor_step_fraction must be in [0, 1]")
        if self._floor_step is not None and residual_gate != "after_stop":
            raise ValueError("floor_step_fraction needs residual_gate after_stop")
        self._start_raw_s = float(teacher_start_raw_s)
        # Patch 81: one-sided teacher until the first step lands (cap
        # teacher_start_raw_s), not for a fixed time: a 1 s command ramp
        # (walk-in, joystick) outlasted the 0.5 s window and the averaged
        # teacher hesitated (137100 walk-in: first lift 1.3-1.4 s, hips 8 cm ahead).
        self._start_until_step = bool(teacher_start_until_step)
        self._moving_s = None
        self._start_unloaded_s = None
        if self._start_until_step and self._start_raw_s <= 0.0:
            raise ValueError("teacher_start_until_step needs teacher_start_raw_s > 0 (the cap)")
        if residual_gate not in ("off", "stair_tiles", "walk_in", "after_stop"):
            raise ValueError("residual_gate must be 'off', 'stair_tiles', 'walk_in' or 'after_stop'")
        self._gate = residual_gate
        self._gate_fade_s = float(residual_gate_fade_s)
        self._gate_walk_in_m = float(residual_gate_walk_in_m)
        self._gate_fade_in_s = float(residual_gate_fade_in_s)
        self._gate_resync = bool(residual_gate_resync_clock)
        if residual_gate == "walk_in" and not 0.0 < self._gate_walk_in_m <= 3.0:
            raise ValueError("residual_gate_walk_in_m must be in (0, 3] m")
        self._gate_weight = None
        self._teacher, self.teacher_metadata = load_frozen_unitree_onnx_teacher(
            teacher_onnx,
            device=self.device,
            observation_dim=int(teacher_observation_dim or 0),
        )
        if teacher_symmetry not in ("off", "average"):
            raise ValueError("teacher_symmetry must be 'off' or 'average'")
        self._raw_teacher = self._teacher
        if self._start_raw_s < 0.0 or (self._start_raw_s > 0.0 and teacher_symmetry != "average"):
            raise ValueError("teacher_start_raw_s needs teacher_symmetry average and must be >= 0")
        if teacher_symmetry == "average":
            self._teacher = MirrorAveragedTeacher(self._teacher)
        self.teacher_metadata = {**self.teacher_metadata, "teacher_symmetry": teacher_symmetry}
        self._scale = residual_scale_vector(
            scale_by_joint,
            device=self.device,
        )
        # One number or one per joint ([29], residual_clip_vector).
        self._residual_clip = torch.as_tensor(residual_clip, device=self.device, dtype=torch.float32)
        self._executed_clip = float(executed_clip)
        if (self._residual_clip.shape not in ((), (len(BODY_JOINTS),))
                or not bool((self._residual_clip > 0.0).all())):
            raise ValueError("residual_clip must be > 0 (scalar or one per joint)")
        if self._executed_clip <= 0.0:
            raise ValueError("executed_clip must be > 0")

        self._last_observations = None
        self.last_teacher_actions = None
        self.last_residual_actions = None
        self.last_executed_actions = None

        print(
            "[INFO] Frozen balance residual controller:",
            {
                **self.teacher_metadata,
                "residual_clip": float(self._residual_clip.min()),
                "residual_clip_wider": ({} if self._residual_clip.ndim == 0 else {
                    name: value for name, value in zip(BODY_JOINTS, self._residual_clip.tolist())
                    if value != float(self._residual_clip.min())}),
                "executed_clip": self._executed_clip,
                "residual_gate": self._gate,
                "residual_gate_walk_in_m": self._gate_walk_in_m,
                "residual_gate_fade_in_s": self._gate_fade_in_s,
                "residual_gate_resync_clock": self._gate_resync,
                "arm_hold_during_climb": self._arm_hold,
                "arm_hold_fraction": self._arm_fraction,
                "arm_hold_ramp_iterations": self._arm_ramp,
                "waist_level_fraction": self._waist_level,
                "waist_level_ramp_iterations": self._waist_ramp,
                "floor_step_fraction": self._floor_step,
                "knee_target_floor_rad": self._knee_floor_rad,
                "knee_floor_ramp_iterations": self._knee_floor_ramp,
                "teacher_start_raw_s": self._start_raw_s,
                "teacher_start_until_step": self._start_until_step,
                "scale_by_joint": {
                    name: float(self._scale[index].item())
                    for index, name in enumerate(BODY_JOINTS)
                },
            },
            flush=True,
        )

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def get_observations(self):
        observations = self._wrapped.get_observations()
        self._last_observations = observations
        return observations

    def step(self, residual_actions: torch.Tensor):
        if self._last_observations is None:
            # Defensive fallback for wrappers/runners that call step before an
            # explicit get_observations() after construction/reset.
            self._last_observations = self._wrapped.get_observations()

        policy_obs = teacher_observation(
            _policy_observation(self._last_observations),
            int(self.teacher_metadata["observation_dim"]),
        )

        with torch.no_grad():
            teacher_actions = self._teacher(policy_obs)
        if self._waist_level is not None:
            residual_actions = self._level_waist(residual_actions, teacher_actions, policy_obs)
        if self._gate in ("stair_tiles", "walk_in", "after_stop"):
            residual_actions = self._gated(residual_actions)
        with torch.no_grad():
            if self._start_raw_s > 0.0:
                teacher_actions = self._raw_start(policy_obs, teacher_actions)

        executed_actions = compose_balance_residual_action(
            teacher_actions,
            residual_actions,
            residual_scale=self._scale,
            residual_clip=self._residual_clip,
            executed_clip=self._executed_clip,
        )
        if self._arm_hold:
            executed_actions = self._hold_arms(executed_actions)
        if self._knee_floor_rad is not None:
            executed_actions = floor_knee_actions(executed_actions, self._knee_floor_raw_value(), self._knee_ids)

        self.last_teacher_actions = teacher_actions.detach()
        self.last_residual_actions = residual_actions.detach()
        self.last_executed_actions = executed_actions.detach()
        if not self._delay_installed:
            if self._action_delay_max:
                self._install_delay()
            elif self._action_delay_ms:
                self._install_delay_ms()

        # Make the decomposition available to read-only diagnostics/rewards
        # without changing the ActionManager contract.
        unwrapped = self.unwrapped
        unwrapped._g1_balance_teacher_action = self.last_teacher_actions
        unwrapped._g1_balance_residual_action = self.last_residual_actions
        unwrapped._g1_balance_executed_action = self.last_executed_actions

        result = self._wrapped.step(executed_actions)
        self._last_observations = result[0]
        return result


    def _install_delay(self):
        """Patch 109b: delay only what the joint action term applies."""
        from ..mdp.events import LagBuffer, robot_delays

        env = self.unwrapped
        term = env.action_manager.get_term("JointPositionAction")
        apply_now = term.process_actions
        top = self._action_delay_max
        buffer = LagBuffer(top)

        def delayed(actions):
            buffer.push(actions, env.episode_length_buf == 0)
            return apply_now(buffer.read(robot_delays(env, "_g1_action_delay", top)))

        term.process_actions = delayed
        self._delay_installed = True

    def _install_delay_ms(self):
        """Patch 127: the joints keep the previous target for the first physics
        steps of every policy step. The observed last action stays the command."""
        env = self.unwrapped
        if self._action_delay_ms >= 1000 * env.step_dt or abs(1000 * env.physics_dt - 5) > 1e-3:
            raise ValueError(f"action_delay_ms needs physics steps of 5 ms (here {env.physics_dt} s) "
                             f"and a delay below one policy step ({env.step_dt} s)")
        term = env.action_manager.get_term("JointPositionAction")
        process_now, apply_now = term.process_actions, term.apply_actions
        targets = {"old": None, "new": None, "late": None, "count": 0}

        def process(actions):
            old = targets["new"]
            process_now(actions)
            new = term._processed_actions
            # a robot that has just been reset has no previous target
            fresh = (env.episode_length_buf == 0).unsqueeze(1)
            targets.update(old=new if old is None else torch.where(fresh, new, old), new=new, count=0,
                           late=env._g1_action_delay_ms.to(new.device).unsqueeze(1) // 5)

        def apply():
            term._processed_actions = torch.where(targets["count"] < targets["late"], targets["old"], targets["new"])
            targets["count"] += 1
            apply_now()

        term.process_actions, term.apply_actions = process, apply
        self._delay_installed = True

    def _gated(self, residual_actions: torch.Tensor) -> torch.Tensor:
        """Scale the clipped residual by the stair-tile gate weight."""
        from ..terrain.state import riser_height_per_env

        env = self.unwrapped
        active = riser_height_per_env(env) > 0.0
        clock = getattr(env, "_g1_rolling_clock", None)
        if clock is not None:
            active = active & ~clock.climbed
        reset = env.episode_length_buf == 0
        if self._gate in ("walk_in", "after_stop"):
            # Patch 75a: off until the pelvis is within walk-in distance of
            # the first riser (course frame), then fade in.
            from ..footsteps.isaac import course_root_pose, course_tensors
            from ..footsteps.targets import NOMINAL_FOOT_SEPARATION_M
            course = course_tensors(env, foot_separation_m=NOMINAL_FOOT_SEPARATION_M)
            xyz, _ = course_root_pose(env)
            if self._gate == "walk_in":
                active = active & (course["first_riser_x"] - xyz[:, 0] <= self._gate_walk_in_m)
            else:
                # Patch 76: only once the walk-in has stopped and the climb began.
                climbing = getattr(env, "_g1_walk_in_climbing", None)
                active = active & (climbing if climbing is not None else torch.zeros_like(active))
            if self._gate_weight is None:
                self._gate_weight = torch.zeros_like(active, dtype=residual_actions.dtype)
            self._gate_weight = residual_gate_walk_in_weight(
                self._gate_weight, active, reset, float(env.step_dt),
                self._gate_fade_in_s, self._gate_fade_s)
            env._g1_residual_gate_weight = self._gate_weight
            env._g1_gate_resync_clock = self._gate_resync
            clip = self._residual_clip.to(residual_actions.device)
            weight = self._gate_weight
            if self._floor_step is not None:
                from ..footsteps.progress import ensure_coordinator
                targets, _, _ = ensure_coordinator(env).runtime.targets(**course)
                weight = weight * floor_step_scale(clock.on_plan, clock.climbed, targets[:, 0, 2],
                                                   course["riser_height"], self._floor_step)
            return clamp_abs(residual_actions, clip) * weight[:, None]
        if self._gate_weight is None:
            self._gate_weight = active.to(residual_actions.dtype)
        self._gate_weight = residual_gate_weight(
            self._gate_weight, active, reset, float(env.step_dt), self._gate_fade_s)
        env._g1_residual_gate_weight = self._gate_weight
        clip = self._residual_clip.to(residual_actions.device)
        return clamp_abs(residual_actions, clip) * self._gate_weight[:, None]


    def _knee_floor_raw_value(self):
        """Knee floor in raw action units: (floor - default) / action scale,
        from the robot's default pose and the JointPositionAction scale; the
        floor follows the training ramp (ramped) when one is set."""
        env = self.unwrapped
        if self._knee_default is None:
            robot = env.scene["robot"]
            art_ids, _ = robot.find_joints(list(KNEE_JOINTS), preserve_order=True)
            default = robot.data.default_joint_pos[0, art_ids]
            if abs(float(default[0]) - float(default[1])) > 1e-6:
                raise ValueError("left and right knee default positions differ")
            self._knee_default = float(default[0])
            self._knee_scale = float(env.cfg.actions.JointPositionAction.scale)
            self._knee_ids = [BODY_JOINTS.index(n) for n in KNEE_JOINTS]
            print(f"[balance_residual] knee target floor {self._knee_floor_rad:+.3f} rad, ramp {self._knee_floor_ramp} iterations (default {self._knee_default:.3f}, scale {self._knee_scale})", flush=True)
        floor = ramped(KNEE_HARD_STOP_RAD, self._knee_floor_rad, self._knee_floor_ramp, int(env.common_step_counter))
        return (floor - self._knee_default) / self._knee_scale

    def _level_waist(self, residual_actions, teacher_actions, policy_obs):
        """level_waist_residual on the waist roll column. Before the gate, so it
        fades in and out with the residual; where the gate is open the teacher
        is the averaged one used here."""
        if self._waist_terms is None:
            env = self.unwrapped
            robot = env.scene["robot"]
            ids, _ = robot.find_joints(["waist_roll_joint"])
            clip = self._residual_clip
            self._waist_terms = dict(
                scale=float(self._scale[WAIST_ROLL]),
                clip=float(clip if clip.ndim == 0 else clip[WAIST_ROLL]),
                default_rad=float(robot.data.default_joint_pos[0, ids[0]]),
                action_scale=float(env.cfg.actions.JointPositionAction.scale))
            print(f"[balance_residual] waist roll {self._waist_level:.2f} of the way to a level torso, {self._waist_terms}", flush=True)
        fraction = ramped(0.0, self._waist_level, self._waist_ramp, int(self.unwrapped.common_step_counter))
        out = residual_actions.clone()
        out[:, WAIST_ROLL] = level_waist_residual(
            residual_actions[:, WAIST_ROLL], teacher_actions[:, WAIST_ROLL], policy_obs[:, NEWEST_GRAVITY],
            fraction, **self._waist_terms)
        return out

    def _hold_arms(self, executed):
        """Capture the executed arm action while the gate is closed; once it
        opens, blend the arms to that captured pose (hold_arm_actions)."""
        weight = self._gate_weight
        if self._arm_held is None:
            self._arm_held = executed.detach().clone()
            mask = [name in ARM_JOINTS for name in BODY_JOINTS]
            self._arm_mask = torch.tensor(mask, dtype=torch.bool, device=executed.device)
        open_ = weight > 0.0
        self._arm_held = torch.where(open_[:, None], self._arm_held, executed.detach())
        fraction = ramped(0.0, self._arm_fraction, self._arm_ramp, int(self.unwrapped.common_step_counter))
        return hold_arm_actions(executed, self._arm_held, weight * fraction, self._arm_mask)


    def _raw_start(self, policy_obs, averaged):
        """Raw teacher for the first steps of a move (start_raw_mask); with
        the residual gate only where the teacher walks alone."""
        env = self.unwrapped
        command = env.command_manager.get_command("base_velocity")
        moving = (command[:, :2].norm(dim=-1) > 0.05) | (command[:, 2].abs() > 0.05)
        if self._moving_s is None:
            self._moving_s = torch.zeros(moving.shape, device=averaged.device)
            self._start_side = torch.zeros(moving.shape, dtype=torch.long, device=averaged.device)
        dt = float(env.step_dt)
        self._moving_s, use_raw = start_raw_mask(
            self._moving_s, moving, env.episode_length_buf == 0, dt, self._start_raw_s)
        self._start_side = start_side_draw(
            self._start_side, self._moving_s, dt,
            torch.randint(0, 2, moving.shape, device=averaged.device))
        if self._start_until_step:
            clock = getattr(env, "_g1_rolling_clock", None)   # created on the first env step
            supported = (clock.prev_supported if clock is not None
                         else torch.ones((moving.shape[0], 2), dtype=torch.bool, device=averaged.device))
            if self._start_unloaded_s is None:
                self._start_unloaded_s = torch.zeros((moving.shape[0], 2), device=averaged.device)
                self._start_done = torch.zeros(moving.shape, dtype=torch.bool, device=averaged.device)
            self._start_unloaded_s, self._start_done = start_step_done(
                self._start_unloaded_s, self._start_done, self._moving_s, supported, dt)
            use_raw = use_raw & ~self._start_done
        if self._gate_weight is not None:
            use_raw = use_raw & (self._gate_weight == 0.0)
        if not bool(use_raw.any()):
            return averaged
        from ..footsteps.symmetry import mirror_actions, mirror_teacher_obs
        raw = self._raw_teacher(policy_obs)
        mirrored = mirror_actions(self._raw_teacher(mirror_teacher_obs(policy_obs)))
        raw = torch.where((self._start_side == 1)[:, None], mirrored, raw)
        return torch.where(use_raw[:, None], raw, averaged)


def wrap_balance_residual_from_config(wrapped, resolved_config: dict[str, Any], training: bool = False):
    """Wrap an RSL-RL env when frozen-balance residual control is enabled.
    ``training``: apply training-only ramps (knee floor); replays use the final value."""

    cfg = resolved_config.get("balance_residual_control", {})
    if not isinstance(cfg, dict):
        raise ValueError("balance_residual_control must be a mapping")
    if not cfg.get("enabled", False):
        return wrapped
    from ..mdp.events import validate_domain_cfg
    dr = validate_domain_cfg(resolved_config.get("domain_randomization"))

    teacher_onnx = cfg.get("teacher_onnx")
    scale_by_joint = cfg.get("scale_by_joint")
    if not (isinstance(teacher_onnx, str) and teacher_onnx.strip()):
        raise ValueError("balance_residual_control needs teacher_onnx")
    if not isinstance(scale_by_joint, dict):
        raise ValueError(
            "balance_residual_control.scale_by_joint must be a mapping"
        )

    return FrozenBalanceResidualWrapper(
        wrapped,
        teacher_onnx=teacher_onnx,
        teacher_observation_dim=cfg.get("teacher_observation_dim"),
        scale_by_joint=scale_by_joint,
        residual_clip=residual_clip_vector(cfg, device="cpu"),
        executed_clip=float(cfg.get("executed_clip", 5.0)),
        teacher_symmetry=str(cfg.get("teacher_symmetry", "off")),
        residual_gate=str(cfg.get("residual_gate", "off")),
        residual_gate_fade_s=float(cfg.get("residual_gate_fade_s", 0.8)),
        teacher_start_raw_s=float(cfg.get("teacher_start_raw_s", 0.0)),
        teacher_start_until_step=bool(cfg.get("teacher_start_until_step", False)),
        residual_gate_walk_in_m=float(cfg.get("residual_gate_walk_in_m", 0.6)),
        residual_gate_fade_in_s=float(cfg.get("residual_gate_fade_in_s", 0.4)),
        residual_gate_resync_clock=bool(cfg.get("residual_gate_resync_clock", False)),
        arm_hold_during_climb=bool(cfg.get("arm_hold_during_climb", False)),
        knee_target_floor_rad=cfg.get("knee_target_floor_rad"),
        knee_floor_ramp_iterations=int(cfg.get("knee_floor_ramp_iterations", 0)) if training else 0,
        arm_hold_fraction=cfg.get("arm_hold_fraction"),
        arm_hold_ramp_iterations=int(cfg.get("arm_hold_ramp_iterations", 0)) if training else 0,
        waist_level_fraction=cfg.get("waist_level_fraction"),
        waist_level_ramp_iterations=int(cfg.get("waist_level_ramp_iterations", 0)) if training else 0,
        floor_step_fraction=cfg.get("floor_step_fraction"),
        action_delay_steps=(dr or {}).get("action_delay_steps", 0),
        action_delay_ms=(dr or {}).get("action_delay_ms", (0, 0)),
    )
