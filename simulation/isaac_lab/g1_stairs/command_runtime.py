"""Command helpers: platform finish speed and the replay forward ramp."""

from __future__ import annotations

import math


def platform_finish_speed(
    local_x, stop_x, cruise_speed, feet_safe, settling, reset,
    *, slowdown_distance=0.35, creep_speed=0.08, resume_x=None,
):
    """Pure tensor command logic; preserve settling until episode reset."""
    import torch

    if not (0 < creep_speed <= cruise_speed <= 0.50):
        raise ValueError("require 0 < creep <= cruise <= 0.50")
    if not math.isfinite(slowdown_distance) or slowdown_distance <= 0:
        raise ValueError("slowdown_distance must be positive and finite")
    if resume_x is None:
        resume_x = stop_x - 0.10
    if not (math.isfinite(stop_x) and math.isfinite(resume_x)):
        raise ValueError("stop_x and resume_x must be finite")
    if resume_x > stop_x:
        raise ValueError("resume_x must not exceed stop_x")
    # Settling is valid only with both feet safely supported.
    settling = (
        ~reset
        & feet_safe
        & (
            (settling & (local_x >= resume_x))
            | (local_x >= stop_x)
        )
    )
    speed = (
        cruise_speed * ((stop_x - local_x) / slowdown_distance).clamp(0.0, 1.0)
    ).clamp_min(creep_speed)

    # Do not drive beyond the stopping target when support is unsafe.
    # This safety hold is NOT credited as supported settling.
    stop_command = ~reset & (settling | (local_x >= stop_x))
    return torch.where(
        stop_command, torch.zeros_like(speed), speed
    ), settling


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
