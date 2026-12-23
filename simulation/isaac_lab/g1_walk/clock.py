"""Gait clock and command sampling of the flat walker (plain torch).

One cycle is PERIOD_S. Left and right are half a cycle apart, and each foot is
scheduled on the ground for the first STANCE_FRACTION of its own cycle. The
clock runs only while the command asks for motion; standing still shows
(0, 0) and schedules both feet on the ground.
"""
from __future__ import annotations

import math

import torch

# Unitree's own rhythm in the replays of 2026-12-21: 0.56, 0.58 and 0.60 s at
# 0.3, 0.6 and 1.0 m/s; feet on the ground 73, 65 and 61 % of the time.
# Must be an even number of 0.02 s control steps. 0.58 s is 29: one foot always
# got a control step more than the other, and the walk turned by up to 0.5 deg/s.
PERIOD_S = 0.60
STANCE_FRACTION = 0.62
# A move starts just before one foot's lift-off: left at 0.5, right at 0.0.
START_PHASES = (0.5, 0.0)
# Below both limits the command means "stand still" (joystick noise).
MIN_SPEED_MPS = 0.05
MIN_TURN_RADPS = 0.05
MODES = ("stand", "forward", "backward", "turn", "sideways", "mixed")


def is_moving(command: torch.Tensor) -> torch.Tensor:
    return (command[:, :2].norm(dim=-1) >= MIN_SPEED_MPS) | (command[:, 2].abs() >= MIN_TURN_RADPS)


def advance_phase(phase, moving, was_moving, start_right, dt):
    """Next phase in [0, 1): start phase when a move begins, 0 while standing."""
    start = torch.where(start_right, START_PHASES[1], START_PHASES[0])
    running = (phase + dt / PERIOD_S) % 1.0
    phase = torch.where(was_moving, running, start.to(phase.dtype))
    return torch.where(moving, phase, torch.zeros_like(phase))


def clock_signal(phase, moving):
    """[N, 2] (sin, cos), zero while standing. The mirror image is the negative."""
    angle = 2.0 * math.pi * phase
    return torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1) * moving[:, None]


def scheduled_stance(phase, moving):
    """[N, 2] bool (left, right): this foot should be on the ground now."""
    feet = torch.stack((phase, (phase + 0.5) % 1.0), dim=-1)
    return (feet < STANCE_FRACTION) | ~moving[:, None]


def step_height(command):
    """[N] wanted space under the foot at mid-swing: 1.5 cm for stepping on the
    spot, growing with the length of the step to 3 cm from 0.5 m/s. A turn
    moves each foot on a circle of about 0.12 m around the body."""
    speed = command[:, :2].norm(dim=-1) + 0.12 * command[:, 2].abs()
    return 0.015 + 0.015 * (speed / 0.5).clamp_max(1.0)


def swing_height(phase, moving):
    """[N, 2] (left, right): 0 on the ground, 1 at mid-swing, with a soft start
    and end so that lift-off and landing stay gentle."""
    feet = torch.stack((phase, (phase + 0.5) % 1.0), dim=-1)
    swing = ((feet - STANCE_FRACTION) / (1.0 - STANCE_FRACTION)).clamp(0.0, 1.0)
    return torch.sin(math.pi * swing).square() * moving[:, None]


def ramp(start: float, end: float, progress: float) -> float:
    return start + (end - start) * min(max(progress, 0.0), 1.0)


def sample_commands(n, shares, forward, lateral, turn, device="cpu"):
    """[n, 3] commands (vx, vy, wz). ``shares`` follows MODES; ``lateral`` and
    ``turn`` are symmetric limits. "forward" and "mixed" draw from the whole
    ``forward`` range, "backward" only from its negative part."""
    mode = torch.multinomial(torch.tensor(shares, dtype=torch.float32, device=device), n, replacement=True)
    vx = torch.empty(n, device=device).uniform_(*forward)
    vy = torch.empty(n, device=device).uniform_(-lateral, lateral)
    wz = torch.empty(n, device=device).uniform_(-turn, turn)
    mixed, backward = mode == MODES.index("mixed"), mode == MODES.index("backward")
    vx = torch.where(backward, torch.empty(n, device=device).uniform_(forward[0], 0.0), vx)
    command = torch.stack((
        vx * ((mode == MODES.index("forward")) | backward | mixed),
        vy * ((mode == MODES.index("sideways")) | mixed),
        wz * ((mode == MODES.index("turn")) | mixed),
    ), dim=-1)
    return command * is_moving(command)[:, None]


class CycleMean:
    """Mean of the last gait cycle of a per-robot vector, one sample per step."""

    def __init__(self, n, width, dt, device="cpu"):
        self.steps = round(PERIOD_S / dt)
        self.buffer = torch.zeros(n, self.steps, width, device=device)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.cursor = 0

    def push(self, value):
        self.buffer[:, self.cursor] = value
        self.cursor = (self.cursor + 1) % self.steps
        self.count = (self.count + 1).clamp_max(self.steps)

    def reset(self, ids):
        self.buffer[ids] = 0.0
        self.count[ids] = 0

    def mean(self):
        return self.buffer.sum(dim=1) / self.count.clamp_min(1)[:, None]
