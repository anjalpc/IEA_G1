"""The flat walker (g1_walk) before and after the climb of a single-robot replay.

The stair policy was trained on top of Unitree's walk, which therefore also walks
in and walks on in training and in `simctl traces`. On the robot the flat walker
does that part. Same rules as the robot program: the walker goes to the stairs and
stands, the stair policy takes its stance for 0.6 s and climbs, and after the last
landing the walker takes over within 0.3 s, without a stop, rear foot first.
"""
from __future__ import annotations

import torch

from ..footsteps.symmetry import TEACHER_WIDTH
from ..mdp.walk_in import CLIMB, STOP

STANCE_S = 0.6
CHANGE_S = 0.3


def load_walker(path, device="cpu"):
    """Exported policy.onnx (g1_walk/policy.py ExportedPolicy) as a torch function."""
    import onnx
    from onnx import numpy_helper

    from ...g1_walk.policy import ACTION_LIMIT, POLICY_WIDTH, mirror_obs, symmetric_mean

    weights = {w.name: torch.tensor(numpy_helper.to_array(w), device=device)
               for w in onnx.load(str(path)).graph.initializer}
    layers = [(weights[f"net.{i}.weight"], weights[f"net.{i}.bias"]) for i in (0, 2, 4, 6)]
    if len(weights) != 8 or layers[0][0].shape[1] != POLICY_WIDTH:
        raise ValueError(f"{path} is not an exported flat walker")

    def net(x):
        for weight, bias in layers[:-1]:
            x = torch.nn.functional.elu(x @ weight.T + bias)
        return x @ layers[-1][0].T + layers[-1][1]

    return lambda obs: symmetric_mean(net, obs, mirror_obs).clamp(-ACTION_LIMIT, ACTION_LIMIT)


class WalkerHandover:
    """Call once per policy step; one robot."""

    def __init__(self, walker, dt: float, device="cpu"):
        from ...g1_walk import clock
        self.walker, self.dt, self.clock = walker, dt, clock
        self.phase = torch.zeros(1, device=device)
        self.was_moving = torch.zeros(1, dtype=torch.bool, device=device)
        self.right_first = torch.zeros(1, dtype=torch.bool, device=device)
        self.frames = [torch.zeros(1, 2, device=device)] * 5
        self.share, self.climbed = 1.0, False      # share of the walker in the action

    def action(self, stair_action, policy_obs, command, *, walk_in_phase: int, climb_in_s: float,
               climbed: bool, right_foot_behind: bool):
        """``climb_in_s``: time until the climb begins (STOP phase only)."""
        if climbed and not self.climbed:
            self.share = 0.0
            self.right_first[:] = right_foot_behind
        self.climbed = climbed
        stairs = not climbed and (walk_in_phase == CLIMB or (walk_in_phase == STOP and climb_in_s <= STANCE_S + 1e-6))
        moving = self.clock.is_moving(command) & (not stairs)
        self.phase = self.clock.advance_phase(self.phase, moving, self.was_moving, self.right_first, self.dt)
        self.was_moving = moving
        self.frames = self.frames[1:] + [self.clock.clock_signal(self.phase, moving)]
        if stairs:
            return stair_action
        self.share = min(1.0, self.share + self.dt / CHANGE_S)
        walk = self.walker(torch.cat((policy_obs[:, :TEACHER_WIDTH], *self.frames), dim=-1))
        return (1.0 - self.share) * stair_action + self.share * walk


def attach_walker(env, path) -> None:
    """``env``: FrozenBalanceResidualWrapper of a one-robot replay. The walker replaces
    the action on its way to the simulator; the stair policy and its wrapper stay as they are."""
    from ..footsteps.sole import FOOT_BODY_NAMES
    from ..residual.wrapper import _policy_observation

    raw = env.unwrapped
    robot = raw.scene["robot"]
    left, right = (list(robot.body_names).index(name) for name in FOOT_BODY_NAMES)
    dt = float(raw.step_dt)
    handover = WalkerHandover(load_walker(path, raw.device), dt, raw.device)
    stop_ramp_s = float(raw.cfg.footstep_clock["walk_in"]["stop_ramp_s"])
    to_simulator = env._wrapped.step

    def step(stair_action):
        walk_in, clock = raw._g1_walk_in, getattr(raw, "_g1_rolling_clock", None)
        x = robot.data.body_pos_w[0, :, 0]
        action = handover.action(
            stair_action, _policy_observation(env._last_observations),
            raw.command_manager.get_command("base_velocity"),
            walk_in_phase=int(walk_in["phase"][0]),
            climb_in_s=float(walk_in["t_stop"][0] + stop_ramp_s + walk_in["settle"][0]) - float(raw.episode_length_buf[0]) * dt,
            climbed=clock is not None and bool(clock.climbed[0]),
            right_foot_behind=bool(x[right] < x[left]))
        raw._g1_balance_executed_action = action
        return to_simulator(action)

    env._wrapped.step = step
