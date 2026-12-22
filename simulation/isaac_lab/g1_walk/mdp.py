"""Isaac Lab terms of the flat walker: command with gait clock, rewards,
randomisation. The rules themselves are in clock.py."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ..g1_stairs.footsteps.sole import sole_state
from ..g1_stairs.footsteps.symmetry import TEACHER_WIDTH, mirror_teacher_obs
from ..g1_stairs.residual.initialization import load_frozen_unitree_actor
from . import clock
from .policy import symmetric_mean


class WalkCommand(UniformVelocityCommand):
    """Velocity command plus the gait clock that belongs to it."""

    cfg: "WalkCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = self.num_envs, self.device
        self.phase = torch.zeros(n, device=device)
        self.moving = torch.zeros(n, dtype=torch.bool, device=device)
        self.moving_s = torch.zeros(n, device=device)
        self.start_right = torch.zeros(n, dtype=torch.bool, device=device)
        self.velocity_error = clock.CycleMean(n, 3, env.step_dt, device)

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.moving[ids] = False
        self.moving_s[ids] = 0.0
        self.velocity_error.reset(ids)
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        if self.cfg.scripted:
            return
        done = self._env.common_step_counter / self.cfg.ramp_steps
        self.vel_command_b[env_ids] = clock.sample_commands(
            len(env_ids), self.cfg.shares, self.cfg.forward,
            clock.ramp(*self.cfg.lateral, done), clock.ramp(*self.cfg.turn, done), self.device)

    def _update_metrics(self):
        super()._update_metrics()
        data = self.robot.data
        velocity = quat_apply_inverse(yaw_quat(data.root_quat_w), data.root_lin_vel_w)
        achieved = torch.cat((velocity[:, :2], data.root_ang_vel_w[:, 2:3]), dim=-1)
        self.velocity_error.push(self.vel_command_b - achieved)

    def _update_command(self):
        moving = clock.is_moving(self.vel_command_b)
        self.vel_command_b[~moving] = 0.0
        side = torch.rand(self.num_envs, device=self.device) < 0.5
        self.start_right = torch.where(self.moving, self.start_right, side)
        self.phase = clock.advance_phase(self.phase, moving, self.moving, self.start_right, self._env.step_dt)
        self.moving_s = torch.where(moving, self.moving_s + self._env.step_dt, torch.zeros_like(self.moving_s))
        self.moving = moving


@configclass
class WalkCommandCfg(UniformVelocityCommandCfg):
    class_type: type = WalkCommand
    shares: tuple = (0.15, 0.30, 0.25, 0.10, 0.20)   # clock.MODES
    forward: tuple = (-0.4, 1.1)                      # m/s
    lateral: tuple = (0.3, 0.4)                       # +- m/s, start and end of the ramp
    turn: tuple = (0.2, 0.8)                          # +- rad/s, start and end of the ramp
    ramp_steps: int = 24 * 1000                       # env steps (24 per iteration)
    scripted: bool = False                            # command test writes vel_command_b itself


def _command(env) -> WalkCommand:
    return env.command_manager.get_term("base_velocity")


def gait_clock(env) -> torch.Tensor:
    term = _command(env)
    return clock.clock_signal(term.phase, term.moving)


def follow_clock(env, sensor_cfg) -> torch.Tensor:
    """0 to 2: feet that are on the ground or in the air as scheduled."""
    term = _command(env)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    return (contact == clock.scheduled_stance(term.phase, term.moving)).float().sum(dim=-1)


def track_cycle_velocity(env, std: float) -> torch.Tensor:
    """Speed error averaged over one gait cycle: drift counts, sway does not."""
    error = _command(env).velocity_error.mean()[:, :2]
    return torch.exp(-error.square().sum(dim=-1) / std**2)


def track_cycle_turn(env, std: float) -> torch.Tensor:
    error = _command(env).velocity_error.mean()[:, 2]
    return torch.exp(-error.square() / std**2)


def _lowest_sole(env, asset_cfg) -> torch.Tensor:
    """[N, 2] height of the lowest point of each sole over the flat ground."""
    data = env.scene[asset_cfg.name].data
    _, bounds, _ = sole_state(*(x[:, asset_cfg.body_ids] for x in (
        data.body_pos_w, data.body_quat_w, data.body_lin_vel_w, data.body_ang_vel_w)))
    return bounds[..., 4]


def lifts_feet(env, asset_cfg) -> torch.Tensor:
    """1 minus the missing foot height, as a share of the wanted height, at
    every moment of the scheduled swing. The wanted height follows the length
    of the commanded step, and more than that pays nothing."""
    term = _command(env)
    height = clock.step_height(term.command)[:, None]
    missing = (height * clock.swing_height(term.phase, term.moving) - _lowest_sole(env, asset_cfg)).clamp_min(0.0)
    return 1.0 - (missing / height).sum(dim=-1)


def hard_landing(env, asset_cfg) -> torch.Tensor:
    """Squared downward speed of each foot, counted only close to the ground
    (a third at 1 cm, a twentieth at 3 cm)."""
    down = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, 2].clamp_max(0.0)
    near = torch.exp(-_lowest_sole(env, asset_cfg).clamp_min(0.0) / 0.01)
    return (down.square() * near).sum(dim=-1)


def body_sway(env) -> torch.Tensor:
    """Squared tilting rates, plus the turning rate that was not commanded.
    The cycle-mean turn reward cannot see a twist to and fro with every step."""
    rate = env.scene["robot"].data.root_ang_vel_b
    return rate[:, :2].square().sum(dim=-1) + (rate[:, 2] - _command(env).command[:, 2]).square()


class differs_from_unitree(ManagerTermBase):
    """Mean squared action difference to mirror-averaged Unitree, only where
    Unitree walks well: steady forward walking."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.actor = load_frozen_unitree_actor(Path(cfg.params["onnx_path"]), env.device)

    def __call__(self, env, onnx_path: str) -> torch.Tensor:
        term = _command(env)
        command = term.command
        forward = ((command[:, 0] >= 0.3) & (command[:, 1].abs() <= 0.05) & (command[:, 2].abs() <= 0.1)
                   & (term.moving_s >= 1.0))
        # obs_buf still holds what the policy saw when it chose this action.
        unitree = symmetric_mean(self.actor, env.obs_buf["policy"][:, :TEACHER_WIDTH], mirror_teacher_obs)
        return (env.action_manager.action - unitree).square().mean(dim=-1) * forward


def friction_per_robot(env, env_ids, friction_range: tuple) -> None:
    """One friction value per robot on all its shapes (as g1_stairs patch 106)."""
    view = env.scene["robot"].root_physx_view
    materials = view.get_material_properties()        # [robots, shapes, 3] on the CPU
    materials[..., :2] = torch.empty(materials.shape[0], 1, 1).uniform_(*friction_range)
    view.set_material_properties(materials, torch.arange(materials.shape[0]))
