"""Isaac Lab terms of the flat walker: command with gait clock, rewards,
randomisation. The rules themselves are in clock.py."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

from isaaclab.envs.mdp import UniformVelocityCommandCfg, push_by_setting_velocity
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ..g1_stairs.contracts import BODY_JOINTS
from ..g1_stairs.footsteps.sole import sole_state
from ..g1_stairs.footsteps.symmetry import TEACHER_WIDTH, mirror_teacher_obs
from ..g1_stairs.residual.initialization import load_frozen_unitree_actor
from . import clock
from .policy import symmetric_mean

LONG_AGO = 1.0e6
HISTORY = 5                      # frames the policy sees
# Largest wrong last action shown in training. At the action limit of 5 it tipped
# the robot over in 10 % of the episodes, which spoiled the 20261223 final run.
BURST_LIMIT = 1.5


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
        self.push_age_s = torch.full((n,), LONG_AGO, device=device)
        # Bursts of a wrong "last action" in the observation, see last_action.
        self.burst_steps = torch.zeros(n, dtype=torch.long, device=device)      # still to come
        self.burst_age = torch.full((n,), LONG_AGO, device=device)              # steps since the last one

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.moving[ids] = False
        self.moving_s[ids] = 0.0
        self.velocity_error.reset(ids)
        self.push_age_s[ids] = LONG_AGO
        self.burst_steps[ids] = 0
        self.burst_age[ids] = LONG_AGO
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
        self.push_age_s += self._env.step_dt
        begin = torch.rand(self.num_envs, device=self.device) < self.cfg.burst_share
        length = torch.randint(1, HISTORY + 1, (self.num_envs,), device=self.device)
        self.burst_steps = torch.where(begin, length, (self.burst_steps - 1).clamp_min(0))
        self.burst_age = torch.where(self.burst_steps > 0, 0.0, self.burst_age + 1.0)


@configclass
class WalkCommandCfg(UniformVelocityCommandCfg):
    class_type: type = WalkCommand
    shares: tuple = (0.15, 0.25, 0.08, 0.22, 0.14, 0.16)   # clock.MODES
    forward: tuple = (-0.4, 1.1)                      # m/s
    lateral: tuple = (0.3, 0.4)                       # +- m/s, start and end of the ramp
    turn: tuple = (0.2, 0.8)                          # +- rad/s, start and end of the ramp
    ramp_steps: int = 24 * 1000                       # env steps (24 per iteration)
    burst_share: float = 0.002                        # bursts begun per robot and step: one in 10 s
    scripted: bool = False                            # command test writes vel_command_b itself


def _command(env) -> WalkCommand:
    return env.command_manager.get_term("base_velocity")


def gait_clock(env) -> torch.Tensor:
    term = _command(env)
    return clock.clock_signal(term.phase, term.moving)


def last_action(env) -> torch.Tensor:
    """The policy's own last action. In training a robot now and then sees 1 to 5
    frames of random values instead. Nothing else in training shows such
    values, so whether the walk settled from them was luck
    (20261223 accurate run: 11 % did not within 3 s; the run before: 3 %)."""
    action = env.action_manager.action
    size = BURST_LIMIT * torch.rand(len(action), 1, device=action.device)
    wrong = size * (2.0 * torch.rand_like(action) - 1.0).sign()
    return torch.where(_command(env).burst_steps[:, None] > 0, wrong, action)


def push(env, env_ids, velocity_range: dict) -> None:
    """Unitree's push, remembered for the accuracy rewards."""
    push_by_setting_velocity(env, env_ids, velocity_range)
    _command(env).push_age_s[env_ids] = 0.0


def _accuracy(env, error, std: float) -> torch.Tensor:
    """Full pay in the first second after a push. Nobody walks accurately then,
    and those seconds were most of the ups and downs of this reward: they hid
    the small costs (arms, back lean) from training (20261223 accurate run)."""
    pay = torch.exp(-error.square().sum(dim=-1) / std**2)
    return torch.where(_command(env).push_age_s < 1.0, 1.0, pay)


def follow_clock(env, sensor_cfg) -> torch.Tensor:
    """0 to 2: feet that are on the ground or in the air as scheduled."""
    term = _command(env)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    return (contact == clock.scheduled_stance(term.phase, term.moving)).float().sum(dim=-1)


def track_cycle_velocity(env, std: float) -> torch.Tensor:
    """Speed error averaged over one gait cycle: drift counts, sway does not."""
    return _accuracy(env, _command(env).velocity_error.mean()[:, :2], std)


def track_cycle_turn(env, std: float) -> torch.Tensor:
    return _accuracy(env, _command(env).velocity_error.mean()[:, 2:], std)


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


def body_sway(env, asset_cfg) -> torch.Tensor:
    """Squared tilting rates of the bodies, plus the turning rate that was not
    commanded. The cycle-mean turn reward cannot see a twist with every step."""
    data = env.scene[asset_cfg.name].data
    rate = quat_apply_inverse(data.body_quat_w[:, asset_cfg.body_ids], data.body_ang_vel_w[:, asset_cfg.body_ids])
    turn = rate[..., 2] - _command(env).command[:, 2:]
    return (rate[..., :2].square().sum(dim=-1) + turn.square()).sum(dim=-1)


def body_tilt(env, asset_cfg) -> torch.Tensor:
    """Squared lean of the bodies (Unitree's flat orientation, which sees the pelvis only)."""
    quat = env.scene[asset_cfg.name].data.body_quat_w[:, asset_cfg.body_ids]
    down = torch.zeros_like(quat[..., :3])
    down[..., 2] = -1.0
    return quat_apply_inverse(quat, down)[..., :2].square().sum(dim=(-1, -2))


class differs_from_unitree(ManagerTermBase):
    """Mean squared action difference to mirror-averaged Unitree: all joints
    where Unitree walks well (steady forward walking), arms and waist always.
    Its arms stay calm in every direction; ours had no example beyond forward
    and swung out most when walking backwards and sideways."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.actor = load_frozen_unitree_actor(Path(cfg.params["onnx_path"]), env.device)
        self.upper = torch.tensor([any(part in name for part in ("waist", "shoulder", "elbow", "wrist"))
                                   for name in BODY_JOINTS], device=env.device)

    def __call__(self, env, onnx_path: str) -> torch.Tensor:
        term = _command(env)
        command = term.command
        forward = ((command[:, 0] >= 0.3) & (command[:, 1].abs() <= 0.05) & (command[:, 2].abs() <= 0.1)
                   & (term.moving_s >= 1.0))
        # obs_buf still holds what the policy saw when it chose this action.
        unitree = symmetric_mean(self.actor, env.obs_buf["policy"][:, :TEACHER_WIDTH], mirror_teacher_obs)
        difference = (env.action_manager.action - unitree).square() * (self.upper | forward[:, None])
        # A burst in the observation spoils the example too.
        return difference.mean(dim=-1) * (term.burst_age >= HISTORY)


def friction_per_robot(env, env_ids, friction_range: tuple) -> None:
    """One friction value per robot on all its shapes (as g1_stairs patch 106)."""
    view = env.scene["robot"].root_physx_view
    materials = view.get_material_properties()        # [robots, shapes, 3] on the CPU
    materials[..., :2] = torch.empty(materials.shape[0], 1, 1).uniform_(*friction_range)
    view.set_material_properties(materials, torch.arange(materials.shape[0]))
