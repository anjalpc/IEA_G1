"""The walker's network: mirror symmetry, start from Unitree, export.

Input (490): Unitree's 480 proprioceptive channels in their own order, then
five frames of the gait clock (sin, cos). The action mean is

    a(s) = (f(s) + M f(M s)) / 2

so a left turn is the exact mirror image of a right turn. With the clock
columns at zero this is the mirror-averaged Unitree policy, which is where
training starts. The clock tells the network which foot goes first, which a
mirror-symmetric policy cannot decide from a symmetric stance.
"""
from __future__ import annotations

import copy

import torch

from ..g1_stairs.footsteps.symmetry import (
    JOINT_PERMUTATION, TEACHER_WIDTH, mirror_actions, mirror_teacher_obs,
)

CLOCK_WIDTH = 5 * 2
# Smallest exploration noise. All three runs that fell below 0.075 lost reward from
# there on (20261223 accurate, final, final2); the runs above 0.08 kept theirs.
MIN_STD = 0.1
POLICY_WIDTH = TEACHER_WIDTH + CLOCK_WIDTH
# Actions are limited to +-5 (1.25 rad from the default pose) in training, in
# the command test and in the exported file. The policy sees its own last action,
# so an output without a limit can feed itself; normal walking stays below 4.5.
ACTION_LIMIT = 5.0


def mirror_obs(obs):
    if obs.shape[-1] != POLICY_WIDTH:
        raise ValueError(f"expected {POLICY_WIDTH} observations, got {obs.shape[-1]}")
    return torch.cat((mirror_teacher_obs(obs[..., :TEACHER_WIDTH]), -obs[..., TEACHER_WIDTH:]), dim=-1)


def symmetric_mean(net, obs, mirror):
    out, out_mirrored = net(torch.cat((obs, mirror(obs)), dim=0)).chunk(2, dim=0)
    return 0.5 * (out + mirror_actions(out_mirrored))


def make_symmetric(policy) -> None:
    """Replace ``policy.actor.forward`` by the symmetric mean (weights and
    checkpoint layout unchanged). Needed after building any policy."""
    actor = policy.actor
    forward = actor.forward
    actor.forward = lambda obs: symmetric_mean(forward, obs, mirror_obs)


class CriticWarmUp:
    """Train only the critic for the first ``iterations`` updates.

    Unitree ships no critic, and a random one would push the good walk around.
    PPO's update is wrapped; the exploration noise is kept equal left and
    right after every update.
    """

    def __init__(self, alg, iterations: int, critic_lr=1.0e-3, actor_lr=1.0e-4, min_std=MIN_STD):
        self.alg, self.left, self.actor_lr, self.min_std = alg, iterations, actor_lr, min_std
        self.schedule = alg.schedule
        self.update_ppo = alg.update
        alg.update = self.update
        if iterations > 0:
            self._train_actor(False)
            alg.schedule = "fixed"
            self._set_lr(critic_lr)

    def _train_actor(self, on: bool):
        for parameter in (*self.alg.policy.actor.parameters(), self.alg.policy.std):
            parameter.requires_grad_(on)

    def _set_lr(self, lr):
        self.alg.learning_rate = lr
        for group in self.alg.optimizer.param_groups:
            group["lr"] = lr

    def update(self):
        losses = self.update_ppo()
        if self.left > 0:
            self.left -= 1
            if self.left == 0:
                self._train_actor(True)
                self.alg.schedule = self.schedule
                self._set_lr(self.actor_lr)
                print("[INFO] Critic warm-up finished, the walk is now trained too", flush=True)
        else:
            with torch.no_grad():
                std = self.alg.policy.std
                std.copy_((0.5 * (std + std[list(JOINT_PERMUTATION)])).clamp_min(self.min_std))
        return losses


class ExportedPolicy(torch.nn.Module):
    """One file for deployment: 490 observations to 29 symmetric actions."""

    def __init__(self, actor):
        super().__init__()
        self.net = torch.nn.Sequential(*[copy.deepcopy(module) for module in actor]).cpu()

    def forward(self, obs):
        return symmetric_mean(self.net, obs, mirror_obs).clamp(-ACTION_LIMIT, ACTION_LIMIT)


def export_onnx(policy, path) -> None:
    torch.onnx.export(ExportedPolicy(policy.actor).eval(), torch.zeros(1, POLICY_WIDTH), str(path),
                      input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False)
