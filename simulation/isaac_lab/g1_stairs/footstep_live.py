"""Per-environment footstep runtime shared by the live footstep terms."""
from __future__ import annotations

import torch

from .footstep_runtime import FootstepRuntime
from .footstep_tensor import NOMINAL_APPROACH_STEPS
from .terrain_state import stair_cfg


def ensure_runtime(env):
    runtime = getattr(env, "_g1_footstep_runtime", None)
    count = int(stair_cfg(env).step_count)
    if runtime is None:
        runtime = FootstepRuntime(
            num_envs=env.num_envs, device=env.device,
            step_count=count,
            first_foot=torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            approach_steps=NOMINAL_APPROACH_STEPS,
        )
        env._g1_footstep_runtime = runtime
    if runtime.num_envs != env.num_envs or runtime.step_count != count:
        raise RuntimeError("footstep runtime does not match environment geometry")
    return runtime
