"""Register the stair task without importing Isaac Lab before AppLauncher."""

import gymnasium as gym

from .contracts import TASK_ID

FOOTSTEP_TASK_ID = TASK_ID.removesuffix("-v0") + "-Footsteps-v0"
FLAT_FOOTSTEP_TASK_ID = TASK_ID.removesuffix("-v0") + "-Flat-Footsteps-v0"


def register() -> None:
    if TASK_ID in gym.registry:
        return
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "isaac_lab.g1_stairs.env_cfg:StairEnvCfg",
            "play_env_cfg_entry_point": "isaac_lab.g1_stairs.env_cfg:StairPlayEnvCfg",
            "rsl_rl_cfg_entry_point": (
                "isaac_lab.g1_stairs.agent_cfg:StairPPORunnerCfg"
            ),
        },
    )


def register_footsteps() -> None:
    """Register the footstep stair task (training and replays)."""
    if FOOTSTEP_TASK_ID in gym.registry:
        return
    gym.register(
        id=FOOTSTEP_TASK_ID,
        entry_point="isaac_lab.g1_stairs.footsteps.env:FootstepManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "isaac_lab.g1_stairs.env_cfg:FootstepEnvCfg",
            "play_env_cfg_entry_point": "isaac_lab.g1_stairs.env_cfg:FootstepPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "isaac_lab.g1_stairs.agent_cfg:StairPPORunnerCfg",
        },
    )


def register_flat_footsteps() -> None:
    """Register the flat footstep task (flat bootstrap stage)."""
    if FLAT_FOOTSTEP_TASK_ID in gym.registry:
        return
    gym.register(
        id=FLAT_FOOTSTEP_TASK_ID,
        entry_point="isaac_lab.g1_stairs.footsteps.env:FootstepManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "isaac_lab.g1_stairs.env_cfg:FlatFootstepEnvCfg",
            "play_env_cfg_entry_point": "isaac_lab.g1_stairs.env_cfg:FlatFootstepPlayEnvCfg",
            "rsl_rl_cfg_entry_point": "isaac_lab.g1_stairs.agent_cfg:StairPPORunnerCfg",
        },
    )


register()
register_footsteps()
register_flat_footsteps()
