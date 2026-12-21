# G1 stair climbing (planned-footstep method)

Isaac Lab task, training, replay and analysis code for the Unitree G1 EDU U7
(29 DoF, `mode_machine: 5`) climbing three 20 cm risers on 25 cm treads.

## Method

- Teacher: the frozen Unitree G1 velocity policy (ONNX), mirror-averaged.
- One learned residual policy on top of the teacher. A residual gate lets the
  teacher walk alone on flat ground; the residual fades in for the climb.
- Gait clock with contact-terminated windows and planned footsteps.
- Sequence: walk in, stop before the stairs, climb, continue on the platform.

Task ids: `Unitree-IEA-G1-29dof-Stairs-Footsteps-v0` (stairs) and
`Unitree-IEA-G1-29dof-Stairs-Flat-Footsteps-v0` (flat stages).

## Layout

| Path | Contents |
|---|---|
| `env_cfg.py`, `agent_cfg.py`, `robot_cfg.py`, `register.py` | Task, PPO and robot config; gym registration |
| `contracts.py`, `task.yaml`, `sources.yaml` | Robot and dependency contract |
| `configs/` | Experiment configs; all inherit `nominal_stairs_base.yaml` |
| `terrain/` | Stair geometry, terrain generator, per-env stair state |
| `mdp/` | Manager terms: observations, rewards, commands, events (randomisation), curriculums, walk-in |
| `footsteps/` | Gait clock, footstep targets and tread checks, runtime, per-step progress hook, env class |
| `residual/` | Teacher plus residual wrapper, actor initialisation, symmetry, action shaping |
| `training/` | Reward-stage setup, resume, version contract, training metrics |
| `replay/` | Replay config, trace writer, markers, showcase camera |
| `scripts/` | `simctl`, `train.py`, `replay.py`, `trace_report.py`, `gait_report.py`, `training_status.py` |
| `tests/` | Unit tests, named after the module they cover |

Run data (runs, logs, replays, videos) is written to `experiments/g1_stairs/`.

## Configs

| Config | Role |
|---|---|
| `footstep_bootstrap04.yaml` | First planned-footstep diagnostic on 4 cm steps |
| `footstep_flat_bootstrap.yaml` | Flat-ground planned-footstep stage |
| `footstep_flat_clock.yaml` | Flat-ground gait-clock stage |
| `footstep_stair_clock.yaml` | Start of the stair lineage (zero residual on the teacher) |
| `footstep_stair_clock_resume.yaml` | The live config. Each resumed run updates it; every version is in Git history and in the run's `resolved_config.yaml`. |

## Operator entry point

```bash
S=simulation/isaac_lab/g1_stairs/scripts/simctl
$S train simulation/isaac_lab/g1_stairs/configs/footstep_stair_clock_resume.yaml
$S status
$S traces <checkpoint> --parallel 6
$S help
```

## Tests

```bash
python3 -m pytest -q -p no:cacheprovider simulation/isaac_lab/g1_stairs/tests
```

Tests that need Isaac Lab or `onnx` run inside the `isaac-lab-fixed` container.
