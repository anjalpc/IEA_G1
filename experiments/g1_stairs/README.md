# G1 stair-climbing experiments

Experiment definitions and generated run data for the Unitree G1 EDU U7
stair-climbing work (planned-footstep method). Executable code lives in
`simulation/isaac_lab/g1_stairs/`.

The physical robot contract is `mode_machine: 5`. Policies and assets for the
mode-15 G1 must not be substituted.

## Directory layout

- `configs/`: the active experiment definitions (version-controlled).
- `reference_data/`: frozen stair-ascent reference used by the reference modules.
- `manifests/`: repository and dependency freeze records.
- `checkpoints/`: checkpoint documentation; checkpoint binaries are ignored.
- `runs/`: generated run metadata and metrics; ignored by Git.
- `logs/`: generated RSL-RL training logs and checkpoints; ignored by Git.
- `outputs/`: generated videos and replay evaluations; ignored by Git.

## Active configs

All configs inherit from `nominal_stairs_base.yaml` (robot, timing, action and
terrain contract) through `inheritance.base_config`.

| Config | Role |
|---|---|
| `footstep_bootstrap04.yaml` | First planned-footstep diagnostic on 4 cm steps |
| `footstep_flat_bootstrap.yaml` | Flat-ground planned-footstep stage |
| `footstep_flat_clock.yaml` | Flat-ground gait-clock stage |
| `footstep_stair_clock.yaml` | Start of the stair lineage (zero residual on the Unitree teacher) |
| `footstep_stair_clock_resume.yaml` | The live config. Each resumed run overwrites it; every version is in Git history and in the run's `resolved_config.yaml`. |

Configs of earlier approaches (specialist, geometry locomotion, c3 to c7,
albert, g1_stair_v*) and the pre-specialist archive were removed from the
working tree on 2026-12-21. They remain in Git history. The few that the test
suite still uses are fixtures under
`simulation/isaac_lab/g1_stairs/tests/fixtures/configs/`.

## Thesis target staircase

- Direction: positive X.
- Three steps, 0.20 m risers (demo stair 0.15 m), 0.25 m treads.
- Continuous upper platform after the third step.

## Running

Use `simctl` as the operator entry point:

```bash
S=simulation/isaac_lab/g1_stairs/scripts/simctl
$S train experiments/g1_stairs/configs/footstep_stair_clock_resume.yaml
$S status
$S runs
```

Scientific parameters belong in the committed YAML. Recorded runs capture the
resolved configuration, IEA_G1 commit and dirty state, runtime dependency
revisions, package versions and host/GPU information.
