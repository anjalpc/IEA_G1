# G1 stair-climbing task (planned-footstep method)

Isaac Lab task, training, replay and analysis code for the Unitree G1 EDU U7
stair-climbing policy. Experiment configs live in `experiments/g1_stairs/configs/`.

## Method

- Teacher: the frozen Unitree G1 velocity policy, mirror-averaged.
- One learned residual policy on top of the teacher, with a residual gate:
  the teacher walks alone on flat ground and the residual fades in for the climb.
- Gait clock with contact-terminated windows and planned footsteps.
- Sequence: walk in, stop before the stairs, climb, continue on the platform.

Task id: `Unitree-IEA-G1-29dof-Stairs-Footsteps-v0` (flat stages:
`Unitree-IEA-G1-29dof-Stairs-Flat-Footsteps-v0`).

Some module names (`specialist_rewards`, `reference_tracking`, `geometry_*`)
come from earlier approaches but are still imported by the active task. They
are to be renamed or removed in a separate refactor that must keep replays of
the protected checkpoints identical.

## Operator entry point

```bash
S=simulation/isaac_lab/g1_stairs/scripts/simctl
$S train experiments/g1_stairs/configs/footstep_stair_clock_resume.yaml
$S traces <checkpoint> --parallel 6
$S help
```

## Tests

Run the suite inside the Isaac container:

```bash
docker exec isaac-lab-fixed bash -lc '
cd /workspace/IEA_G1
export PYTHONPATH=/workspace/IEA_G1:${PYTHONPATH}
/workspace/isaaclab/isaaclab.sh -p -m pytest -q -p no:cacheprovider \
  simulation/isaac_lab/g1_stairs/tests
'
```

Configs that only tests use are fixtures in `tests/fixtures/configs/`.
