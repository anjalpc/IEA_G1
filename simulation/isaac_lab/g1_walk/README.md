# G1 flat walking policy

Unitree's G1 velocity policy, trained further on flat ground: forward up to
1.0 m/s, sideways up to 0.3 m/s, turning up to 0.6 rad/s, without drifting off.
The stair policy (`../g1_stairs`) is separate and does not use this package.

## Method

- One network, started from Unitree's published weights. No residual, no foot
  targets, no height scan.
- Mirror-symmetric by construction, so left and right are the same skill.
- Gait clock (0.58 s cycle) as extra input: decides which foot goes first and
  is off while standing.
- Unitree's rewards, plus speed and turn accuracy averaged over one cycle.

## Layout

| Path | Contents |
|---|---|
| `clock.py` | Gait clock, command sampling, cycle average (plain torch) |
| `policy.py` | Symmetric network, critic warm-up, ONNX export |
| `mdp.py` | Isaac Lab terms: command with clock, rewards, friction |
| `env_cfg.py`, `agent_cfg.py` | Task and PPO settings |
| `scripts/train.py` | Training, new or `--resume` |
| `scripts/command_test.py` | Many fixed commands in one simulation, or `--video` |
| `scripts/command_report.py` | Pass criteria and result table |
| `tests/` | Unit tests |

Symmetry maps, the robot and the loader for Unitree's weights come from
`../g1_stairs`. Runs are written to `experiments/g1_walk/` (not in git).

## Use (inside the Isaac Lab container, from the repo root)

```bash
/workspace/isaaclab/isaaclab.sh -p simulation/isaac_lab/g1_walk/scripts/train.py --name gate --iterations 1500 --headless
/workspace/isaaclab/isaaclab.sh -p simulation/isaac_lab/g1_walk/scripts/command_test.py --checkpoint experiments/g1_walk/runs/<run>/model_1499.pt --headless
```

Deployment: `policy.onnx` takes 490 inputs, Unitree's 480 followed by five
frames of (sin, cos) of the clock, oldest first.
