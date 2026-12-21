# G1 stair-climbing run data

Generated data of the Unitree G1 stair-climbing work. Code and experiment
configs live in `simulation/isaac_lab/g1_stairs/`. Everything here except
this file and `checkpoints/README.md` is ignored by Git.

- `runs/<run_id>/`: resolved config, run manifest, console log and training metrics (CSV).
- `logs/rsl_rl/<experiment>/<run_id>/`: RSL-RL checkpoints and TensorBoard event files.
- `outputs/evaluation/<name>/<run_id>/`: replay traces and `report.txt` from `simctl traces`.
- `outputs/videos/<run_id>/`: videos from `simctl video` and `simctl showcase`.
- `checkpoints/`: local copies of key checkpoints.
