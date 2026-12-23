#!/usr/bin/env python3
"""Train the flat walker. Run inside the Isaac Lab container from the repo root.

A new run starts from Unitree's policy; --resume continues a model_*.pt with
its optimiser, iteration count and command ranges.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--name", required=True, help="run name, prefixed with the date")
parser.add_argument("--iterations", type=int, required=True, help="iterations of this launch")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--critic_warm_up", type=int, default=100, help="critic-only iterations of a new run")
parser.add_argument("--noise", type=float, default=0.2, help="exploration at the start of this launch")
parser.add_argument("--resume", type=Path, help="model_*.pt to continue")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app


def main() -> None:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from simulation.isaac_lab.g1_stairs.residual.initialization import initialize_actor_from_unitree_onnx
    from simulation.isaac_lab.g1_walk.agent_cfg import WalkPPORunnerCfg
    from simulation.isaac_lab.g1_walk.env_cfg import UNITREE_ONNX, WalkEnvCfg
    from simulation.isaac_lab.g1_walk.policy import CriticWarmUp, export_onnx, make_symmetric

    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(args.resume)
    env_cfg, agent_cfg = WalkEnvCfg(), WalkPPORunnerCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.sim.device = agent_cfg.device = args.device
    agent_cfg.max_iterations = args.iterations
    agent_cfg.policy.init_noise_std = args.noise

    run = f"{datetime.now():%Y%m%d_%H%M%S}_{args.name}"
    log_dir = REPO_ROOT / "experiments" / "g1_walk" / "runs" / run
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)

    start = args.resume or Path(UNITREE_ONNX)
    if args.resume:
        runner.load(str(args.resume))
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        # The turn and sideways ranges go on where they were; until 20261223 every
        # launch began them again at 0.2 rad/s and 0.3 m/s.
        env.unwrapped.common_step_counter = runner.current_learning_iteration * agent_cfg.num_steps_per_env
        # Fresh exploration for a new goal; it shrinks again during training.
        runner.alg.policy.std.data.fill_(agent_cfg.policy.init_noise_std)
        runner.alg.optimizer.state.pop(runner.alg.policy.std, None)
    else:
        initialize_actor_from_unitree_onnx(runner, start)
    make_symmetric(runner.alg.policy)
    CriticWarmUp(runner.alg, 0 if args.resume else args.critic_warm_up)

    def git(*command: str) -> str:
        if shutil.which("git") is None:
            return "git not available in the container"
        return subprocess.run(["git", "-c", f"safe.directory={REPO_ROOT}", "-C", str(REPO_ROOT), *command],
                              capture_output=True, text=True).stdout.strip()

    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    dump_yaml(str(log_dir / "params" / "env.yaml"), env_cfg)
    dump_yaml(str(log_dir / "params" / "agent.yaml"), agent_cfg)
    dump_yaml(str(log_dir / "params" / "run.yaml"), {
        "commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--porcelain"),
        "start": str(start), "start_sha256": hashlib.sha256(start.read_bytes()).hexdigest(),
        "start_iteration": runner.current_learning_iteration, "iterations": args.iterations,
        "num_envs": args.num_envs, "seed": args.seed,
        "critic_warm_up": 0 if args.resume else args.critic_warm_up})
    print(f"[INFO] Run folder: {log_dir}", flush=True)

    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    export_onnx(runner.alg.policy, log_dir / "policy.onnx")
    print(f"[INFO] TRAINING FINISHED: {log_dir}", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        simulation_app.close()
