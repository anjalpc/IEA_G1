#!/usr/bin/env python3
"""Command test of the flat walker: many fixed commands in one simulation.

Every robot stands 1 s, follows one command for 12 s, then has to stop for
3 s. Raw signals go to <run>/command_test/<model>_<world>/signals.npz and the
result table to report.txt next to it. --video films one robot through a tour
of commands instead.

--checkpoint unitree tests the starting point (mirror-averaged Unitree).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True, help="model_*.pt, or 'unitree'")
parser.add_argument("--robots", type=int, default=10, help="robots per command")
parser.add_argument("--randomised", action="store_true", help="friction, mass, pushes and sensor noise on")
parser.add_argument("--video", action="store_true")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.video
simulation_app = AppLauncher(args).app

STAND_S, COMMAND_S, STOP_S = 1.0, 12.0, 3.0
COMMANDS = [(0.0, 0.0, 0.0)]
COMMANDS += [(v, 0.0, 0.0) for v in (0.1, 0.3, 0.6, 1.0, -0.3)]
COMMANDS += [(0.0, s * v, 0.0) for v in (0.1, 0.2, 0.3) for s in (1, -1)]
COMMANDS += [(0.0, 0.0, s * w) for w in (0.1, 0.2, 0.3, 0.6) for s in (1, -1)]
COMMANDS += [(0.5, 0.0, 0.3), (0.5, 0.0, -0.3), (0.3, 0.2, 0.0), (0.3, -0.2, 0.0)]
COMMANDS += [(0.6, 0.3, 0.0), (-0.3, 0.2, 0.0), (0.4, 0.2, 0.3)]
# (seconds, command) of the video
TOUR = [(1, (0, 0, 0)), (4, (0.3, 0, 0)), (4, (0.6, 0, 0)), (4, (1.0, 0, 0)), (2, (0, 0, 0)),
        (11, (0, 0, 0.6)), (2, (0, 0, 0)), (11, (0, 0, -0.6)), (2, (0, 0, 0)), (4, (0, 0.3, 0)),
        (4, (0, -0.3, 0)), (2, (0, 0, 0)), (5, (0.5, 0, 0.3)), (5, (0.5, 0, -0.3)), (3, (0, 0, 0))]


def main() -> None:
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from simulation.isaac_lab.g1_stairs.contracts import BODY_JOINTS
    from simulation.isaac_lab.g1_stairs.residual.initialization import initialize_actor_from_unitree_onnx
    from simulation.isaac_lab.g1_walk.agent_cfg import WalkPPORunnerCfg
    from simulation.isaac_lab.g1_walk.env_cfg import FEET, UNITREE_ONNX, WalkEnvCfg, nominal
    from simulation.isaac_lab.g1_walk.policy import export_onnx, make_symmetric
    from simulation.isaac_lab.g1_walk.scripts.command_report import report

    unitree = args.checkpoint == "unitree"
    if unitree:
        out = REPO_ROOT / "experiments" / "g1_walk" / "unitree" / "command_test"
        label = "unitree"
    else:
        checkpoint = Path(args.checkpoint).resolve(strict=True)
        out, label = checkpoint.parent / "command_test", checkpoint.stem
    out = out / f"{label}_{'randomised' if args.randomised else 'nominal'}"
    out.mkdir(parents=True, exist_ok=True)

    env_cfg, agent_cfg = WalkEnvCfg(), WalkPPORunnerCfg()
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.sim.device = agent_cfg.device = args.device
    env_cfg.commands.base_velocity.scripted = True
    env_cfg.commands.base_velocity.burst_share = 0.0
    env_cfg.terminations.time_out = None
    if not args.randomised:
        nominal(env_cfg)
    if args.video:
        plan, robots = TOUR, 1
        env_cfg.viewer.origin_type, env_cfg.viewer.asset_name = "asset_root", "robot"
        env_cfg.viewer.eye, env_cfg.viewer.lookat = (2.6, -2.6, 0.9), (0.0, 0.0, 0.0)
        env_cfg.viewer.resolution = (1920, 1080)
    else:
        robots = args.robots * len(COMMANDS)
    env_cfg.scene.num_envs = robots

    env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array" if args.video else None)
    dt = env.step_dt
    if args.video:
        steps = sum(round(s / dt) for s, _ in plan)
        env = gym.wrappers.RecordVideo(env, video_folder=str(out), name_prefix=f"{label}_tour",
                                       step_trigger=lambda step: step == 0, video_length=steps - 1,
                                       disable_logger=True)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    if unitree:
        initialize_actor_from_unitree_onnx(runner, Path(UNITREE_ONNX))
    else:
        runner.load(str(checkpoint), load_optimizer=False)
    make_symmetric(runner.alg.policy)
    export_onnx(runner.alg.policy, out / "policy.onnx")
    runner.alg.policy.to(agent_cfg.device)

    base, robot = env.unwrapped, env.unwrapped.scene["robot"]
    term = base.command_manager.get_term("base_velocity")
    sensor = base.scene.sensors["contact_forces"]
    if list(robot.joint_names) != list(BODY_JOINTS):
        raise RuntimeError("joint order differs from the Unitree policy")
    feet = [robot.body_names.index(name) for name in FEET]
    torso = robot.body_names.index("torso_link")
    soles = [sensor.body_names.index(name) for name in FEET]
    device = base.device

    if args.video:
        script = torch.cat([torch.tensor(c, dtype=torch.float32).expand(round(s / dt), 1, 3) for s, c in plan])
    else:
        target = torch.tensor(COMMANDS, dtype=torch.float32).repeat_interleave(args.robots, dim=0)
        script = torch.cat([torch.zeros(round(STAND_S / dt), robots, 3),
                            target.expand(round(COMMAND_S / dt), -1, -1),
                            torch.zeros(round(STOP_S / dt), robots, 3)])
    script = script.to(device)

    signals: dict[str, list] = {}
    with torch.inference_mode():
        obs = env.get_observations().to(device)
        for command in script:
            term.vel_command_b[:] = command
            obs, _, dones, _ = env.step(runner.alg.policy.act_inference(obs))
            obs = obs.to(device)
            data = robot.data
            for key, value in {
                "command": command, "root_pos": data.root_pos_w, "root_quat": data.root_quat_w,
                "root_vel": data.root_lin_vel_w, "root_rate": data.root_ang_vel_w,
                "torso_quat": data.body_quat_w[:, torso], "torso_rate": data.body_ang_vel_w[:, torso],
                "phase": term.phase, "joint_pos": data.joint_pos, "joint_vel": data.joint_vel,
                "torque": data.applied_torque, "action": base.action_manager.action,
                "foot_pos": data.body_pos_w[:, feet], "foot_vel": data.body_lin_vel_w[:, feet],
                "foot_quat": data.body_quat_w[:, feet], "foot_force": sensor.data.net_forces_w[:, soles],
                "fell": dones.bool(),
            }.items():
                signals.setdefault(key, []).append(value.detach().cpu().numpy().copy())
    arrays = {key: np.stack(value) for key, value in signals.items()}
    arrays = {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in arrays.items()}
    arrays["dt"] = np.float32(dt)
    if args.video:
        print(f"[INFO] Video: {out}", flush=True)
    else:
        arrays["stand_s"], arrays["command_s"] = np.float32(STAND_S), np.float32(COMMAND_S)
        arrays["randomised"] = np.bool_(args.randomised)
        np.savez_compressed(out / "signals.npz", **arrays)
        text = report(arrays)
        (out / "report.txt").write_text(text + "\n", encoding="utf-8")
        print(text, flush=True)
        print(f"[INFO] COMMAND TEST FINISHED: {out}", flush=True)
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
