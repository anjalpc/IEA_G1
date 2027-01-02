
"""Read-only state sampling after reward computation and before reset."""
import json
from pathlib import Path


class TraceWriter:
    def __init__(self, env, outputs):
        """outputs: one directory, or one per robot (env index order)."""
        from simulation.isaac_lab.g1_stairs.contracts import (
            G1_SOLE_SPHERE_CENTRES_M,
            G1_SOLE_SPHERE_RADIUS_M,
        )
        from simulation.isaac_lab.g1_stairs.terrain.state import stair_cfg, riser_height_per_env
        from simulation.isaac_lab.g1_stairs.footsteps.sole import sole_state
        self.sole_state = sole_state
        self.env = env
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        self.manager = env.reward_manager
        self.original_compute = self.manager.compute
        self.feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.foot_ids = [self.robot.body_names.index(n) for n in self.feet]
        self.knees = ["left_knee_link", "right_knee_link"]
        self.knee_ids = [self.robot.body_names.index(n) for n in self.knees]
        cfg = stair_cfg(env)
        metadata = {
            "schema_version": 1,
            "sampling": "after reward computation, before automatic reset",
            "step_dt_s": float(env.step_dt),
            "physics_dt_s": float(env.physics_dt),
            "quaternion_order": "wxyz",
            "positions": "world coordinates; subtract env_origin_w for course coordinates",
            "foot_names": self.feet,
            "knee_names": self.knees,
            "joint_names": list(self.robot.joint_names),
            "default_joint_pos_rad": self.values(self.robot.data.default_joint_pos[0]),
            "diagnostic_schema_version": 2,
            "sole_geometry_semantics": "collision-sphere envelope, not measured contact-patch area",
            "contact_body_names": list(self.sensor.body_names),
            "reward_names": list(self.manager.active_terms),
            "sole_sphere_centres_body_m": G1_SOLE_SPHERE_CENTRES_M,
            "sole_sphere_radius_m": G1_SOLE_SPHERE_RADIUS_M,
            "first_riser_x_local_m": float(cfg.start_clearance),
            "tread_depth_m": float(cfg.tread_depth),
            "step_count": int(cfg.step_count),
            "reward_contributions": "weighted term values multiplied by step_dt",
        }
        outputs = [Path(outputs)] if isinstance(outputs, (str, Path)) else [Path(o) for o in outputs]
        heights = riser_height_per_env(env)
        self.streams = []
        for i, output in enumerate(outputs):
            entry = dict(metadata, env_index=i, riser_height_m=float(heights[i].item()))
            with (output / "trace_metadata.json").open("x") as stream:
                json.dump(entry, stream, indent=2)
            self.streams.append((output / "trace.jsonl").open("x", buffering=1))
        self.capture(None)
        self.manager.compute = self.compute

    @staticmethod
    def values(tensor):
        return tensor.detach().cpu().tolist()

    def capture(self, reward):
        for i, stream in enumerate(self.streams):
            stream.write(json.dumps(self.row(reward, i), allow_nan=False) + "\n")

    def row(self, reward, i):
        """One trace row for robot (env) i."""
        env = self.env
        data = self.robot.data
        row = {
            "sample": "initial" if reward is None else "post_physics_pre_reset",
            "global_step": int(env.common_step_counter),
            "episode_step": int(env.episode_length_buf[i].item()),
            "episode_time_s": float(env.episode_length_buf[i].item() * env.step_dt),
            "env_origin_w": self.values(env.scene.env_origins[i]),
            "root_pos_w": self.values(data.root_pos_w[i]),
            "root_quat_w": self.values(data.root_quat_w[i]),
            "root_lin_vel_w": self.values(data.root_lin_vel_w[i]),
            "root_ang_vel_w": self.values(data.root_ang_vel_w[i]),
            "command_base_velocity": self.values(
                env.command_manager.get_command("base_velocity")[i]
            ),
            "foot_pos_w": self.values(data.body_pos_w[i, self.foot_ids]),
            "foot_quat_w": self.values(data.body_quat_w[i, self.foot_ids]),
            "foot_lin_vel_w": self.values(data.body_lin_vel_w[i, self.foot_ids]),
            "foot_ang_vel_w": self.values(data.body_ang_vel_w[i, self.foot_ids]),
            "knee_pos_w": self.values(data.body_pos_w[i, self.knee_ids]),
            "knee_lin_vel_w": self.values(data.body_lin_vel_w[i, self.knee_ids]),
            "contact_net_forces_w": self.values(self.sensor.data.net_forces_w[i]),
            "joint_pos_rad": self.values(data.joint_pos[i]),
            "joint_vel_rad_s": self.values(data.joint_vel[i]),
            "applied_torque_nm": self.values(data.applied_torque[i]),
            "joint_pos_target_rad": self.values(data.joint_pos_target[i]),
            "action": self.values(env.action_manager.action[i]),
        }
        centre, bounds, surface_velocity = self.sole_state(
            data.body_pos_w[:, self.foot_ids] - env.scene.env_origins[:, None],
            data.body_quat_w[:, self.foot_ids],
            data.body_lin_vel_w[:, self.foot_ids],
            data.body_ang_vel_w[:, self.foot_ids],
        )
        row["motion_geometry"] = {
            "sole_centre_local": self.values(centre[i]),
            "sole_bounds_local": self.values(bounds[i]),
            "surface_velocity_w": self.values(surface_velocity[i]),
            "surface_speed_mps": self.values(surface_velocity.norm(dim=-1).amax(-1)[i]),
            "surface_slip_mps": self.values(surface_velocity[..., :2].norm(dim=-1).amax(-1)[i]),
        }
        row["knee_ang_vel_w"] = self.values(data.body_ang_vel_w[i, self.knee_ids])
        row["knee_quat_w"] = self.values(data.body_quat_w[i, self.knee_ids])
        history = getattr(self.sensor.data, "net_forces_w_history", None)
        if history is not None:
            row["contact_force_history_w"] = self.values(history[i])
        if reward is not None:
            row.update({
                "terminated": bool(env.termination_manager.terminated[i].item()),
                "time_out": bool(env.termination_manager.time_outs[i].item()),
                "reward_total": float(reward[i].item()),
                "reward_contributions": self.values(
                    self.manager._step_reward[i] * env.step_dt
                ),
            })
        # Kept for trace-format compatibility: the footstep tasks have no
        # finish-dwell tracker, so this is always null.
        row["finish_dwell_s"] = None

        coordinator = getattr(env, "_g1_footstep_coordinator", None)
        if coordinator is not None:
            from simulation.isaac_lab.g1_stairs.footsteps.isaac import course_tensors
            from simulation.isaac_lab.g1_stairs.footsteps.targets import NOMINAL_FOOT_SEPARATION_M

            runtime = coordinator.runtime
            flat = bool(getattr(env.cfg, "flat_ground_footsteps", False))
            course = course_tensors(
                env,
                foot_separation_m=NOMINAL_FOOT_SEPARATION_M,
                flat_ground=flat,
            )
            targets, feet, valid = runtime.targets(**course, flat_ground=flat)

            advanced = getattr(env, "_g1_footstep_last_advanced", None)

            row["planned_footsteps"] = {
                "target_index": int(runtime.target_index[i].item()),
                "assigned_foot_index": int(feet[i, 0].item()),
                "target_xyz": self.values(targets[i, 0, :3]),
                "target_valid": bool(valid[i, 0].item()),
                "first_foot_index": int(runtime.first_foot[i].item()),
                "completed": int(runtime.completed[i].item()),
                "attempted": int(runtime.attempted[i].item()),
                "advanced_this_step": (
                    bool(advanced[i].item())
                    if advanced is not None else None
                ),
            }


        rolling = getattr(env, "_g1_rolling_clock", None)
        if rolling is not None:
            from simulation.isaac_lab.g1_stairs.footsteps.clock import clock_schedule

            swing, assigned = clock_schedule(rolling.phase)
            rows = getattr(env, "_g1_rolling_rows", None)
            row["footstep_rolling_clock"] = {
                "rolling_row": (bool(rows[i].item()) if rows is not None else None),
                "phase": float(rolling.phase[i].item()),
                "period_s": float(rolling.period_s[i].item()),
                "period_scale": float(rolling.period_scale[i].item()),
                "walking": bool(rolling.active[i].item()),
                "scheduled_swing_lr": self.values(swing[i]),
                "assigned_foot": int(assigned[i].item()),
                "window": int(rolling.window[i].item()),
                "acquired": bool(rolling.acquired[i].item()),
                "target_xyz": self.values(rolling.targets[i, 0, :3]),
                "next_target_xyz": self.values(rolling.targets[i, 1, :3]),
                "cycle_yaw_error_radps": float(rolling.cycle_yaw_error[i].item()),
                "on_stair_plan": bool(rolling.on_plan[i].item()),
                "stairs_climbed": bool(rolling.climbed[i].item()),
                "swing_landed_lr": self.values(rolling.landed[i]),
                # Patch 57: clean-climb events so far this episode, as the
                # training curriculum sees them (mdp.curriculums.VIOLATIONS order).
                "clean_violations": self.values(rolling.violations[i]),
            }

        coordinator = getattr(env, "_g1_footstep_coordinator", None)
        if coordinator is not None:
            from simulation.isaac_lab.g1_stairs.footsteps.isaac import course_tensors
            from simulation.isaac_lab.g1_stairs.footsteps.targets import NOMINAL_FOOT_SEPARATION_M

            flat = bool(getattr(env.cfg, "flat_ground_footsteps", False))
            course = course_tensors(
                env,
                foot_separation_m=NOMINAL_FOOT_SEPARATION_M,
                flat_ground=flat,
            )
            targets, feet, valid = coordinator.runtime.targets(**course, flat_ground=flat)

            phase, swing, stance = coordinator.clock.features(
                target_foot=feet[:, 0],
                valid=valid[:, 0],
            )

            sensor_ids = [
                self.sensor.body_names.index(name)
                for name in self.feet
            ]

            force_z = self.sensor.data.net_forces_w[
                i, sensor_ids, 2
            ]

            def cached(name):
                tensor = getattr(env, name, None)
                return (
                    float(tensor[i].item())
                    if tensor is not None else None
                )

            row["footstep_clock_audit"] = {
                "elapsed_s": float(
                    coordinator.clock.elapsed_s[i].item()
                ),
                "period_s": coordinator.clock.step_period_s,
                "sin_cos": self.values(phase[i]),
                "scheduled_swing_lr": self.values(swing[i]),
                "scheduled_stance_lr": self.values(stance[i]),
                "assigned_target_foot": int(feet[i, 0].item()),
                "target_index": int(
                    coordinator.runtime.target_index[i].item()
                ),
                "target_xyz": self.values(targets[i, 0, :3]),
                "target_valid": bool(valid[i, 0].item()),
                "vertical_force_lr_n": self.values(force_z),
                "supported_lr_30n": self.values(force_z >= 30.0),
                "foot_speed_lr_mps": self.values(
                    data.body_lin_vel_w[i, self.foot_ids].norm(dim=-1)
                ),
                "cached_stance_reward": cached(
                    "_g1_footstep_stance_support"
                ),
                "cached_swing_reward": cached(
                    "_g1_footstep_directed_swing"
                ),
                "cached_swing_clearance": cached(
                    "_g1_footstep_swing_clearance"
                ),
                "cached_off_beat_steps": cached(
                    "_g1_footstep_off_beat"
                ),
                "cached_landing_impact": cached(
                    "_g1_footstep_landing_impact"
                ),
                "cached_stance_knee_bend": cached(
                    "_g1_footstep_stance_knee_bend"
                ),
                "cached_level_pitch": cached(
                    "_g1_footstep_level_pitch"
                ),
                "cached_level_foot_yaw": cached(
                    "_g1_footstep_level_foot_yaw"
                ),
                "cached_torso_roll": cached("_g1_footstep_torso_roll"),
                "cached_edge_clearance": cached("_g1_footstep_edge_clearance"),
                "cached_swing_sideways": cached("_g1_footstep_swing_sideways"),
                "cached_shin_clearance": cached("_g1_footstep_shin_clearance"),
                "acquisition_paid": (
                    bool(env._g1_footstep_acquisition_paid[i].item())
                    if hasattr(env, "_g1_footstep_acquisition_paid")
                    else None
                ),
                "qualified_acquisition": (
                    bool(env._g1_footstep_last_advanced[i].item())
                    if hasattr(env, "_g1_footstep_last_advanced")
                    else None
                ),
            }

        landing = getattr(env, "_g1_footstep_landing_audit", None)
        if landing is not None and reward is not None:
            row["footstep_landing_audit"] = {
                key: self.values(value[i])
                for key, value in landing.items()
            }

        return row

    def compute(self, dt):
        reward = self.original_compute(dt=dt)
        self.capture(reward)
        return reward

    def close(self):
        self.manager.compute = self.original_compute
        for stream in self.streams:
            stream.close()
