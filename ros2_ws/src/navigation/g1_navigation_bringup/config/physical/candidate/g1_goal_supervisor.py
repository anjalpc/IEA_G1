"""Supervise one candidate-only NavigateToPose goal. No motion forwarding."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import rclpy
from action_msgs.msg import GoalStatus
from g1_locomotion_interfaces.msg import LocomotionState
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.task import Future
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


from g1_bounded_motion import (
    LOCAL_MARKING_SCAN, MOTION_LIMITS, WALK_POLYGON, blocked_cell, lidar_input_error, marking_scan_error,
    recovery_departure_block,
)
from g1_short_goal import rejection_reason
from g1_obstacle_recovery_tree import ObstacleRecoveryTree


NAV2_ACTION = "/g1/navigation/internal_navigate_to_pose"
RAW_COMMANDS = "/g1/navigation/cmd_vel_raw"
CANDIDATE_WINDOW_SECONDS = 8.0
INPUT_AGE_SECONDS = 0.35


def clean_stop(outcome):
    if outcome.get("pre_motion_idle") is True or outcome.get("turn_only_stopped") is True:
        return True
    return (
        outcome.get("released_stopped") is True
        and outcome.get("follow_path_idle") is True
        and outcome.get("goal_status") in (
            GoalStatus.STATUS_SUCCEEDED,
            GoalStatus.STATUS_CANCELED,
            GoalStatus.STATUS_ABORTED,
        )
    )


class GoalSupervisor(Node):
    def __init__(self, physical_controller=None, motion_profile='short', obstacle_source='fused',
                 reverse_reposition=False, split_lidar_marking=False, obstacle_recovery=False,
                 obstacle_wait_seconds=None):
        if obstacle_recovery and (motion_profile != 'normal' or not split_lidar_marking):
            raise ValueError('Obstacle recovery requires normal split-LiDAR motion')
        if obstacle_wait_seconds is not None and (
                not obstacle_recovery or not math.isfinite(obstacle_wait_seconds)
                or obstacle_wait_seconds <= 0):
            raise ValueError('Obstacle wait requires obstacle recovery and a positive finite duration')
        if split_lidar_marking and (obstacle_source != 'lidar' or motion_profile not in ('short', 'normal')):
            raise ValueError('Split LiDAR motion requires a short or normal LiDAR profile')
        super().__init__("g1_goal_supervisor")
        self.inputs = {}
        self.physical_controller = physical_controller
        self.motion_profile = motion_profile
        self.obstacle_source = obstacle_source
        self.split_lidar_marking = split_lidar_marking
        self.obstacle_recovery = obstacle_recovery
        self.obstacle_tree = (
            ObstacleRecoveryTree(obstacle_wait_seconds) if obstacle_wait_seconds is not None else None
        )
        self.reverse_reposition = reverse_reposition
        self.reviewed_route = None
        self.worker = None
        self.worker_done = None
        self.cancel_file = None
        self.motion_locked = False
        self.recovering_lidar = False
        self.busy = False
        self.active_goal = None
        self.nav_goal = None
        self.cancel_reason = None
        self.cancel_sent = False
        self.deadline = 0.0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.group = ReentrantCallbackGroup()
        self.nav = ActionClient(
            self, NavigateToPose, NAV2_ACTION, callback_group=self.group
        )
        self.planner = ActionClient(
            self, ComputePathToPose, '/compute_path_to_pose', callback_group=self.group
        )
        self.server = ActionServer(
            self, NavigateToPose, "/navigate_to_pose",
            execute_callback=self.execute,
            goal_callback=self.accept_goal,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self.group,
        )
        for key, kind, topic in (
            ("arbiter", LocomotionState, "/g1/locomotion/state"),
            ("odom", Odometry, "/g1/state/odometry"),
            ("depth", String, "/g1/diagnostics/depth/status"),
        ):
            self.create_subscription(
                kind, topic, lambda msg, name=key: self.remember(name, msg),
                qos_profile_sensor_data,
            )
        if self.obstacle_source == 'lidar':
            self.create_subscription(LaserScan, '/scan', lambda msg: self.remember('scan', msg),
                                     qos_profile_sensor_data)
            self.create_subscription(OccupancyGrid, '/local_costmap/costmap',
                                     lambda msg: self.remember('costmap', msg), 1)
        if self.split_lidar_marking:
            self.create_subscription(LaserScan, LOCAL_MARKING_SCAN,
                                     lambda msg: self.remember('marking_scan', msg),
                                     qos_profile_sensor_data)
        self.create_timer(0.05, self.monitor)
        self.get_logger().info("Candidate-only goal supervisor ready for input.")

    def remember(self, key, msg):
        self.inputs[key] = (time.monotonic(), msg)

    def blocked_reason(self):
        if self.count_publishers(RAW_COMMANDS):
            return "Raw velocity publisher present"
        now = time.monotonic()
        obstacle_inputs = (('scan', .35), ('costmap', 1.25)) if self.obstacle_source == 'lidar' else (('depth', .35),)
        if self.split_lidar_marking:
            obstacle_inputs += (('marking_scan', .35),)
        for key, max_age in (('arbiter', INPUT_AGE_SECONDS), ('odom', INPUT_AGE_SECONDS), *obstacle_inputs):
            sample = self.inputs.get(key)
            if sample is None or now - sample[0] > max_age:
                return f"{key} input unavailable or stale"
        arbiter = self.inputs["arbiter"][1]
        if not (arbiter.ready and arbiter.stopped and arbiter.active_owner == 0
                and not arbiter.emergency_stop):
            return "Physical arbiter is not idle and ready"
        if self.obstacle_source == 'lidar':
            scan, grid = self.inputs['scan'][1], self.inputs['costmap'][1]
            stamp_now = self.get_clock().now()
            scan_age = (stamp_now - Time.from_msg(scan.header.stamp)).nanoseconds / 1e9
            grid_age = (stamp_now - Time.from_msg(grid.header.stamp)).nanoseconds / 1e9
            problem = lidar_input_error(scan_age, grid_age, scan, grid)
            if problem:
                return problem
            if self.split_lidar_marking:
                marking = self.inputs['marking_scan'][1]
                marking_age = (stamp_now - Time.from_msg(marking.header.stamp)).nanoseconds / 1e9
                if problem := marking_scan_error(marking_age, marking):
                    return problem
        elif self.inputs["depth"][1].data != "DIAGNOSTIC_CANDIDATE":
            return "Depth diagnostics are not healthy"
        try:
            self.tf.lookup_transform("map", "base_footprint", Time())
        except TransformException:
            return "Map localization unavailable"
        return None

    def accept_goal(self, request):
        target = request.pose.pose.position
        self.get_logger().info(
            f"RViz goal requested: frame={request.pose.header.frame_id} "
            f"x={target.x:.3f} y={target.y:.3f}"
        )
        if self.busy or self.motion_locked:
            self.get_logger().warning("Rejected: another goal is active or motion is locked.")
            return GoalResponse.REJECT
        pose = request.pose.pose
        q = pose.orientation
        values = (pose.position.x, pose.position.y, pose.position.z,
                  q.x, q.y, q.z, q.w)
        if (request.pose.header.frame_id != "map" or request.behavior_tree
                or not all(math.isfinite(v) for v in values)
                or abs(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w - 1.0) > 0.001):
            self.get_logger().warning("Rejected: expected a valid map pose and the default tree.")
            return GoalResponse.REJECT
        reason = self.blocked_reason()
        if reason or not self.nav.server_is_ready():
            self.get_logger().warning(f"Rejected: {reason or 'Nav2 unavailable'}.")
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def monitor(self):
        if self.active_goal is None:
            return
        if self.worker is not None:
            if self.active_goal.is_cancel_requested or time.monotonic() >= self.deadline:
                self.cancel_file.touch()
            if self.worker.poll() is not None and not self.worker_done.done():
                self.worker_done.set_result(self.worker.returncode)
            return
        if self.recovering_lidar:
            return
        if self.cancel_reason is None:
            if self.active_goal.is_cancel_requested:
                self.cancel_reason = "operator canceled"
            elif time.monotonic() >= self.deadline:
                self.cancel_reason = "candidate window elapsed"
            else:
                self.cancel_reason = self.blocked_reason()
        if self.cancel_reason and self.nav_goal is not None and not self.cancel_sent:
            self.cancel_sent = True
            self.get_logger().info(f"Canceling candidate goal: {self.cancel_reason}")
            self.nav_goal.cancel_goal_async()

    @staticmethod
    def yaw(q):
        return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))

    async def wait_for_recovery_planner(self, pending, goal, deadline):
        """Wait for one planner future while the robot remains stopped."""
        result = Future()

        def check():
            if result.done():
                return
            if goal.is_cancel_requested:
                result.set_result("Operator canceled during recovery planning")
            elif time.monotonic() >= deadline:
                result.set_result("Recovery planner did not respond within 3 seconds")
            elif reason := self.blocked_reason():
                result.set_result(f"Recovery planning interrupted: {reason}")
            elif pending.done():
                result.set_result(None)

        timer = self.create_timer(0.02, check)
        try:
            return await result
        finally:
            self.destroy_timer(timer)

    async def review_goal(self, request, *, start_from_current_pose=False, recovery_goal=None,
                          recovery_deadline=math.inf):
        if not self.planner.server_is_ready():
            return "Planner unavailable"
        try:
            transform = self.tf.lookup_transform("map", "base_footprint", Time())
        except TransformException:
            return "Map localization unavailable"
        age = (self.get_clock().now() - Time.from_msg(transform.header.stamp)).nanoseconds / 1e9
        if not -0.5 <= age <= INPUT_AGE_SECONDS:
            return "Map localization estimate is stale"
        start = transform.transform.translation
        goal = request.pose.pose
        plan = ComputePathToPose.Goal()
        plan.goal = request.pose
        plan.planner_id = "GridBased"
        if start_from_current_pose:
            plan.use_start = True
            plan.start.header.frame_id = "map"
            plan.start.header.stamp = transform.header.stamp
            plan.start.pose.position.x = start.x
            plan.start.pose.position.y = start.y
            plan.start.pose.position.z = start.z
            plan.start.pose.orientation = transform.transform.rotation
        sent = self.planner.send_goal_async(plan)
        if recovery_goal is not None:
            deadline = min(time.monotonic() + 3.0, recovery_deadline)
            reason = await self.wait_for_recovery_planner(sent, recovery_goal, deadline)
            if reason:
                def cancel_late_plan(future):
                    if not future.cancelled() and future.exception() is None:
                        late_handle = future.result()
                        if late_handle is not None and late_handle.accepted:
                            late_handle.cancel_goal_async()

                sent.add_done_callback(cancel_late_plan)
                return reason
        handle = await sent
        if not handle.accepted:
            return "Planner rejected the selected goal"
        pending = handle.get_result_async()
        if recovery_goal is not None:
            reason = await self.wait_for_recovery_planner(pending, recovery_goal, deadline)
            if reason:
                handle.cancel_goal_async()
                return reason
        reply = await pending
        if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.path.header.frame_id != "map":
            return "No valid map path to the selected goal"
        points = [(p.pose.position.x, p.pose.position.y) for p in reply.result.path.poses]
        start_xy = (start.x, start.y)
        goal_xy = (goal.position.x, goal.position.y)
        start_yaw = self.yaw(transform.transform.rotation)
        goal_yaw = self.yaw(goal.orientation)
        _, _, max_goal, max_path = MOTION_LIMITS[self.motion_profile]
        if self.motion_profile == 'normal':
            reason = None if points and all(
                math.isfinite(value) for point in points for value in point
            ) else "Planner returned an empty or invalid path"
        else:
            reason = rejection_reason(start_xy, start_yaw, goal_xy, goal_yaw, points,
                                      max_goal_m=max_goal, max_path_m=max_path,
                                      check_heading=self.motion_profile == 'short')
        if reason is None:
            self.reviewed_route = (start_xy, start_yaw, goal_xy, goal_yaw, points)
        return reason

    async def wait_for_lidar_recovery(self, goal, *, deadline=math.inf):
        """Wait for stable inputs after the motion worker has stopped and exited."""
        result = Future()
        started = time.monotonic()
        deadline = min(started + 3.0, deadline)
        fresh_since = None

        def check():
            nonlocal fresh_since
            if result.done():
                return
            now = time.monotonic()
            if goal.is_cancel_requested:
                result.set_result("Operator canceled during LiDAR recovery")
                return

            arbiter = self.inputs.get("arbiter")
            if arbiter is None or now - arbiter[0] > INPUT_AGE_SECONDS:
                result.set_result("Lost stop confirmation during LiDAR recovery")
                return
            state = arbiter[1]
            if not (state.ready and state.stopped and state.active_owner == 0
                    and not state.emergency_stop):
                result.set_result("Physical arbiter left stopped and unowned state")
                return
            if self.count_publishers(RAW_COMMANDS):
                result.set_result("Raw velocity publisher present during LiDAR recovery")
                return

            if now >= deadline:
                result.set_result("LiDAR inputs did not stabilize within 3 seconds")
                return

            # Require both inputs to advance after this recovery wait began.
            new_scans = all(
                key in self.inputs and self.inputs[key][0] > started
                for key in ("scan", "marking_scan")
            )
            if not new_scans or self.blocked_reason():
                fresh_since = None
                return

            if fresh_since is None:
                fresh_since = now
            elif now - fresh_since >= 0.20:
                result.set_result(None)

        timer = self.create_timer(0.02, check)
        try:
            return await result
        finally:
            self.destroy_timer(timer)

    async def review_recovery_departure(self, goal, *, check_goal_footprint=False,
                                        recovery_deadline=math.inf):
        """Check the new route against a local grid published after recovered scans."""
        if self.reviewed_route is None:
            return "No fresh route available for recovery"
        if any(key not in self.inputs for key in ("scan", "marking_scan")):
            return "Missing recovered scan inputs"

        scans = [self.inputs[key] for key in ("scan", "marking_scan")]
        after_receipt = max(received for received, _ in scans)
        after_stamp = max(Time.from_msg(msg.header.stamp).nanoseconds for _, msg in scans)
        points = self.reviewed_route[-1]
        deadline = min(time.monotonic() + 1.25, recovery_deadline)
        result = Future()

        def check():
            if result.done():
                return
            if goal.is_cancel_requested:
                result.set_result("Operator canceled during recovery route verification")
                return

            now = time.monotonic()
            arbiter = self.inputs.get("arbiter")
            if arbiter is None or now - arbiter[0] > INPUT_AGE_SECONDS:
                result.set_result("Lost stop confirmation during recovery route verification")
                return
            state = arbiter[1]
            if not (state.ready and state.stopped and state.active_owner == 0
                    and not state.emergency_stop):
                result.set_result("Physical arbiter left stopped and unowned state")
                return
            if self.count_publishers(RAW_COMMANDS):
                result.set_result("Raw velocity publisher present during recovery route verification")
                return
            if now >= deadline:
                result.set_result("No fresh local grid with matching TF for recovery route")
                return
            if self.blocked_reason():
                return

            grid_received, grid = self.inputs["costmap"]
            stamp = Time.from_msg(grid.header.stamp)
            if grid_received <= after_receipt or stamp.nanoseconds <= after_stamp:
                return

            frame = grid.header.frame_id
            try:
                base = self.tf.lookup_transform(frame, "base_footprint", stamp).transform
                map_to_grid = (
                    None if frame == "map"
                    else self.tf.lookup_transform(frame, "map", stamp).transform
                )
            except TransformException:
                return

            grid_points = points
            gx, gy = self.reviewed_route[2]
            gyaw = self.reviewed_route[3]
            if map_to_grid is not None:
                angle = self.yaw(map_to_grid.rotation)
                c, s = math.cos(angle), math.sin(angle)
                t = map_to_grid.translation
                grid_points = [(c*x - s*y + t.x, s*x + c*y + t.y) for x, y in points]
                gx, gy = c*gx - s*gy + t.x, s*gx + c*gy + t.y
                gyaw += angle

            start = (base.translation.x, base.translation.y, self.yaw(base.rotation))
            if not all(math.isfinite(value) for value in start):
                result.set_result("Invalid stopped pose in local costmap frame")
                return
            hit = recovery_departure_block(grid, start, grid_points)
            if not hit and check_goal_footprint:
                goal_hit = blocked_cell(grid, (gx, gy, gyaw), WALK_POLYGON, [(0., 0.)])
                if goal_hit and goal_hit.get("reason") != "outside local costmap":
                    result.set_result(f"Recovery goal footprint obstructed: {goal_hit}")
                    return
            result.set_result(f"Recovery route obstructed: {hit}" if hit else None)

        timer = self.create_timer(0.02, check)
        try:
            return await result
        finally:
            self.destroy_timer(timer)

    async def execute_physical(self, goal, *, retry_available=True):
        from g1_short_goal import heading_difference

        start, yaw, target, target_yaw, points = self.reviewed_route
        first = next((p for p in points[1:] if math.dist(points[0], p) > 0.12),
                     points[-1])
        heading = math.atan2(first[1] - points[0][1], first[0] - points[0][0])
        worker = Path(__file__).resolve().with_name("g1_bounded_motion.py")
        window, displacement, _, _ = MOTION_LIMITS[self.motion_profile]
        log_root = Path.cwd() / "log" / "rviz_motion"
        log_root.mkdir(parents=True, exist_ok=True)
        with nullcontext(tempfile.mkdtemp(prefix="goal-", dir=log_root)) as directory:
            folder = Path(directory)
            plan = folder / "plan.yaml"
            report = folder / "report.json"
            self.cancel_file = folder / "cancel"
            plan.write_text(json.dumps(points))
            plan.with_suffix(".json").write_text(json.dumps({
                "created_wall_s": time.time(),
                "path_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
                "execution_limit_s": window,
                "max_displacement_from_start_m": displacement,
                "start_map_xy": start,
                "goal_map_xy": target,
                "final_yaw_rad": target_yaw,
                "planner_review": {
                    "path_length_m": sum(math.dist(a, b) for a, b in zip(points, points[1:])),
                    "initial_turn_deg": heading_difference(heading, yaw),
                    "initial_turn_rad": math.atan2(
                        math.sin(heading - yaw), math.cos(heading - yaw)
                    ),
                    "final_heading_change_deg": heading_difference(target_yaw, yaw),
                },
            }))
            if goal.is_cancel_requested:
                goal.canceled()
                return NavigateToPose.Result()
            self.worker_done = Future()
            self.deadline = math.inf if window is None else time.monotonic() + window + 10.0
            self.motion_locked = True
            self.worker = subprocess.Popen([
                sys.executable, str(worker), "--controller", self.physical_controller,
                "--plan", str(plan), "--cancel-file", str(self.cancel_file),
                "--report", str(report), "--profile", self.motion_profile,
                "--obstacle-source", self.obstacle_source,
                *(["--split-lidar-marking"] if self.split_lidar_marking else []),
                *(["--obstacle-recovery"] if self.obstacle_recovery else []),
                *(["--reverse-reposition"] if self.reverse_reposition else []),
            ])
            exit_code = await self.worker_done
            outcome = json.loads(report.read_text()) if report.is_file() else {}
            arrived = exit_code == 0 and outcome.get("arrival_passed") is True
            stopped = clean_stop(outcome)
            self.motion_locked = not stopped
            retryable_abort = (
                self.motion_profile == 'normal' and retry_available and stopped
                and not goal.is_cancel_requested
                and outcome.get("navigation_requested") is True
                and outcome.get("nonzero_motion_forwarded") is False
                and GoalStatus.STATUS_ABORTED in outcome.get("planner_goal_statuses", ())
                and outcome.get("controller_goal_statuses") == []
                and outcome.get("goal_status") == GoalStatus.STATUS_ABORTED
                and outcome.get("failures") == ["NavigateToPose ended without success; status 6"]
            )
            obstacle_stop = (
                self.obstacle_recovery and outcome.get("recoverable_obstacle_hold") is True
            )
            recoverable_lidar_stop = (
                self.split_lidar_marking and self.motion_profile == 'normal'
                and retry_available and not goal.is_cancel_requested
                and (obstacle_stop or outcome.get("recoverable_lidar_timeout") is True)
                and outcome.get("navigation_requested") is True
                and outcome.get("goal_status") == GoalStatus.STATUS_CANCELED
                and outcome.get("released_stopped") is True
                and outcome.get("follow_path_idle") is True
                and len(outcome.get("failures", ())) == 1
            )
            if recoverable_lidar_stop:
                self.worker = self.worker_done = self.cancel_file = None
                self.reviewed_route = None
                self.deadline = math.inf
                cause = "obstacle hold" if obstacle_stop else "LiDAR timeout"
                self.get_logger().info(f"Stopped after {cause}. Waiting for recovery.")
                self.recovering_lidar = True
                try:
                    if obstacle_stop and self.obstacle_tree is not None:
                        reason = await self.obstacle_tree.review(self, goal)
                    else:
                        reason = await self.wait_for_lidar_recovery(goal)
                        if reason is None:
                            reason = await self.review_goal(
                                goal.request, start_from_current_pose=True, recovery_goal=goal
                            )
                        if reason is None:
                            reason = await self.review_recovery_departure(
                                goal, check_goal_footprint=obstacle_stop
                            )
                finally:
                    self.recovering_lidar = False
                if reason is None and not goal.is_cancel_requested and not self.cancel_reason:
                    reason = self.blocked_reason()
                    if reason is None:
                        self.get_logger().info("LiDAR recovered. Starting one fresh guarded attempt.")
                        return await self.execute_physical(goal, retry_available=False)
                self.get_logger().warning(
                    f"LiDAR recovery ended while stopped: {reason or self.cancel_reason or 'goal canceled'}"
                )
            if retryable_abort:
                self.worker = self.worker_done = self.cancel_file = None
                self.deadline = time.monotonic() + CANDIDATE_WINDOW_SECONDS
                self.get_logger().info("Stopped after pre-motion planner abort. Checking one fresh route.")
                reason = await self.review_goal(goal.request)
                self.monitor()
                if not reason and not self.cancel_reason:
                    return await self.execute_physical(goal, retry_available=False)
                if reason:
                    self.get_logger().warning(f"Route unavailable after Nav2 abort: {reason}")
            if arrived:
                goal.succeed()
            elif goal.is_cancel_requested and stopped:
                goal.canceled()
            else:
                goal.abort()
            if self.motion_locked:
                self.get_logger().warning(
                    "Physical mode locked: terminal actions and stopped/released were not confirmed."
                )
        return NavigateToPose.Result()

    async def execute(self, goal):
        self.active_goal = goal
        self.deadline = time.monotonic() + CANDIDATE_WINDOW_SECONDS
        try:
            self.monitor()
            if self.cancel_reason:
                if goal.is_cancel_requested:
                    goal.canceled()
                else:
                    goal.abort()
                return NavigateToPose.Result()

            reason = await self.review_goal(goal.request)
            self.monitor()
            if self.cancel_reason or reason:
                self.get_logger().warning(f"Candidate goal stopped: {self.cancel_reason or reason}.")
                if goal.is_cancel_requested:
                    goal.canceled()
                else:
                    goal.abort()
                return NavigateToPose.Result()

            self.get_logger().info("Selected goal passed route review.")
            if self.physical_controller is not None:
                return await self.execute_physical(goal)
            self.nav_goal = await self.nav.send_goal_async(
                goal.request, feedback_callback=lambda msg: goal.publish_feedback(msg.feedback)
            )
            if not self.nav_goal.accepted:
                if goal.is_cancel_requested:
                    goal.canceled()
                else:
                    goal.abort()
                self.get_logger().warning("Nav2 rejected the candidate goal.")
                return NavigateToPose.Result()
            self.get_logger().info("Candidate goal accepted by Nav2.")
            self.monitor()
            reply = await self.nav_goal.get_result_async()
            if goal.is_cancel_requested and reply.status == GoalStatus.STATUS_CANCELED:
                goal.canceled()
            elif not self.cancel_reason and reply.status == GoalStatus.STATUS_SUCCEEDED:
                goal.succeed()
            else:
                goal.abort()
            self.get_logger().info(f"Candidate goal ended: Nav2 status {reply.status}.")
            return reply.result
        finally:
            self.worker = self.worker_done = self.cancel_file = self.reviewed_route = None
            self.active_goal = self.nav_goal = self.cancel_reason = None
            self.cancel_sent = self.busy = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-controller", choices=("mppi", "dwb"))
    parser.add_argument('--motion-profile', choices=tuple(MOTION_LIMITS), default='short')
    parser.add_argument('--obstacle-source', choices=('fused', 'lidar'), default='fused')
    parser.add_argument('--reverse-reposition', action='store_true')
    parser.add_argument('--split-lidar-marking', action='store_true')
    parser.add_argument('--obstacle-recovery', action='store_true')
    parser.add_argument('--obstacle-wait-seconds', type=float)
    args = parser.parse_args()
    rclpy.init()
    node = GoalSupervisor(args.physical_controller, args.motion_profile, args.obstacle_source,
                          args.reverse_reposition, args.split_lidar_marking,
                          args.obstacle_recovery, args.obstacle_wait_seconds)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.worker is not None and node.worker.poll() is None:
            node.cancel_file.touch()
            try:
                node.worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                node.get_logger().error("Worker shutdown unconfirmed.")
        node.server.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
