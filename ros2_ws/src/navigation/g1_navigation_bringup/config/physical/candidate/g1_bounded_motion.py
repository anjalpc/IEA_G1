"""Opt-in, eight-second physical NavigateToPose trial with bounded forwarding."""
import argparse
import json
import hashlib
import math
from pathlib import Path
import time

from g1_navigation_speed_limits import FORWARD, HARD_FORWARD, HARD_YAW, YAW


WINDOW_SECONDS=8.0
MAX_DISPLACEMENT_M=.7

# Window (s), displacement (m), goal distance (m), planned length (m).
MOTION_LIMITS = {'short': (8.0, 0.7, 0.6, 0.8),
                 'route': (25.0, 2.5, 2.0, 2.5),
                 'normal': (None, None, None, None)}

def bounded_velocity(values, now, opened, window=WINDOW_SECONDS):
    """Return capped planar velocity only inside the eight-second window."""
    if opened is None or now < opened or (window is not None and now-opened >= window):
        return None
    if len(values)!=6 or not all(math.isfinite(v) for v in values):
        raise ValueError('Nonfinite or malformed controller command')
    x,y,z,rx,ry,w=values
    if (any(abs(v)>1e-8 for v in (y,z,rx,ry)) or x < -1e-8
            or x > FORWARD+1e-8 or abs(w) > YAW+1e-8):
        raise ValueError('Controller command exceeds physical trial limits')
    return max(0.,min(FORWARD,x)),max(-YAW,min(YAW,w))


def raw_subscribers_valid(endpoints):
    adapter=('/', 'g1_navigation_command_adapter')
    recorder=('/', 'rosbag2_recorder')
    return endpoints.count(adapter)==1 and all(
        endpoint in (adapter, recorder) for endpoint in endpoints)


class OdometryFreshnessWindow:
    """Never accept age >350 ms; defer for <=60 ms awaiting a fresh sample."""
    def __init__(self):
        self.wait_started = None
        self.deferred_checks = 0

    def ready(self, source_age, now):
        if not math.isfinite(source_age) or source_age < -.05:
            raise RuntimeError('Odometry timestamp invalid/future')
        if source_age <= .35:
            self.wait_started = None
            return True
        if self.wait_started is None:
            self.wait_started = now
        if now - self.wait_started > .06:
            raise RuntimeError('No fresh odometry within 60 ms wait; forwarding stopped')
        self.deferred_checks += 1
        return False


def validate_plan_file(path, now=None, profile='short'):
    window, max_displacement, max_goal, max_path = MOTION_LIMITS[profile]
    metadata=json.loads(path.with_suffix('.json').read_text())
    now=time.time() if now is None else now
    age=now-metadata['created_wall_s']
    if not 0<=age<=30:
        raise RuntimeError('Goal plan older than 30 seconds or clock moved backward; replan')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['path_sha256']:
        raise RuntimeError('Goal plan does not match reviewed metadata')
    if metadata['execution_limit_s']!=window or metadata['max_displacement_from_start_m']!=max_displacement:
        raise RuntimeError('Plan does not match arrival trial limits')
    if profile == 'normal':
        return metadata
    if (math.dist(metadata['start_map_xy'],metadata['goal_map_xy'])>max_goal
            or not .35<=metadata['planner_review']['path_length_m']<=max_path
            or (profile == 'short' and (
                abs(metadata['planner_review']['initial_turn_deg']) > 30
                or abs(metadata['planner_review']['final_heading_change_deg']) > 15))):
        raise RuntimeError('Plan geometry exceeds short arrival trial scope')
    return metadata

def check_displacement(position, reference, limit=MAX_DISPLACEMENT_M):
    if not all(math.isfinite(v) for v in (*position,*reference)):
        raise RuntimeError('Odometry position nonfinite')
    distance=math.dist(position,reference)
    if limit is not None and distance>limit:
        raise RuntimeError(f'Navigation displacement exceeded {limit:.2f} m')
    return distance


def populate_navigation_goal(goal, metadata, stamp, behavior_tree):
    xy=metadata['goal_map_xy'];angle=metadata['final_yaw_rad']
    if len(xy)!=2 or not all(math.isfinite(v) for v in (*xy,angle)):
        raise ValueError('Reviewed goal position/heading invalid')
    goal.pose.header.frame_id='map';goal.pose.header.stamp=stamp
    goal.pose.pose.position.x,goal.pose.pose.position.y=xy
    goal.pose.pose.orientation.z=math.sin(angle/2)
    goal.pose.pose.orientation.w=math.cos(angle/2)
    goal.behavior_tree=behavior_tree
    return goal


def lidar_input_error(scan_age, grid_age, scan, grid):
    if not -.05 <= scan_age <= .35:
        return 'LiDAR scan timestamp stale or invalid'
    if not -.05 <= grid_age <= 1.25:
        return 'Local costmap timestamp stale or invalid'
    if scan.header.frame_id != 'base_footprint' or not any(
            math.isfinite(v) and scan.range_min <= v <= scan.range_max for v in scan.ranges):
        return 'LiDAR scan has no usable returns in base_footprint'
    if not grid.header.frame_id or not grid.data:
        return 'Local costmap is empty or has no frame'
    return None


LOCAL_MARKING_SCAN = '/g1/diagnostics/navigation/local_marking_scan'


def marking_scan_error(scan_age, scan):
    if not -.05 <= scan_age <= .35:
        return 'Local marking scan timestamp stale or invalid'
    if (scan.header.frame_id != 'base_footprint' or not scan.ranges
            or not math.isfinite(scan.range_min) or not math.isfinite(scan.range_max)
            or not 0 <= scan.range_min < scan.range_max
            or not math.isfinite(scan.angle_increment) or scan.angle_increment <= 0
            or not all(v == math.inf or scan.range_min <= v <= scan.range_max for v in scan.ranges)):
        return 'Local marking scan is malformed or not in base_footprint'
    return None


# Padded walking footprint and an outer estimate of the recorded left Spin sweep.
WALK_POLYGON = (
    (-.18, -.17), (-.11, -.33), (.21, -.33), (.29, -.23),
    (.29, .21), (.21, .33), (-.12, .33), (-.18, .17),
)
LEFT_TURN_POLYGON = (
    (-.19, -.14), (-.09, -.29), (.14, -.32), (.29, -.25),
    (.43, -.11), (.50, .12), (.48, .34), (.37, .49),
    (.22, .65), (.02, .66), (-.19, .30),
)
BACKUP_DISTANCE = .15


def projected_yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def blocked_cell(grid, pose, polygon, offsets):
    x, y, yaw = pose
    origin = grid.info.origin
    c, s = math.cos(yaw), math.sin(yaw)
    grid_yaw = projected_yaw(origin.orientation)
    gc, gs = math.cos(grid_yaw), math.sin(grid_yaw)
    resolution = grid.info.resolution
    width, height = grid.info.width, grid.info.height
    if resolution <= 0 or len(grid.data) != width * height:
        raise RuntimeError('Invalid local costmap geometry')
    # Cover cells touched by the polygon, including between backup samples.
    margin = math.sqrt(.5) * resolution + .01
    for dx, dy in offsets:
        vertices = []
        for px, py in polygon:
            wx = x + c * (px + dx) - s * (py + dy) - origin.position.x
            wy = y + s * (px + dx) + c * (py + dy) - origin.position.y
            vertices.append((gc * wx + gs * wy, -gs * wx + gc * wy))
        x0 = math.floor((min(p[0] for p in vertices) - margin) / resolution)
        x1 = math.floor((max(p[0] for p in vertices) + margin) / resolution)
        y0 = math.floor((min(p[1] for p in vertices) - margin) / resolution)
        y1 = math.floor((max(p[1] for p in vertices) + margin) / resolution)
        if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
            return {'reason': 'outside local costmap'}
        edges = [
            (a[0], a[1], b[0]-a[0], b[1]-a[1], margin * math.dist(a, b))
            for a, b in zip(vertices, vertices[1:] + vertices[:1])
        ]
        for row in range(y0, y1 + 1):
            cy = (row + .5) * resolution
            for col in range(x0, x1 + 1):
                cost = grid.data[row * width + col]
                if 0 <= cost < 100:
                    continue
                cx = (col + .5) * resolution
                if all(ex * (cy-ay) - ey * (cx-ax) >= -pad
                       for ax, ay, ex, ey, pad in edges):
                    return {'cell': [col, row], 'cost': int(cost)}
    return None


def departure_lookahead_angle(points, initial_turn):
    start = points[0]
    near = next((p for p in points[1:] if math.dist(start, p) > .12), None)
    far = next((p for p in points[1:] if math.dist(start, p) >= .35), None)
    if near is None or far is None:
        return None
    near_heading = math.atan2(near[1] - start[1], near[0] - start[0])
    far_heading = math.atan2(far[1] - start[1], far[0] - start[0])
    return math.remainder(initial_turn + far_heading - near_heading, math.tau)



def recovery_departure_block(grid, start_pose, path_points):
    """Check the stopped footprint and the first 0.50 m of the new route."""
    x, y, yaw = start_pose
    hit = blocked_cell(grid, start_pose, WALK_POLYGON, [(0., 0.)])
    if hit is not None:
        return {'path_distance_m': 0., 'obstruction': hit}

    remaining = .50
    for end_x, end_y in path_points:
        dx, dy = end_x - x, end_y - y
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue

        heading = math.atan2(dy, dx)
        turn = math.remainder(heading - yaw, math.tau)
        turn_steps = max(1, math.ceil(abs(turn) / math.radians(5)))
        for i in range(1, turn_steps + 1):
            pose = (x, y, yaw + turn * i / turn_steps)
            hit = blocked_cell(grid, pose, WALK_POLYGON, [(0., 0.)])
            if hit is not None:
                return {'path_distance_m': .50 - remaining, 'obstruction': hit}

        distance = min(length, remaining)
        steps = max(1, math.ceil(distance / .02))
        for i in range(1, steps + 1):
            step = distance * i / steps
            fraction = step / length
            pose = (x + dx * fraction, y + dy * fraction, heading)
            hit = blocked_cell(grid, pose, WALK_POLYGON, [(0., 0.)])
            if hit is not None:
                return {'path_distance_m': .50 - remaining + step, 'obstruction': hit}

        remaining -= distance
        if remaining <= 1e-6:
            return None
        x, y, yaw = end_x, end_y, heading
    return None


def stopping_scan_hit(points, forward, yaw_rate):
    """Screen a 24 cm forward arc in the current base frame."""
    curvature = yaw_rate / forward
    edges = tuple(zip(WALK_POLYGON, (*WALK_POLYGON[1:], WALK_POLYGON[0])))
    for step in range(25):
        distance = step / 100
        heading = curvature * distance
        x, y = (distance, 0.) if abs(curvature) < 1e-8 else (
            math.sin(heading) / curvature, (1 - math.cos(heading)) / curvature)
        c, s = math.cos(heading), math.sin(heading)
        for px, py in points:
            dx, dy = px-x, py-y
            u, v = c*dx+s*dy, -s*dx+c*dy
            crossings = sum(
                (ay > v) != (by > v) and u < ax+(v-ay)*(bx-ax)/(by-ay)
                for (ax, ay), (bx, by) in edges
            )
            if crossings % 2:
                return True
    return False


def execute(controller_profile, plan_path, cancel_file, report_path, profile='short',
            obstacle_source='fused', reverse_reposition=False, split_lidar_marking=False,
            obstacle_recovery=False):
    if obstacle_recovery and (profile != 'normal' or not split_lidar_marking):
        raise ValueError('Obstacle recovery requires normal split-LiDAR motion')
    if split_lidar_marking and (obstacle_source != 'lidar' or profile not in ('short', 'normal')):
        raise ValueError('Split LiDAR motion requires a short or normal LiDAR profile')
    window, displacement_limit, _, _ = MOTION_LIMITS[profile]
    import rclpy
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from action_msgs.srv import CancelGoal
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rcl_interfaces.msg import Log
    from rcl_interfaces.srv import GetParameters
    from nav2_msgs.action import BackUp, NavigateToPose, Spin
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import Twist
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from g1_locomotion_interfaces.msg import LocomotionState
    from lifecycle_msgs.srv import GetState
    from ament_index_python.packages import get_package_share_directory

    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener, TransformException

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node=Node('g1_physical_navigate_to_pose_030')
    clearance_enabled = (
        profile == 'normal' and obstacle_source == 'lidar' and reverse_reposition
    )
    if clearance_enabled or obstacle_recovery:
        clearance_tf = Buffer()
        clearance_listener = TransformListener(clearance_tf, node)
    maneuvers = []
    turn_checks = []
    latest={}; forwarded=[]; failures=[]; handle=None; result=None
    opened=None; started=time.monotonic(); verified=False
    motion_reference_xy=None; plan_metadata=None; max_displacement=0.
    navigator_tree=None; navigation_feedback=[]
    phase = 'navigation'
    navigation_started = False
    navigation_requested = False
    navigation_request_ns = None
    turn_requested = False
    initial_turn_status = None
    backup_status = None
    first_turn_status = None
    first_spin_started_ns = None
    spin_collision_stamps = []
    first_spin_collision = False
    odometry_window=OdometryFreshnessWindow()
    lidar_wait_started = None
    recoverable_lidar_timeout = False
    obstacle_stop_requested = False
    hold_events = []
    active_holds = {}
    pending_spin = None
    spin_retry_limit_s = .035
    publisher=node.create_publisher(Twist,'/g1/navigation/cmd_vel_raw',10)
    def receive(key,message):
        latest[key]=(message,time.monotonic())
    def age(message):
        h=message.header
        return (node.get_clock().now().nanoseconds-h.stamp.sec*10**9-h.stamp.nanosec)/1e9
    def record_hold(reason, active, **ages):
        now = time.monotonic()
        previous = active_holds.get(reason)
        if active and previous is None:
            active_holds[reason] = (now, False)
            event = 'start'
        elif active:
            began, zero_sent = previous
            if opened is None or zero_sent or now - began < .040:
                return
            publisher.publish(Twist())
            active_holds[reason] = (began, True)
            event = 'zero_sent'
        elif previous is not None:
            active_holds.pop(reason)
            event = 'recovered'
        else:
            return
        hold_events.append({
            't': now - started,
            'ros_time_ns': node.get_clock().now().nanoseconds,
            'phase': phase,
            'reason': reason,
            'event': event,
            **ages,
        })

    def ready():
        nonlocal max_displacement, lidar_wait_started, recoverable_lidar_timeout
        now=time.monotonic()
        obstacle_inputs = (('costmap', 1.25),) if obstacle_source == 'lidar' else (('health', .35),)
        for key, max_age in (('odom', .35), ('controller_odom', .35), ('state', .35), *obstacle_inputs):
            if key not in latest or now - latest[key][1] > max_age:
                raise RuntimeError(key + ' receipt stale/missing')
        odom=latest['odom'][0]; state=latest['state'][0]
        controller_odom=latest['controller_odom'][0]
        if controller_odom.header.frame_id!='odom' or controller_odom.child_frame_id!='base_footprint':
            raise RuntimeError('Controller velocity input incorrectly framed')
        if any(not math.isfinite(age(v)) or age(v)<-.05 for v in (odom,controller_odom)):
            raise RuntimeError('Controller velocity timestamp invalid/future')
        if obstacle_source == 'lidar':
            if 'scan' not in latest:
                raise RuntimeError('LiDAR scan unavailable')
            scan, scan_received = latest['scan']
            grid = latest['costmap'][0]
            scan_age = age(scan)
            receipt_age = now - scan_received
            grid_age = age(grid)
            problem = lidar_input_error(scan_age, grid_age, scan, grid)
            if not math.isfinite(scan_age) or scan_age < -.05:
                raise RuntimeError(f'Invalid LiDAR timestamp: {scan_age * 1000:.0f} ms')
            if not -.05 <= grid_age <= 1.25:
                raise RuntimeError(f'Local costmap timestamp stale or invalid: {grid_age * 1000:.0f} ms')
            stale_source = 'LiDAR scan' if scan_age > .35 or receipt_age > .35 else None
            if split_lidar_marking:
                if 'marking_scan' not in latest:
                    raise RuntimeError('Local marking scan unavailable')
                mark, received = latest['marking_scan']
                mark_age = age(mark)
                if not math.isfinite(mark_age) or mark_age < -.05:
                    raise RuntimeError('Invalid local marking scan timestamp')
                if mark_age > .35 or now - received > .35:
                    stale_source = 'Local marking scan'
                    scan_age, receipt_age = mark_age, now - received
                elif mark_problem := marking_scan_error(mark_age, mark):
                    raise RuntimeError(mark_problem)
            if stale_source:
                if lidar_wait_started is None:
                    lidar_wait_started = now
                record_hold('lidar_scan', True, header_age_ms=scan_age * 1000,
                            receipt_age_ms=receipt_age * 1000, source=stale_source)
                if now - lidar_wait_started >= .12:
                    recoverable_lidar_timeout = (
                        split_lidar_marking and profile == 'normal'
                        and phase == 'navigation' and opened is not None
                    )
                    raise RuntimeError(
                        f'{stale_source} did not recover after 120 ms hold '
                        f'(header age {scan_age * 1000:.0f} ms, '
                        f'receipt age {receipt_age * 1000:.0f} ms)'
                    )
                return False
            lidar_wait_started = None
            record_hold('lidar_scan', False, header_age_ms=scan_age * 1000,
                        receipt_age_ms=receipt_age * 1000)
            if problem:
                raise RuntimeError(problem)
        else:
            health = latest['health'][0]
            if (not -.05 <= age(health) <= .35 or health.header.frame_id != 'pelvis'
                    or len(health.status) != 1 or health.status[0].level != DiagnosticStatus.OK
                    or health.status[0].message != 'DIAGNOSTIC_CANDIDATE'):
                raise RuntimeError('Depth diagnostic not fresh/healthy')
        if odom.header.frame_id!='odom' or odom.child_frame_id!='base_footprint':
            raise RuntimeError('Canonical odometry incorrectly framed')
        position=(odom.pose.pose.position.x,odom.pose.pose.position.y)
        if not all(math.isfinite(v) for v in position):
            raise RuntimeError('Odometry position nonfinite')
        if motion_reference_xy is not None:
            max_displacement=max(max_displacement,check_displacement(position,motion_reference_xy,displacement_limit))
        if state.active_backend!=2 or not state.ready or state.emergency_stop or state.active_owner not in (0,2):
            raise RuntimeError('Physical state or ownership changed')
        canonical_age = age(odom)
        controller_age = age(controller_odom)
        try:
            fresh = odometry_window.ready(max(canonical_age, controller_age), now)
            record_hold('odometry', not fresh, canonical_age_ms=canonical_age * 1000,
                        controller_age_ms=controller_age * 1000)
            return fresh
        except RuntimeError as error:
            raise RuntimeError(
                f"{error} (canonical odometry {canonical_age * 1000:.0f} ms, "
                f"controller odometry {controller_age * 1000:.0f} ms)"
            ) from error
    def candidate(message, source='navigation', received_at=None):
        nonlocal pending_spin, obstacle_stop_requested
        expected_source = 'turn' if phase in ('turn', 'backup') else 'navigation'
        if source != expected_source or opened is None or failures or cancel_file.exists():
            return
        is_spin = phase == 'turn'
        is_retry = received_at is not None
        if received_at is None:
            received_at = time.monotonic()
        if is_spin:
            pending_spin = None
        try:
            if not ready():
                if is_spin and time.monotonic() - received_at < spin_retry_limit_s:
                    pending_spin = (message, received_at)
                return
            if is_retry and time.monotonic() - received_at >= spin_retry_limit_s:
                return
            values=(message.linear.x,message.linear.y,message.linear.z,
                    message.angular.x,message.angular.y,message.angular.z)
            if phase == 'backup':
                if (not all(math.isfinite(value) for value in values)
                        or not -.200001 <= values[0] <= 1e-8
                        or any(abs(value) > 1e-8 for value in values[1:])):
                    raise RuntimeError('BackUp published a command outside the reverse limits')
                command = (values[0], 0.0)
            elif phase == 'turn':
                if (not all(math.isfinite(value) for value in values)
                        or any(abs(value) > 1e-8 for value in values[:5])
                        or (abs(values[5]) > 1e-8
                            and not 0.30 - 1e-8 <= abs(values[5]) <= 0.45 + 1e-8)):
                    raise RuntimeError('Spin published a command outside the turn limits')
                command = (0.0, values[5])
            else:
                command = bounded_velocity(values, time.monotonic(), opened, window)
                if obstacle_recovery and command is not None:
                    speed = max(command[0], latest['controller_odom'][0].twist.twist.linear.x)
                    if speed > 1e-3:
                        scan = latest['marking_scan'][0]
                        try:
                            transform = clearance_tf.lookup_transform_full(
                                'base_footprint', Time.from_msg(latest['odom'][0].header.stamp),
                                scan.header.frame_id, Time.from_msg(scan.header.stamp), 'odom',
                            ).transform
                        except TransformException as error:
                            raise RuntimeError('Stopping scan transform unavailable') from error
                        heading = projected_yaw(transform.rotation) + scan.angle_min
                        points = []
                        for index, distance in enumerate(scan.ranges):
                            if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max:
                                angle = heading + index*scan.angle_increment
                                x = transform.translation.x + distance*math.cos(angle)
                                y = transform.translation.y + distance*math.sin(angle)
                                if math.hypot(x, y) <= .8:
                                    points.append((x, y))
                        if stopping_scan_hit(points, speed, command[1]):
                            obstacle_stop_requested = True
                            raise RuntimeError('Obstacle entered stopping path')
            if command is not None:
                out=Twist();out.linear.x,out.angular.z=command
                publisher.publish(out)
                odometry = latest['odom'][0]
                stamp = odometry.header.stamp
                forwarded.append({
                    't': time.monotonic() - started,
                    'vx': command[0], 'wz': command[1], 'phase': phase,
                    'recovered_spin_command': is_retry,
                    'odom_stamp_ns': stamp.sec * 1_000_000_000 + stamp.nanosec,
                    'odom_xy_yaw': odom_pose(),
                })
        except Exception as error:
            failures.append(str(error));publisher.publish(Twist())
    subs=[node.create_subscription(Odometry,'/g1/navigation/controller/odometry',lambda m:receive('controller_odom',m),qos_profile_sensor_data),
          node.create_subscription(DiagnosticArray,'/g1/diagnostics/depth/health',lambda m:receive('health',m),10),
          node.create_subscription(Odometry,'/g1/state/odometry',lambda m:receive('odom',m),qos_profile_sensor_data),
          node.create_subscription(LocomotionState,'/g1/locomotion/state',lambda m:receive('state',m),qos_profile_sensor_data),
          node.create_subscription(Twist,'/g1/diagnostics/navigation/cmd_vel_candidate',candidate,10)]
    if obstacle_source == 'lidar':
        subs.extend([
            node.create_subscription(LaserScan, '/scan',
                                     lambda msg: receive('scan', msg), qos_profile_sensor_data),
            node.create_subscription(OccupancyGrid, '/local_costmap/costmap',
                                     lambda msg: receive('costmap', msg), 1),
        ])
    if split_lidar_marking:
        subs.append(node.create_subscription(
            LaserScan, LOCAL_MARKING_SCAN, lambda msg: receive('marking_scan', msg),
            qos_profile_sensor_data))
    follow_path_status = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subs.append(node.create_subscription(
        GoalStatusArray, '/compute_path_to_pose/_action/status',
        lambda message: receive('planner_status', message), follow_path_status,
    ))

    def statuses_since_navigation_request(key):
        sample = latest.get(key)
        if navigation_request_ns is None or sample is None:
            return []
        return [
            item.status for item in sample[0].status_list
            if (item.goal_info.stamp.sec * 10**9 + item.goal_info.stamp.nanosec
                >= navigation_request_ns)
        ]
    subs.append(node.create_subscription(
        GoalStatusArray, '/follow_path/_action/status',
        lambda message: receive('follow_path_status', message), follow_path_status,
    ))
    if profile == 'normal':
        subs.append(node.create_subscription(
            Twist, '/g1/diagnostics/navigation/turn_candidate',
            lambda message: candidate(message, 'turn'), 10,
        ))
    def remember_spin_collision(msg):
        if msg.name == 'behavior_server' and msg.msg == 'Collision Ahead - Exiting Spin':
            spin_collision_stamps.append(msg.stamp.sec * 10**9 + msg.stamp.nanosec)

    if reverse_reposition:
        subs.append(node.create_subscription(Log, '/rosout', remember_spin_collision, 50))

    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.01)
    def wait(future,seconds):
        end=time.monotonic()+seconds
        while not future.done() and time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.02)
        if not future.done():raise RuntimeError('Response timeout')
        return future.result()
    def wait_ready():
        deadline = time.monotonic() + .25
        while not cancel_file.exists():
            if ready():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('Motion inputs did not recover before maneuver')
            spin(.01)
        raise RuntimeError('Maneuver canceled before motion')

    def settle():
        stopped_at = time.monotonic()
        sample = latest.get('state')
        if sample is not None and sample[0].active_owner == 2:
            publisher.publish(Twist())
        deadline = stopped_at + 2.0
        while time.monotonic() < deadline:
            spin(.05)
            sample = latest.get('state')
            if cancel_file.exists():
                raise RuntimeError('Maneuver canceled while stopping')
            if sample:
                state, received = sample
                now = time.monotonic()
                if (now - stopped_at >= .20 and received >= stopped_at
                        and now - received < .35 and state.ready and state.stopped
                        and state.active_owner == 0 and not state.emergency_stop):
                    return
        raise RuntimeError('Stopped and idle state not confirmed between maneuvers')

    def odom_pose():
        pose = latest['odom'][0].pose.pose
        return [pose.position.x, pose.position.y, projected_yaw(pose.orientation)]

    def run_behavior(client, goal, stage):
        nonlocal handle, result, opened, phase, turn_requested, pending_spin
        wait_ready()
        pending_spin = None
        phase = stage
        turn_requested = True
        entry = {'phase': stage, 'start_odom_xy_yaw': odom_pose(), 'status': None}
        maneuvers.append(entry)
        began = time.monotonic()
        try:
            handle = wait(client.send_goal_async(goal), 3)
            if not handle.accepted:
                raise RuntimeError(f'{stage} goal rejected')
            result = handle.get_result_async()
            opened = time.monotonic()
            deadline = opened + goal.time_allowance.sec + 1
            while (not result.done() and not cancel_file.exists()
                   and not failures and time.monotonic() < deadline):
                rclpy.spin_once(node, timeout_sec=.01)
                inputs_ready = ready()
                if (inputs_ready and stage == 'turn' and pending_spin is not None
                        and not result.done() and time.monotonic() < deadline):
                    message, received_at = pending_spin
                    pending_spin = None
                    if time.monotonic() - received_at < spin_retry_limit_s:
                        candidate(message, 'turn', received_at)
            if not result.done():
                raise RuntimeError(f'{stage} interrupted before completion')
            entry['status'] = result.result().status
            return entry['status'], time.monotonic() - began
        finally:
            pending_spin = None
            opened = None
            entry['end_odom_xy_yaw'] = odom_pose()
            entry['elapsed_s'] = time.monotonic() - began

    def check_turn(angle, label):
        wait_ready()
        grid = latest['costmap'][0]
        stamp = Time.from_msg(grid.header.stamp)
        began = time.monotonic()
        deadline = began + .35
        while not cancel_file.exists():
            try:
                transform = clearance_tf.lookup_transform(
                    grid.header.frame_id, 'base_footprint', stamp
                ).transform
                break
            except TransformException as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f'Turn clearance TF unavailable after 350 ms ({label}): {error}'
                    ) from error
                rclpy.spin_once(node, timeout_sec=min(.02, remaining))
        else:
            raise RuntimeError('Canceled while waiting for turn clearance TF')
        wait_ready()
        if not -.05 <= age(grid) <= 1.25:
            raise RuntimeError('Turn clearance costmap became stale while waiting for TF')
        tf_wait_ms = round((time.monotonic() - began) * 1000, 1)
        pose = (transform.translation.x, transform.translation.y,
                projected_yaw(transform.rotation))
        polygon = LEFT_TURN_POLYGON
        if angle < 0:
            polygon = tuple((x, -y) for x, y in reversed(polygon))
        review = {'stage': label, 'angle_deg': math.degrees(angle),
                  'grid_frame': grid.header.frame_id,
                  'grid_stamp': [grid.header.stamp.sec, grid.header.stamp.nanosec],
                  'tf_wait_ms': tf_wait_ms,
                  'grid_base_xy_yaw': pose}
        turn_checks.append(review)
        if label == 'forward_departure':
            review['departure_blocked_by'] = blocked_cell(
                grid, pose, WALK_POLYGON,
                [(step * .01, 0.) for step in range(36)],
            )
            return review
        review['turn_blocked_by'] = blocked_cell(grid, pose, polygon, [(0, 0)])
        if label == 'before_spin' and review['turn_blocked_by'] is not None:
            review['backup_blocked_by'] = blocked_cell(
                grid, pose, WALK_POLYGON,
                [(-BACKUP_DISTANCE * step / 15, drift * step / 15)
                 for step in range(16) for drift in (-.04, 0, .04)],
            )
            review['turn_after_backup_blocked_by'] = blocked_cell(
                grid, pose, polygon, [(-BACKUP_DISTANCE, dy) for dy in (-.04, 0, .04)]
            )
        return review

    def run_backup():
        backup = ActionClient(node, BackUp, '/g1/navigation/internal_backup')
        if not backup.wait_for_server(timeout_sec=3):
            raise RuntimeError('Collision-checked BackUp is unavailable')
        back_goal = BackUp.Goal()
        back_goal.target.x = -BACKUP_DISTANCE
        back_goal.speed = .20
        back_goal.time_allowance.sec = 3
        status, _ = run_behavior(backup, back_goal, 'backup')
        return status

    try:
        params=node.create_client(GetParameters,'/g1_locomotion_arbiter/get_parameters')
        if not params.wait_for_service(timeout_sec=5):raise RuntimeError('Physical parameter service unavailable')
        request=GetParameters.Request(names=['backend','max_forward_mps','max_yaw_rate_rps','command_timeout_seconds'])
        values=wait(params.call_async(request),3).values
        if (len(values)!=4 or values[0].string_value!='sport'
                or any(abs(v.double_value-e)>1e-9 for v,e in zip(values[1:],[HARD_FORWARD,HARD_YAW,.25]))):
            raise RuntimeError('Physical backend/caps/watchdog do not match trial')
        controller_params=node.create_client(GetParameters,'/controller_server/get_parameters')
        if not controller_params.wait_for_service(timeout_sec=5):
            raise RuntimeError('Controller parameter service unavailable')
        if controller_profile == 'dwb':
            names=['FollowPath.critics','FollowPath.PreferForward.scale',
                   'FollowPath.PreferForward.penalty','FollowPath.PreferForward.strafe_x',
                   'FollowPath.PreferForward.strafe_theta','FollowPath.PreferForward.theta_scale',
                   'FollowPath.PathAlign.scale','FollowPath.sim_time',
                   'odom_topic','FollowPath.acc_lim_y','FollowPath.decel_lim_y',
                   'FollowPath.max_vel_y','FollowPath.vy_samples']
            actual=wait(controller_params.call_async(GetParameters.Request(names=names)),3).values
            if (len(actual)!=len(names) or list(actual[0].string_array_value)!=['RotateToGoal','Oscillation','BaseObstacle','GoalAlign','PathAlign','PathDist','GoalDist','PreferForward']
                    or any(v.type!=3 or abs(v.double_value-e)>1e-9
                           for v,e in zip(actual[1:8],[1.,1.,.1,.21,0.,24.,1.5]))
                    or actual[8].string_value!='/g1/navigation/controller/odometry'
                    or any(v.type!=3 or abs(v.double_value-e)>1e-9 for v,e in zip(actual[9:12],[.2,-.3,0.]))
                    or actual[12].integer_value!=1):
                raise RuntimeError('Controller does not match tested PreferForward configuration')
        else:
            names = [
                'FollowPath.plugin', 'FollowPath.motion_model', 'odom_topic',
                'FollowPath.vx_min', 'FollowPath.vx_max', 'FollowPath.vy_max',
                'FollowPath.wz_max', 'FollowPath.CostCritic.consider_footprint',
                'FollowPath.critics',
            ]
            actual = wait(controller_params.call_async(
                GetParameters.Request(names=names)), 3).values
            expected_strings = [
                'nav2_mppi_controller::MPPIController', 'DiffDrive',
                '/g1/navigation/controller/odometry',
            ]
            expected_critics = [
                'ConstraintCritic', 'CostCritic', 'GoalCritic', 'GoalAngleCritic',
                'PathAlignCritic', 'PathFollowCritic', 'PathAngleCritic', 'PreferForwardCritic',
            ]
            if (len(actual) != len(names)
                    or any(v.type != 4 or v.string_value != e
                           for v, e in zip(actual[:3], expected_strings))
                    or any(v.type != 3 or abs(v.double_value - e) > 1e-9
                           for v, e in zip(actual[3:7], [0., FORWARD, 0., YAW]))
                    or actual[7].type != 1 or not actual[7].bool_value
                    or actual[8].type != 9):
                raise RuntimeError('Live controller does not match the reviewed MPPI profile')

            critics = list(actual[8].string_array_value)
            if critics == expected_critics + ['VelocityDeadbandCritic']:
                gait_names = [
                    'FollowPath.VelocityDeadbandCritic.enabled',
                    'FollowPath.VelocityDeadbandCritic.cost_power',
                    'FollowPath.VelocityDeadbandCritic.cost_weight',
                    'FollowPath.VelocityDeadbandCritic.deadband_velocities',
                ]
                gait = wait(controller_params.call_async(
                    GetParameters.Request(names=gait_names)), 3).values
                if (len(gait) != 4 or gait[0].type != 1 or not gait[0].bool_value
                        or gait[1].type != 2 or gait[1].integer_value != 1
                        or gait[2].type != 3 or gait[2].double_value != 15.0
                        or gait[3].type != 8
                        or list(gait[3].double_array_value) != [.20, 0., 0.]):
                    raise RuntimeError('Live MPPI gait preference differs from the tested profile')
            elif critics != expected_critics:
                raise RuntimeError('Live MPPI critic list differs from both reviewed profiles')
        dwb_limits = [('/controller_server/get_parameters',
                       ['FollowPath.max_vel_x','FollowPath.max_speed_xy','FollowPath.max_vel_theta','FollowPath.min_speed_xy','FollowPath.min_speed_theta'],
                       [FORWARD,FORWARD,YAW,.01,.3])] if controller_profile == 'dwb' else []
        for service,names,expected in [
            *dwb_limits,
            ('/velocity_smoother/get_parameters',['max_velocity','min_velocity'],[[FORWARD,0.,YAW],[0.,0.,-YAW]]),
            ('/g1_navigation_command_adapter/get_parameters',['max_forward_mps','max_yaw_rate_rps','command_timeout_seconds','allow_lateral'],[HARD_FORWARD,HARD_YAW,.15,False])]:
            client=node.create_client(GetParameters,service)
            if not client.wait_for_service(timeout_sec=5):raise RuntimeError('Missing '+service)
            actual=wait(client.call_async(GetParameters.Request(names=names)),3).values
            if len(actual)!=len(expected):raise RuntimeError('Incomplete limits: '+service)
            for value,target in zip(actual,expected):
                if isinstance(target,list):
                    if value.type!=8 or len(value.double_array_value)!=len(target) or any(abs(a-b)>1e-9 for a,b in zip(value.double_array_value,target)):raise RuntimeError('Array limits mismatch: '+service)
                elif isinstance(target,bool):
                    if value.type!=1 or value.bool_value!=target:raise RuntimeError('Lateral setting mismatch')
                elif value.type!=3 or abs(value.double_value-target)>1e-9:raise RuntimeError('Limits mismatch: '+service)
        filter_params=node.create_client(GetParameters,'/g1_controller_velocity_preview/get_parameters')
        if not filter_params.wait_for_service(timeout_sec=5):raise RuntimeError('Controller velocity filter unavailable')
        filter_values=wait(filter_params.call_async(GetParameters.Request(names=['filter_duration_seconds','velocity_source'])),3).values
        if len(filter_values)!=2 or filter_values[0].type!=3 or abs(filter_values[0].double_value-.8)>1e-9 or filter_values[1].string_value!='canonical_pose_window':
            raise RuntimeError('Controller velocity filter duration does not match tested 0.8 s')
        if node.count_publishers('/g1/navigation/controller/odometry')!=1:
            raise RuntimeError('Expected one controller velocity publisher')
        navigator_params=node.create_client(GetParameters,'/bt_navigator/get_parameters')
        if not navigator_params.wait_for_service(timeout_sec=5):raise RuntimeError('Navigator parameter service unavailable')
        navigator_values=wait(navigator_params.call_async(GetParameters.Request(names=['default_nav_to_pose_bt_xml','default_nav_through_poses_bt_xml','odom_topic'])),3).values
        expected_tree=str(Path(get_package_share_directory('nav2_bt_navigator'))/'behavior_trees/navigate_w_replanning_time.xml')
        expected_through = {
            str(Path(__file__).resolve().parent / 'g1_through_poses_no_recovery.xml'),
            str(Path(get_package_share_directory('g1_navigation_bringup')) /
                'config/physical/candidate/g1_through_poses_no_recovery.xml'),
        }
        if (len(navigator_values)!=3 or any(v.type!=4 for v in navigator_values)
                or navigator_values[0].string_value!=expected_tree
                or navigator_values[1].string_value not in expected_through
                or navigator_values[2].string_value!='/g1/navigation/controller/odometry'):
            raise RuntimeError('Navigator differs from reviewed candidate-only check')
        navigator_tree=expected_tree
        lifecycle=node.create_client(GetState,'/bt_navigator/get_state')
        if not lifecycle.wait_for_service(timeout_sec=3) or wait(lifecycle.call_async(GetState.Request()),3).current_state.id!=3:
            raise RuntimeError('Navigator is not active')
        if obstacle_source == 'lidar':
            client = node.create_client(GetParameters, '/local_costmap/local_costmap/get_parameters')
            if not client.wait_for_service(timeout_sec=3):
                raise RuntimeError('Local costmap parameter service unavailable')
            expected = {
                'depth_obstacles.enabled': (1, 'bool_value', False),
                'lidar_obstacles.enabled': (1, 'bool_value', True),
                'lidar_obstacles.scan.marking': (1, 'bool_value', not split_lidar_marking),
            }
            if split_lidar_marking:
                expected.update({
                    'lidar_obstacles.observation_sources': (4, 'string_value', 'scan marking_scan'),
                    'lidar_obstacles.scan.topic': (4, 'string_value', '/scan'),
                    'lidar_obstacles.scan.clearing': (1, 'bool_value', True),
                    'lidar_obstacles.scan.raytrace_min_range': (3, 'double_value', .10),
                    'lidar_obstacles.marking_scan.topic': (4, 'string_value', LOCAL_MARKING_SCAN),
                    'lidar_obstacles.marking_scan.marking': (1, 'bool_value', True),
                    'lidar_obstacles.marking_scan.clearing': (1, 'bool_value', False),
                    'lidar_obstacles.min_obstacle_height': (3, 'double_value', -.05),
                })
            values = wait(client.call_async(GetParameters.Request(names=list(expected))), 3).values
            if len(values) != len(expected) or any(
                    value.type != kind or getattr(value, field) != target
                    for value, (kind, field, target) in zip(values, expected.values())):
                raise RuntimeError('Local costmap does not match the LiDAR-only profile')
        verified=True;spin(1)
        while not ready():
            spin(.01)
        state=latest['state'][0]
        if state.active_owner!=0 or not state.stopped:raise RuntimeError('Physical boundary is not initially stopped/idle')
        if (node.count_publishers('/g1/navigation/cmd_vel_raw')!=1
                or not raw_subscribers_valid([(e.node_namespace,e.node_name) for e in node.get_subscriptions_info_by_topic('/g1/navigation/cmd_vel_raw')])
                or node.count_publishers('/g1/locomotion/command')!=1
                or node.count_publishers('/g1/locomotion/state')!=1
                or node.count_publishers('/g1/diagnostics/navigation/cmd_vel_candidate')!=1):
            raise RuntimeError('Unexpected command publishers/subscribers')
        action=ActionClient(node,NavigateToPose,'/g1/navigation/internal_navigate_to_pose')
        if not action.wait_for_server(timeout_sec=5):raise RuntimeError('NavigateToPose unavailable')
        plan_metadata=validate_plan_file(plan_path, profile=profile)
        goal=populate_navigation_goal(NavigateToPose.Goal(),plan_metadata,node.get_clock().now().to_msg(),navigator_tree)
        while not ready():
            spin(.01)
        motion_reference_xy=(latest['odom'][0].pose.pose.position.x,latest['odom'][0].pose.pose.position.y)
        def feedback(message):
            navigation_feedback.append({'t':time.monotonic()-started,'distance_remaining_m':float(message.feedback.distance_remaining)})
        if cancel_file.exists():
            raise RuntimeError('Canceled before sending goal')
        turn_angle = plan_metadata['planner_review'].get('initial_turn_rad', 0.0)
        spin_needed = profile == 'normal' and abs(turn_angle) > math.radians(25)
        if spin_needed and clearance_enabled:
            points = json.loads(plan_path.read_text())
            lookahead_angle = departure_lookahead_angle(points, turn_angle)
            if lookahead_angle is not None and abs(lookahead_angle) <= math.radians(25):
                review = check_turn(lookahead_angle, 'forward_departure')
                review['initial_turn_deg'] = math.degrees(turn_angle)
                spin_needed = review['departure_blocked_by'] is not None
                review['skip_initial_spin'] = not spin_needed
                if not spin_needed:
                    node.get_logger().info(
                        'Forward departure checked clear. Letting MPPI steer without initial Spin.'
                    )
        if spin_needed:
            node.get_logger().info(
                f"Aligning before walking: initial heading change {math.degrees(turn_angle):+.1f} deg"
            )
            publishers = node.get_publishers_info_by_topic('/g1/diagnostics/navigation/turn_candidate')
            owners = [(endpoint.node_namespace, endpoint.node_name) for endpoint in publishers]
            if len(owners) != 2 or any(owner != ('/', 'behavior_server') for owner in owners):
                raise RuntimeError(f'Expected Spin and BackUp publishers from /behavior_server; found {owners}')
            turn = ActionClient(node, Spin, '/g1/navigation/internal_spin')
            if not turn.wait_for_server(timeout_sec=3):
                raise RuntimeError('Collision-checked Spin is unavailable')
            start_heading = odom_pose()[2]
            large_turn = abs(turn_angle) >= math.radians(90)
            if clearance_enabled:
                review = check_turn(turn_angle, 'before_spin')
                if review['turn_blocked_by'] is not None:
                    backup_opens_turn = (
                        review['backup_blocked_by'] is None
                        and review['turn_after_backup_blocked_by'] is None
                    )
                    if backup_opens_turn:
                        node.get_logger().info('Backing up 15 cm before Spin to gain turn clearance.')
                        backup_status = run_backup()
                        if backup_status != GoalStatus.STATUS_SUCCEEDED:
                            raise RuntimeError(f'Pre-turn BackUp did not succeed, status {backup_status}')
                        settle()
                        delta = turn_angle - (odom_pose()[2] - start_heading)
                        turn_angle = math.atan2(math.sin(delta), math.cos(delta))
                        review = check_turn(turn_angle, 'after_backup')
                        if review['turn_blocked_by'] is not None:
                            raise RuntimeError('Turn clearance still blocked after BackUp')
                    elif large_turn:
                        raise RuntimeError('Large turn blocked here and no checked 15 cm reposition opens it')
                    else:
                        node.get_logger().info('Sweep estimate found no useful backup. Using Nav2 Spin collision checking.')
            turn_goal = Spin.Goal()
            turn_goal.target_yaw = float(turn_angle)
            turn_goal.time_allowance.sec = math.ceil(abs(turn_angle) / 0.30) + 5
            first_spin_started_ns = node.get_clock().now().nanoseconds
            first_turn_status, _ = run_behavior(turn, turn_goal, 'turn')
            initial_turn_status = first_turn_status

            if (reverse_reposition and backup_status is None
                    and not (clearance_enabled and large_turn)
                    and first_turn_status == GoalStatus.STATUS_ABORTED):
                # The action result and rosout diagnostic arrive independently.
                spin(.20)
                first_spin_collision = any(
                    stamp >= first_spin_started_ns for stamp in spin_collision_stamps
                )
            if (first_spin_collision and not failures and not cancel_file.exists()):
                settle()
                node.get_logger().info('Spin reported a collision. Trying one collision-checked 15 cm BackUp.')
                backup_status = run_backup()
                if backup_status != GoalStatus.STATUS_SUCCEEDED:
                    raise RuntimeError(f'BackUp did not succeed, status {backup_status}')
                settle()
                remaining = turn_angle - (odom_pose()[2] - start_heading)
                remaining = math.atan2(math.sin(remaining), math.cos(remaining))
                turn_goal.target_yaw = float(remaining)
                turn_goal.time_allowance.sec = math.ceil(abs(remaining) / 0.30) + 5
                initial_turn_status, _ = run_behavior(turn, turn_goal, 'turn')

            if initial_turn_status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f'Initial turn did not succeed, status {initial_turn_status}')
            settle()
            handle = result = None
            phase = 'navigation'
            wait_ready()
            goal.pose.header.stamp = node.get_clock().now().to_msg()

        navigation_requested = True
        navigation_request_ns = node.get_clock().now().nanoseconds
        handle=wait(action.send_goal_async(goal,feedback_callback=feedback),3)
        if not handle.accepted:raise RuntimeError('NavigateToPose rejected')
        navigation_started = True
        result=handle.get_result_async();opened=time.monotonic()
        print(f'PHYSICAL NavigateToPose ({profile}): cap {FORWARD:g} m/s, yaw {YAW:g} rad/s', flush=True)
        while (window is None or time.monotonic()-opened < window) and (
                not failures and not result.done() and not cancel_file.exists()):
            rclpy.spin_once(node,timeout_sec=.01)
            try:ready()
            except Exception as error:failures.append(str(error))
        if cancel_file.exists():
            failures.append('Supervisor canceled execution')
        elif not result.done():
            if not failures and window is not None and time.monotonic() - opened >= window:
                failures.append(f'{window:g}-second limit reached before goal success')
        elif result.result().status!=GoalStatus.STATUS_SUCCEEDED:
            failures.append('NavigateToPose ended without success; status '+str(result.result().status))
    except (Exception,KeyboardInterrupt) as error:
        failures.append(type(error).__name__+': '+str(error))
    finally:
        opened=None
        # Close forwarding BEFORE cancellation; controller may still produce candidates.
        cancel=None
        if handle is not None and result is not None and not result.done():
            cancel=handle.cancel_goal_async()
        if verified:
            end=time.monotonic()+.5
            while time.monotonic()<end:
                publisher.publish(Twist());spin(.05)
        if cancel is not None:
            try:
                response=wait(cancel,2)
                if not response.goals_canceling:failures.append('Cancellation not accepted')
            except Exception as error:failures.append('Cancel: '+str(error))
        spin(1.5)
        state=latest.get('state',(None,None))[0]
        released=bool(state is not None and time.monotonic()-latest['state'][1]<.35
                      and state.active_owner==0 and state.stopped and state.reason=='RELEASED')
        if handle is not None and not released:failures.append('Fresh stopped/RELEASED state not confirmed')
        terminal = {GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED,
                    GoalStatus.STATUS_ABORTED}
        follow_path = latest.get('follow_path_status')
        follow_path_idle = follow_path is not None and all(
            status.status in terminal for status in follow_path[0].status_list
        )
        follow_path_confirmation = 'status' if follow_path_idle else 'unconfirmed'
        goal_status = result.result().status if result is not None and result.done() else None
        if (follow_path is None and navigation_started and released and not forwarded
                and goal_status == GoalStatus.STATUS_ABORTED):
            # An empty request matches all cancellable goals on this controller.
            confirm = node.create_client(CancelGoal, '/follow_path/_action/cancel_goal')
            try:
                if confirm.wait_for_service(timeout_sec=1.0):
                    reply = wait(confirm.call_async(CancelGoal.Request()), 1.0)
                    observed = latest.get('follow_path_status')
                    observed_idle = observed is None or all(
                        status.status in terminal for status in observed[0].status_list
                    )
                    state, received = latest['state']
                    released = (
                        time.monotonic() - received < .35 and state.active_owner == 0
                        and state.stopped and state.reason == 'RELEASED'
                    )
                    if (reply.return_code == CancelGoal.Response.ERROR_NONE
                            and not reply.goals_canceling and observed_idle and released):
                        follow_path_idle = True
                        follow_path_confirmation = 'controller confirmed no goal to cancel'
            except Exception as error:
                failures.append('FollowPath idle confirmation failed: ' + str(error))
        state, received = latest.get('state', (None, None))
        arbiter_idle = bool(
            state is not None and time.monotonic() - received < .35
            and state.ready and state.stopped and state.active_owner == 0
            and not state.emergency_stop
        )
        pre_motion_idle = (
            arbiter_idle and not forwarded and not navigation_requested and not turn_requested
        )
        turn_only_stopped = (
            arbiter_idle and released and turn_requested and not navigation_requested
            and (initial_turn_status in terminal or goal_status in terminal)
        )
        report={'hold_events': hold_events,
                'recoverable_obstacle_hold': bool(
                    obstacle_stop_requested and released and follow_path_idle
                    and goal_status == GoalStatus.STATUS_CANCELED and len(failures) == 1),
                'recoverable_lidar_timeout': recoverable_lidar_timeout,
                'obstacle_source': obstacle_source, 'pre_motion_idle': pre_motion_idle, 'turn_only_stopped': turn_only_stopped,
                'navigation_requested': navigation_requested,
                'planner_goal_statuses': statuses_since_navigation_request('planner_status'),
                'controller_goal_statuses': statuses_since_navigation_request('follow_path_status'),
                'nonzero_motion_forwarded': any(
                    abs(sample['vx']) > 1e-8 or abs(sample['wz']) > 1e-8
                    for sample in forwarded
                ),
                'follow_path_confirmation': follow_path_confirmation,
                'maneuvers': maneuvers, 'turn_clearance_checks': turn_checks,
                'first_turn_status': first_turn_status,
                'first_spin_collision': first_spin_collision, 'backup_status': backup_status,
                'initial_turn_status': initial_turn_status, 'follow_path_idle': follow_path_idle, 'controller_profile': controller_profile, 'scope':'Supervised short NavigateToPose goal-arrival trial with replanning; not unrestricted navigation qualification',
                'backend_and_caps_verified':verified,'execution_limit_s':window,
                'max_displacement_limit_m':displacement_limit,'max_observed_displacement_m':max_displacement,
                'plan_metadata':plan_metadata,'behavior_tree':navigator_tree,'navigation_feedback':navigation_feedback,'max_forward_mps':FORWARD,'max_yaw_rps':YAW,
                'forwarded_commands':len(forwarded),'forwarded_samples':forwarded,
                'recovered_spin_commands':sum(s['recovered_spin_command'] for s in forwarded),
                'odometry_deferred_checks':odometry_window.deferred_checks,
                'goal_status':goal_status,
                'released_stopped':released,'arrival_passed':bool(navigation_started and handle is not None and result is not None and result.done() and result.result().status==GoalStatus.STATUS_SUCCEEDED and released and not failures),'failures':failures}
        out=report_path
        temporary=out.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n')
        temporary.replace(out)
        print(json.dumps({k:v for k,v in report.items() if k not in ('forwarded_samples', 'navigation_feedback', 'hold_events')},indent=2),flush=True)
        print('Saved:',out,flush=True)
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    if failures:raise RuntimeError('; '.join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("mppi", "dwb"), required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--cancel-file", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument('--profile', choices=tuple(MOTION_LIMITS), default='short')
    parser.add_argument('--obstacle-source', choices=('fused', 'lidar'), default='fused')
    parser.add_argument('--reverse-reposition', action='store_true')
    parser.add_argument('--split-lidar-marking', action='store_true')
    parser.add_argument('--obstacle-recovery', action='store_true')
    args = parser.parse_args()
    execute(args.controller, args.plan, args.cancel_file, args.report,
            args.profile, args.obstacle_source, args.reverse_reposition, args.split_lidar_marking,
            args.obstacle_recovery)
