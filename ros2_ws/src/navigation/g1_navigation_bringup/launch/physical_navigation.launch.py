"""Bring up laptop sensing, odometry, localization, and navigation candidates."""

from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    OpaqueFunction,
    SetLaunchConfiguration,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml


def include(path, **arguments):
    return GroupAction(actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)),
        launch_arguments=arguments.items(),
    )])


def generate_launch_description():
    bringup = Path(get_package_share_directory('g1_navigation_bringup'))
    perception = Path(get_package_share_directory('g1_navigation_perception'))
    localization = Path(get_package_share_directory('g1_navigation_localization'))
    physical = bringup / 'config' / 'physical'
    base = physical / 'candidate'
    depth_executable = perception.parent.parent / 'lib' / perception.name / 'depth_obstacle_preview'

    def start(context):
        transport = LaunchConfiguration('transport').perform(context)
        if transport not in ('wifi', 'wired'):
            raise ValueError('transport must be wifi or wired')
        glim_profile = 'glim_mid360_wifi' if transport == 'wifi' else 'glim_mid360'
        controller = LaunchConfiguration('controller').perform(context)
        profiles = {'dwb': 'g1_gait_yaw_030_navigation.yaml',
                    'mppi': 'g1_mppi_navigation.yaml'}
        if controller not in profiles:
            raise ValueError('controller must be dwb or mppi')
        supervised = LaunchConfiguration('goal_supervisor').perform(context)
        if supervised not in ('true', 'false'):
            raise ValueError('goal_supervisor must be true or false')
        physical_motion = LaunchConfiguration('physical_motion').perform(context)
        if physical_motion not in ('false', 'true', 'normal'):
            raise ValueError('The local Patchwork++ candidate supports stationary, short, and normal modes')
        if physical_motion != 'false' and supervised != 'true':
            raise ValueError('physical_motion requires goal_supervisor:=true')
        supervisor_args = []
        if physical_motion != 'false':
            profile = 'short' if physical_motion == 'true' else physical_motion
            if profile == 'normal' and controller != 'mppi':
                raise ValueError('normal physical navigation currently requires MPPI')
            supervisor_args = ['--physical-controller', controller, '--motion-profile', profile]
        obstacle_source = LaunchConfiguration('obstacle_source').perform(context)
        if obstacle_source not in ('fused', 'lidar'):
            raise ValueError('obstacle_source must be fused or lidar')
        gait_bias = LaunchConfiguration('mppi_gait_bias').perform(context)
        if gait_bias not in ('true', 'false'):
            raise ValueError('mppi_gait_bias must be true or false')
        if gait_bias == 'true' and controller != 'mppi':
            raise ValueError('mppi_gait_bias requires controller:=mppi')
        profile_file = ('g1_mppi_gait_bias_navigation.yaml'
                        if gait_bias == 'true' else profiles[controller])
        position_first = LaunchConfiguration('mppi_position_first').perform(context)
        if position_first not in ('true', 'false'):
            raise ValueError('mppi_position_first must be true or false')
        if position_first == 'true' and (
                physical_motion not in ('false', 'normal')
                or controller != 'mppi' or gait_bias != 'true'):
            raise ValueError(
                'Position-first MPPI requires MPPI gait bias and '
                'physical_motion:=false or physical_motion:=normal'
            )
        navigation_file = (
            'g1_mppi_split_lidar_position_first_navigation.yaml' if position_first == 'true'
            else 'g1_mppi_split_lidar_navigation.yaml'
        )
        navigation_params = str(base / navigation_file)
        try:
            patchwork_version = version('pypatchworkpp')
        except PackageNotFoundError as error:
            raise RuntimeError('Install pypatchworkpp==1.4.1 in the laptop container') from error
        if patchwork_version != '1.4.1':
            raise RuntimeError(f'Expected pypatchworkpp==1.4.1, found {patchwork_version}')
        global_patchwork = LaunchConfiguration('global_patchwork_marking').perform(context)
        if global_patchwork not in ('true', 'false'):
            raise ValueError('global_patchwork_marking must be true or false')
        if global_patchwork == 'true' and (
                physical_motion not in ('false', 'normal') or obstacle_source != 'lidar'):
            raise ValueError(
                'Global Patchwork++ requires physical_motion:=false or normal '
                'and obstacle_source:=lidar'
            )
        planner = LaunchConfiguration('planner').perform(context)
        if planner not in ('navfn', 'smac_lattice'):
            raise ValueError('planner must be navfn or smac_lattice')
        rewrites = {}
        if planner == 'smac_lattice':
            if physical_motion != 'false' or controller != 'mppi' or not (
                    supervised == 'true' and obstacle_source == 'lidar'):
                raise ValueError(
                    'Smac State Lattice evaluation requires motion disabled, MPPI, '
                    'LiDAR-only obstacles, and the goal supervisor'
                )
            primitives = (
                Path(get_package_share_directory('nav2_smac_planner')) /
                'sample_primitives/5cm_resolution/0.5m_turning_radius/diff/output.json'
            )
            if not primitives.is_file():
                raise FileNotFoundError(f'Smac lattice primitives missing: {primitives}')
            # Keep the planner ID shared by route review and the Nav2 behavior tree.
            planner_key = 'planner_server.ros__parameters.GridBased'
            rewrites.update({
                f'{planner_key}.plugin': 'nav2_smac_planner/SmacPlannerLattice',
                f'{planner_key}.lattice_filepath': str(primitives),
                f'{planner_key}.tolerance': '0.0',
                f'{planner_key}.allow_unknown': 'false',
            })
        if obstacle_source == 'lidar':
            if controller != 'mppi' or supervised != 'true':
                raise ValueError('LiDAR-only profile requires MPPI and goal_supervisor:=true')
            rewrites['local_costmap.local_costmap.ros__parameters.depth_obstacles.enabled'] = 'false'
            if global_patchwork == 'true':
                layer = 'global_costmap.global_costmap.ros__parameters.obstacle_layer'
                rewrites[f'{layer}.observation_sources'] = 'scan marking_scan'
                rewrites[f'{layer}.scan.marking'] = 'false'
        if rewrites:
            navigation_params = RewrittenYaml(
                source_file=navigation_params,
                param_rewrites=rewrites,
                convert_types=True,
            ).perform(context)
        if physical_motion != 'false' and (controller != 'mppi' or obstacle_source != 'lidar'):
            raise ValueError('Local Patchwork++ motion requires MPPI and LiDAR-only obstacles')
        supervisor_args += ['--obstacle-source', obstacle_source]
        if physical_motion != 'false':
            supervisor_args += ['--split-lidar-marking']
        obstacle_wait = LaunchConfiguration('obstacle_wait_seconds').perform(context)
        if obstacle_wait:
            if physical_motion != 'normal' or obstacle_source != 'lidar':
                raise ValueError('Obstacle recovery requires normal LiDAR-only motion')
            seconds = float(obstacle_wait)
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError('obstacle_wait_seconds must be positive and finite')
            supervisor_args += ['--obstacle-recovery', '--obstacle-wait-seconds', obstacle_wait]
        reverse_reposition = LaunchConfiguration('reverse_reposition').perform(context)
        if reverse_reposition not in ('true', 'false'):
            raise ValueError('reverse_reposition must be true or false')
        if reverse_reposition == 'true':
            if physical_motion != 'normal' or obstacle_source != 'lidar':
                raise ValueError('reverse reposition requires normal motion and LiDAR-only obstacles')
            supervisor_args += ['--reverse-reposition']
        relay = []
        if transport == 'wifi':
            relay.append(Node(
                package='topic_tools', executable='relay', name='g1_wifi_cloud_relay',
                arguments=['/g1/transport/lidar/points_wifi', '/g1/sensors/lidar/points'],
                output='screen',
            ))
        return [
            SetEnvironmentVariable('ROS_DOMAIN_ID', '42'),
            SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '0'),
            SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_cyclonedds_cpp'),
            SetEnvironmentVariable('CYCLONEDDS_URI', (physical / f'cyclonedds_laptop_{transport}.xml').as_uri()),
            *relay,
            ExecuteProcess(
                cmd=['python3', str(base / 'g1_lidar_time_alignment.py')],
                output='screen',
            ),
            ExecuteProcess(
                cmd=[
                    'python3', str(base / 'g1_lidar_ground_filter.py'),
                    '--ros-args', '-r',
                    '/g1/sensors/lidar/points:=/g1/navigation/lidar/points_aligned',
                ],
                additional_env={
                    'OPENBLAS_NUM_THREADS': '1',
                },
                output='screen',
            ),
            Node(
                package='pointcloud_to_laserscan',
                executable='pointcloud_to_laserscan_node',
                name='g1_local_marking_scan',
                output='screen',
                parameters=[{
                    'target_frame': 'base_footprint',
                    'angle_increment': 0.008726646259971648,
                    'angle_min': -3.141592653589793,
                    'angle_max': 3.141592653589793,
                    'min_height': 0.05,
                    'max_height': 1.5,
                    'queue_size': 4,
                    'range_min': 0.25,
                    'range_max': 40.0,
                    'scan_time': 0.1,
                    'transform_tolerance': 0.05,
                    'use_inf': True,
                }],
                remappings=[
                    ('cloud_in', '/g1/diagnostics/navigation/patchwork_nonground'),
                    ('scan', '/g1/diagnostics/navigation/local_marking_scan'),
                ],
            ),
            include(bringup / 'launch' / 'physical_odometry_authority.launch.py',
                    glim_configuration=str(physical / glim_profile)),
            include(perception / 'launch' / 'depth_preview.launch.py'),
            ExecuteProcess(
                cmd=[
                    '/opt/iea-depth-gpu/bin/python', str(depth_executable),
                    '--ros-args', '--params-file',
                    str(perception / 'config' / 'depth_hand_self_filter_turning_candidate.yaml'),
                    '-p', 'compute_backend:=cuda',
                ],
                additional_env={'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
                output='screen',
            ),
            Node(
                package='pointcloud_to_laserscan',
                executable='pointcloud_to_laserscan_node',
                name='pointcloud_to_laserscan',
                output='screen',
                parameters=[str(perception / 'config' / 'lidar_projection.yaml'),
                            {'use_sim_time': False}],
                remappings=[
                    ('cloud_in', '/g1/navigation/lidar/points_aligned'),
                    ('scan', '/scan'),
                ],
            ),
            ExecuteProcess(
                cmd=['python3', str(base / 'g1_world_depth_costmap_bridge.py')],
                additional_env={'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'},
                output='screen',
            ),
            include(bringup / 'launch' / 'depth_costmap_preview.launch.py',
                    params_file=str(base / 'g1_filtered_combined_costmap_preview.yaml')),
            SetLaunchConfiguration(
                'localization_params', str(base / 'amcl_gantry_start.yaml'),
                condition=IfCondition(LaunchConfiguration('gantry_start')),
            ),
            include(localization / 'launch' / 'localization.launch.py',
                    map=LaunchConfiguration('map'),
                    params_file=LaunchConfiguration('localization_params'),
                    use_sim_time='false', autostart='true'),
            include(base / 'g1_gait_yaw_030_physical_nav.launch.py',
                    start_localization='false', navigation_params=navigation_params,
                    external_lifecycle_manager='true'),
            include(base / 'g1_navigate_to_pose_preview.launch.py',
                    external_lifecycle_manager='true',
                    navigate_to_pose_action=('/g1/navigation/internal_navigate_to_pose'
                                             if supervised == 'true' else '/navigate_to_pose'),
                    navigator_goal_topic=('/g1/navigation/internal_goal_pose'
                                          if supervised == 'true' else '/goal_pose')),
            Node(
                package='nav2_lifecycle_manager', executable='lifecycle_manager',
                name='lifecycle_manager_navigation', output='screen',
                parameters=[{
                    'use_sim_time': False,
                    'autostart': True,
                    'node_names': [
                        'planner_server', 'controller_server', 'velocity_smoother', 'bt_navigator',
                    ],
                }],
            ),
            *([Node(
                package='nav2_behaviors', executable='behavior_server', name='behavior_server',
                output='screen',
                parameters=[str(base / profiles[controller])],
                remappings=[
                    ('cmd_vel', '/g1/diagnostics/navigation/turn_candidate'),
                ] + [
                    (f'/{behavior}/_action/{endpoint}',
                     f'/g1/navigation/internal_{behavior}/_action/{endpoint}')
                    for behavior in ('spin', 'backup')
                    for endpoint in ('send_goal', 'get_result', 'cancel_goal', 'feedback', 'status')
                ],
            ), Node(
                package='nav2_lifecycle_manager', executable='lifecycle_manager',
                name='lifecycle_manager_g1_turn', output='screen',
                parameters=[{'use_sim_time': False, 'autostart': True,
                             'node_names': ['behavior_server']}],
            )] if physical_motion == 'normal' else []),
            *([ExecuteProcess(
                cmd=['python3', str(base / 'g1_goal_supervisor.py'), *supervisor_args],
                output='screen',
            )] if supervised == 'true' else []),
        ]

    return LaunchDescription([
        DeclareLaunchArgument(
            'map', default_value=str(localization / 'maps' / 'physical' / 'building_map_verified_cellfix.yaml'),
        ),
        DeclareLaunchArgument(
            'localization_params',
            default_value=str(localization / 'config' / 'amcl.yaml'),
            description='Custom AMCL profile path.',
        ),
        DeclareLaunchArgument(
            'gantry_start', default_value='false',
            description='Use the verified AMCL seed for the physical gantry reference.',
        ),
        DeclareLaunchArgument('transport', default_value='wifi', description='wifi or wired'),
        DeclareLaunchArgument('controller', default_value='mppi', description='dwb or mppi'),
        DeclareLaunchArgument(
            'mppi_gait_bias', default_value='false',
            description='Enable the MPPI forward gait preference trial.',
        ),
        DeclareLaunchArgument('goal_supervisor', default_value='false',
                              description='Enable the candidate-only Navigate / Cancel supervisor.'),
        DeclareLaunchArgument(
            'physical_motion', default_value='false',
            description='false for candidate mode, true for short trial, route for goals up to 2 m, or normal for map-wide MPPI goals. Motion requires goal_supervisor.',
        ),
        DeclareLaunchArgument(
            'obstacle_source', default_value='fused',
            description='fused for LiDAR and depth, or lidar for LiDAR-only obstacle marking.',
        ),
        DeclareLaunchArgument('reverse_reposition', default_value='false',
                              description='Allow one bounded reverse reposition after an early Spin abort.'),
        DeclareLaunchArgument('mppi_position_first', default_value='false'),
        DeclareLaunchArgument('global_patchwork_marking', default_value='false'),
        DeclareLaunchArgument(
            'obstacle_wait_seconds', default_value='',
            description='Bounded stopped obstacle-recovery wait in normal mode. Empty disables it.',
        ),
        DeclareLaunchArgument(
            'planner', default_value='navfn',
            description='navfn, or smac_lattice for motion-disabled evaluation',
        ),
        OpaqueFunction(function=start),
    ])
