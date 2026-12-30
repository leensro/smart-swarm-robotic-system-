import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# name, peer, colour (for the frontier markers in RViz)
ROBOTS = [
    ('robot1', 'robot2', [0.1, 0.5, 1.0]),
    ('robot2', 'robot1', [1.0, 0.6, 0.0]),
]


def generate_launch_description():
    mapping_dir = get_package_share_directory('swarm_mapping')
    own_dir = get_package_share_directory('swarm_exploration')
    rviz_cfg = os.path.join(own_dir, 'rviz', 'exploration.rviz')

    actions = [
        DeclareLaunchArgument('show_rviz', default_value='true'),
        # wireless link settings (can also be changed live with `ros2 param set`)
        DeclareLaunchArgument('comm_range', default_value='14.0'),
        DeclareLaunchArgument('loss_prob', default_value='0.05'),
        DeclareLaunchArgument('latency', default_value='0.10'),
        # drive:=false -> robots do not move by themselves (use the keyboard teleop)
        DeclareLaunchArgument('drive', default_value='true'),
        # speed of the robots (the robot model limit is 0.3 m/s)
        DeclareLaunchArgument('v_max', default_value='0.2'),
        # the target counts as found when a robot is closer than this (m) with no wall between
        DeclareLaunchArgument('detect_radius', default_value='2.0'),
    ]

    # 1) the two mapper nodes (without their own RViz window)
    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(mapping_dir, 'launch', 'mapping.launch.py')),
        launch_arguments={'rviz': 'false'}.items()))

    # 2) the wireless link between the robots
    actions.append(Node(
        package='swarm_comm', executable='comm_link', name='comm_link',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robots': ['robot1', 'robot2'],
            'comm_range': ParameterValue(LaunchConfiguration('comm_range'), value_type=float),
            'loss_prob': ParameterValue(LaunchConfiguration('loss_prob'), value_type=float),
            'latency': ParameterValue(LaunchConfiguration('latency'), value_type=float),
        }]))

    # 3) per robot: map merger + frontier detector + task allocator + path follower + target detector
    for name, peer, color in ROBOTS:
        actions.append(Node(
            package='swarm_exploration', executable='map_merger',
            name=f'merger_{name}', output='screen',
            parameters=[{'use_sim_time': True, 'robot_name': name,
                         'peer_name': peer}]))
        actions.append(Node(
            package='swarm_exploration', executable='frontier_detector',
            name=f'frontiers_{name}', output='screen',
            parameters=[{'use_sim_time': True, 'robot_name': name,
                         'color': color}]))

        actions.append(Node(
            package='swarm_exploration', executable='task_allocator',
            name=f'allocator_{name}', output='screen',
            parameters=[{'use_sim_time': True, 'robot_name': name,
                         'peer_name': peer, 'color': color}]))
        # A* + pure pursuit: makes the robot drive to the goal by itself
        actions.append(Node(
            package='swarm_exploration', executable='path_follower',
            name=f'follower_{name}', output='screen',
            parameters=[{'use_sim_time': True, 'robot_name': name,
                         'v_max': ParameterValue(LaunchConfiguration('v_max'), value_type=float)}],
            condition=IfCondition(LaunchConfiguration('drive'))))
        # virtual "person sensor"
        actions.append(Node(
            package='swarm_exploration', executable='target_detector',
            name=f'detector_{name}', output='screen',
            parameters=[{'use_sim_time': True, 'robot_name': name,
                         'peer_name': peer,
                         'detect_radius': ParameterValue(LaunchConfiguration('detect_radius'),
                                                         value_type=float)}]))

    # 4) RViz
    actions.append(Node(
        package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': True}], output='screen',
        condition=IfCondition(LaunchConfiguration('show_rviz'))))

    return LaunchDescription(actions)
