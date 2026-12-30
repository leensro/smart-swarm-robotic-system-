import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# MUST match the spawn poses in swarm_sim/launch/swarm.launch.py
ROBOTS = [
    ("robot1", -6.0, -6.0, 0.0),
    ("robot2", -6.0,  6.0, 0.0),
]


def generate_launch_description():
    rviz_cfg = os.path.join(get_package_share_directory('swarm_mapping'),
                            'rviz', 'swarm.rviz')
    nodes = []
    for name, x, y, yaw in ROBOTS:
        nodes.append(Node(
            package='swarm_mapping', executable='occupancy_mapper',
            name=f'mapper_{name}', output='screen',
            parameters=[{'robot_name': name, 'spawn_x': x, 'spawn_y': y,
                         'spawn_yaw': yaw, 'use_sim_time': True}]))
    nodes.append(Node(
        package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': True}], output='screen',
        condition=IfCondition(LaunchConfiguration('rviz'))))
    return LaunchDescription(
        [DeclareLaunchArgument('rviz', default_value='true')] + nodes)
