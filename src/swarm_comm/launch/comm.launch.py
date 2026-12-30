from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package='swarm_comm', executable='comm_link', name='comm_link',
             output='screen',
             parameters=[{'use_sim_time': True,
                          'robots': ['robot1', 'robot2']}]),
    ])
