import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node

# name, x, y, yaw  (spawn pose = known pose in the shared "map" frame)
ROBOTS = [
    ("robot1", -6.0, -6.0, 0.0),
    ("robot2", -6.0,  6.0, 0.0),
]


def generate_launch_description():
    share = get_package_share_directory('swarm_sim')
    world = os.path.join(share, 'worlds', 'rescue_world.sdf')
    template = open(os.path.join(share, 'models', 'robot.sdf.in')).read()

    tmp = '/tmp/swarm_sim'
    os.makedirs(tmp, exist_ok=True)

    actions = [ExecuteProcess(cmd=['gz', 'sim', '-r', world], output='screen')]

    bridge_args = ['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']
    spawns = []
    for name, x, y, yaw in ROBOTS:
        path = os.path.join(tmp, f'{name}.sdf')
        with open(path, 'w') as f:
            f.write(template.replace('__NAME__', name))
        spawns.append(Node(
            package='ros_gz_sim', executable='create', output='screen',
            arguments=['-world', 'rescue_world', '-file', path, '-name', name,
                       '-x', str(x), '-y', str(y), '-z', '0.02', '-Y', str(yaw)]))
        bridge_args += [
            f'/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            f'/{name}/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            f'/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
        ]

    actions.append(TimerAction(period=6.0, actions=spawns))
    actions.append(Node(package='ros_gz_bridge', executable='parameter_bridge',
                        arguments=bridge_args, output='screen'))
    return LaunchDescription(actions)
