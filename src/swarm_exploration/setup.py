from setuptools import setup

package_name = 'swarm_exploration'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/exploration.launch.py']),
        ('share/' + package_name + '/rviz', ['rviz/exploration.rviz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='student',
    maintainer_email='you@example.com',
    description='Map merging, frontier detection and task allocation for the swarm',
    license='MIT',
    entry_points={
        'console_scripts': [
            'map_merger = swarm_exploration.map_merger:main',
            'frontier_detector = swarm_exploration.frontier_detector:main',
            'task_allocator = swarm_exploration.task_allocator:main',
            'path_follower = swarm_exploration.path_follower:main',
            'target_detector = swarm_exploration.target_detector:main',
        ],
    },
)
