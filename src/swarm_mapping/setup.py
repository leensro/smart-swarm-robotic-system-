from setuptools import setup

package_name = 'swarm_mapping'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/mapping.launch.py']),
        ('share/' + package_name + '/rviz', ['rviz/swarm.rviz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='student',
    maintainer_email='you@example.com',
    description='Occupancy grid mapping for the swarm',
    license='MIT',
    entry_points={
        'console_scripts': [
            'occupancy_mapper = swarm_mapping.occupancy_mapper:main',
        ],
    },
)
