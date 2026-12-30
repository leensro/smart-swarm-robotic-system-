from setuptools import setup

package_name = 'swarm_comm'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/comm.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='student',
    maintainer_email='you@example.com',
    description='Simulated wireless link between the swarm robots',
    license='MIT',
    entry_points={
        'console_scripts': [
            'comm_link = swarm_comm.comm_link:main',
        ],
    },
)
