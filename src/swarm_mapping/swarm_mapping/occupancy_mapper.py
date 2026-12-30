import math
import bisect

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, DurabilityPolicy, ReliabilityPolicy,
                       HistoryPolicy, qos_profile_sensor_data)
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from .grid import OccupancyGrid2D


class OccupancyMapper(Node):
    """Builds a grid map from /<robot>/scan using the pose given by the simulator.

    DiffDrive odometry starts at (0,0,0) where the robot is spawned, so
    map pose = spawn pose composed with odometry.
    """

    def __init__(self):
        super().__init__('occupancy_mapper')
        self.declare_parameter('robot_name', 'robot1')
        self.declare_parameter('spawn_x', 0.0)
        self.declare_parameter('spawn_y', 0.0)
        self.declare_parameter('spawn_yaw', 0.0)
        self.declare_parameter('resolution', 0.1)
        self.declare_parameter('map_size', 20.0)

        self.name = self.get_parameter('robot_name').value
        self.sx = self.get_parameter('spawn_x').value
        self.sy = self.get_parameter('spawn_y').value
        self.syaw = self.get_parameter('spawn_yaw').value
        res = self.get_parameter('resolution').value
        size = self.get_parameter('map_size').value

        self.grid = OccupancyGrid2D(size_m=size, resolution=res,
                                    origin=(-size / 2.0, -size / 2.0))
        self.pose = None  # latest (x, y, yaw) in map frame
        self.hist_t = []   # pose history for time-synchronised scans
        self.hist_p = []
        self.last_scan_t = -1.0

        self.tf_br = TransformBroadcaster(self)
        self.create_subscription(Odometry, f'/{self.name}/odom',
                                 self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, f'/{self.name}/scan',
                                 self.on_scan, qos_profile_sensor_data)

        map_qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, f'/{self.name}/map', map_qos)
        self.create_timer(1.0, self.publish_map)
        self.create_timer(5.0, self.log_status)
        self.get_logger().info(f'Mapper started for {self.name}')

    def on_odom(self, msg):
        ox = msg.pose.pose.position.x
        oy = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        oyaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                          1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(self.syaw), math.sin(self.syaw)
        x = self.sx + c * ox - s * oy
        y = self.sy + s * ox + c * oy
        yaw = self.syaw + oyaw
        self.pose = (x, y, yaw)
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.hist_t.append(st)
        self.hist_p.append((x, y, yaw))
        if len(self.hist_t) > 400:
            del self.hist_t[:100]
            del self.hist_p[:100]

        t = TransformStamped()
        t.header.stamp = msg.header.stamp
        t.header.frame_id = 'map'
        t.child_frame_id = f'{self.name}/base_link'
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)
        self.tf_br.sendTransform(t)

    def pose_at(self, t):
        """Pose interpolated at time t (None if we have no data around t)."""
        ht = self.hist_t
        if len(ht) < 2 or t < ht[0]:
            return None
        if t > ht[-1]:
            return self.hist_p[-1] if t - ht[-1] < 0.15 else None
        i = bisect.bisect_left(ht, t)
        if i == 0:
            return self.hist_p[0]
        t0, t1 = ht[i - 1], ht[i]
        a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        x0, y0, w0 = self.hist_p[i - 1]
        x1, y1, w1 = self.hist_p[i]
        dw = math.atan2(math.sin(w1 - w0), math.cos(w1 - w0))
        return (x0 + a * (x1 - x0), y0 + a * (y1 - y0), w0 + a * dw)

    def on_scan(self, msg):
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if st - self.last_scan_t < 0.15:   # limit CPU load
            return
        pose = self.pose_at(st)
        if pose is None:
            return
        self.last_scan_t = st
        x, y, yaw = pose
        self.grid.integrate_scan(x, y, yaw, msg.ranges, msg.angle_min,
                                 msg.angle_increment, msg.range_min, msg.range_max)

    def publish_map(self):
        g = self.grid
        m = OccupancyGrid()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'map'
        m.info.resolution = g.res
        m.info.width = g.n
        m.info.height = g.n
        m.info.origin.position.x = g.ox
        m.info.origin.position.y = g.oy
        m.info.origin.orientation.w = 1.0
        m.data = g.to_ros_data().tolist()
        self.map_pub.publish(m)

    def log_status(self):
        if self.pose is None:
            self.get_logger().warn('No odometry yet - is the simulation running?')
            return
        x, y, yaw = self.pose
        self.get_logger().info(
            f'pose=({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)  '
            f'map known={self.grid.coverage() * 100:.1f}%')


def main():
    rclpy.init()
    node = OccupancyMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
