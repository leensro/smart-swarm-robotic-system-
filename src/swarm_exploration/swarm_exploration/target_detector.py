"""Virtual target detection: one copy per robot.

The missing person is a red cylinder in the world (visual only, Gazebo does not
detect it). This node plays the role of the "person sensor":

    the robot FINDS the target when
      1. it is closer than `detect_radius` (default 2 m), and
      2. there is no wall between them (checked on the robot's own map)

When found:
  * it logs the time and distance, writes ~/swarm_target_<robot>.csv
  * it tells the peer through the radio link: /<me>/found -> comm_link -> /<peer>/rx/<me>/found
    (repeated every second, because a message can be lost)
  * it publishes /<me>/mission_done: the path follower and the task allocator read it and
    the robot STOPS. The robot that did not see the target stops when the peer's message arrives.
  * a green marker with text is shown in RViz  (/<me>/found_markers).
The target position is a parameter (it must match the red cylinder in the world).
"""
import csv
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy)
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformListener, TransformException
from visualization_msgs.msg import Marker, MarkerArray

MAP_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def wall_between(data, res, ox, oy, a, b, occ_thr=65):
    """True if an occupied cell lies on the straight line a -> b."""
    h, w = data.shape
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (res * 0.5)))
    for i in range(n + 1):
        t = i / n
        c = int((a[0] + t * (b[0] - a[0]) - ox) / res)
        r = int((a[1] + t * (b[1] - a[1]) - oy) / res)
        if 0 <= r < h and 0 <= c < w and data[r, c] >= occ_thr:
            return True
    return False


class TargetDetector(Node):
    def __init__(self):
        super().__init__('target_detector')
        self.declare_parameter('robot_name', 'robot1')
        self.declare_parameter('peer_name', 'robot2')
        self.declare_parameter('target_x', 6.5)
        self.declare_parameter('target_y', -5.0)
        self.declare_parameter('detect_radius', 2.0)      # m
        self.declare_parameter('csv_path', '~/swarm_target.csv')
        g = self.get_parameter
        self.me = g('robot_name').value
        self.peer = g('peer_name').value
        self.target = (float(g('target_x').value), float(g('target_y').value))
        self.radius = float(g('detect_radius').value)
        self.data = None
        self.found = None                      # (sim time, distance): I found it
        self.peer_found = False                # the peer told me it found it
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, f'/{self.me}/merged_map',
                                 self.on_map, MAP_QOS)
        self.create_subscription(PoseStamped, f'/{self.me}/rx/{self.peer}/found',
                                 self.on_peer_found, 5)
        self.marker_pub = self.create_publisher(MarkerArray, f'/{self.me}/found_markers', 5)
        self.found_pub = self.create_publisher(PoseStamped, f'/{self.me}/found', 5)
        self.done_pub = self.create_publisher(PoseStamped, f'/{self.me}/mission_done', 5)
        self.create_timer(0.2, self.tick)
        self.create_timer(1.0, self.publish_markers)
        base, ext = os.path.splitext(os.path.expanduser(g('csv_path').value))
        self.csv_path = f'{base}_{self.me}{ext}'
        self.get_logger().info(
            f'target detector for {self.me}: target at {self.target}, radius {self.radius} m')

    def on_map(self, msg):
        h, w = msg.info.height, msg.info.width
        self.data = np.array(msg.data, dtype=np.int8).reshape(h, w)
        self.res = msg.info.resolution
        self.org = (msg.info.origin.position.x, msg.info.origin.position.y)

    def on_peer_found(self, msg):
        if not self.peer_found and not self.found:
            self.get_logger().info(f'[{self.me}] {self.peer} found the target: mission done, stopping')
        self.peer_found = True

    def target_msg(self):
        m = PoseStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = self.target
        m.pose.orientation.w = 1.0
        return m

    def tick(self):
        if self.found or self.data is None:
            return
        try:
            t = self.tf_buffer.lookup_transform('map', f'{self.me}/base_link',
                                                rclpy.time.Time())
        except TransformException:
            return
        p = (t.transform.translation.x, t.transform.translation.y)
        d = math.hypot(p[0] - self.target[0], p[1] - self.target[1])
        if d < self.radius and not wall_between(self.data, self.res, *self.org, p, self.target):
            now = self.get_clock().now().nanoseconds * 1e-9
            self.found = (now, d)
            self.get_logger().info(
                f'*** [{self.me}] TARGET FOUND at sim time {now:.1f} s, distance {d:.1f} m ***')
            with open(self.csv_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['sim_time_s', 'robot', 'distance_m', 'target_x', 'target_y'])
                w.writerow([f'{now:.1f}', self.me, f'{d:.2f}', *self.target])

    def publish_markers(self):
        if self.found:
            self.found_pub.publish(self.target_msg())      # comm_link sends it to the peer
        if self.found or self.peer_found:
            self.done_pub.publish(self.target_msg())       # my own nodes: stop now
        arr = MarkerArray()
        clear = Marker()
        clear.header.frame_id = 'map'
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        if self.found or self.peer_found:
            by = self.me if self.found else self.peer
            s = Marker()
            s.header.frame_id = 'map'
            s.ns, s.id, s.type, s.action = 'found', 0, Marker.SPHERE, Marker.ADD
            s.pose.position.x, s.pose.position.y, s.pose.position.z = *self.target, 0.4
            s.pose.orientation.w = 1.0
            s.scale.x = s.scale.y = s.scale.z = 0.8
            s.color = ColorRGBA(r=0.1, g=0.9, b=0.2, a=0.8)
            arr.markers.append(s)
            tx = Marker()
            tx.header.frame_id = 'map'
            tx.ns, tx.id, tx.type, tx.action = 'found_text', 1, Marker.TEXT_VIEW_FACING, Marker.ADD
            tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = *self.target, 1.3
            tx.pose.orientation.w = 1.0
            tx.scale.z = 0.5
            tx.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            tx.text = f'TARGET FOUND by {by}'
            arr.markers.append(tx)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = TargetDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
