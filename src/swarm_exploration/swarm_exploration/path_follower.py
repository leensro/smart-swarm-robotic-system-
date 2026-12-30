"""Path follower node: one copy per robot. It makes the robot DRIVE by itself.

  reads   /<me>/merged_map   the map (merged with the peer's)
          /<me>/target       the goal chosen by the task allocator
          /<me>/mission_done the target was found: stop for good
          /<me>/scan         LiDAR: a safety layer that stops / backs up before touching a wall
          TF map -> <me>/base_link   where the robot is (and which way it looks)
  does    A* path planning, then pure pursuit along the path (see follower.py)
  writes  /<me>/cmd_vel      speed commands for the wheels (goes to Gazebo through the bridge)
          /<me>/path         the path, for RViz
          /<me>/unreachable  "I cannot get to this goal"  -> the allocator chooses another one

Do not use the keyboard teleop at the same time: both write to /<me>/cmd_vel.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy, qos_profile_sensor_data)
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener, TransformException

from .follower import Navigator, safety_filter

MAP_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PathFollowerNode(Node):
    def __init__(self):
        super().__init__('path_follower')
        self.declare_parameter('robot_name', 'robot1')
        self.declare_parameter('inflate_cells', 3)       # safety margin = 3 cells = 0.3 m
        self.declare_parameter('v_max', 0.2)            # m/s  (the robot model limit is 0.3)
        self.declare_parameter('w_max', 0.9)             # rad/s
        self.declare_parameter('lookahead', 0.5)         # m
        self.declare_parameter('goal_tol', 0.35)         # m: "I arrived"
        self.declare_parameter('goal_timeout', 3.0)      # s without a goal message -> stop
        self.declare_parameter('rate', 10.0)             # Hz
        self.declare_parameter('safety_stop', 0.22)      # m: closer than this in front -> do not go forward
        self.declare_parameter('safety_slow', 0.45)      # m: closer than this -> slow down
        self.declare_parameter('safety_give_up', 6.0)    # s blocked by the safety layer -> goal unreachable
        self.declare_parameter('pose_timeout', 1.0)      # s: a pose older than this is not trusted
        self.declare_parameter('stats_period', 5.0)
        g = self.get_parameter
        self.me = g('robot_name').value
        self.nav = Navigator(
            inflate_cells=int(g('inflate_cells').value),
            v_max=float(g('v_max').value), w_max=float(g('w_max').value),
            lookahead=float(g('lookahead').value), goal_tol=float(g('goal_tol').value))
        self.goal_timeout = float(g('goal_timeout').value)
        self.pose_timeout = float(g('pose_timeout').value)
        self.safety_stop = float(g('safety_stop').value)
        self.safety_slow = float(g('safety_slow').value)
        self.safety_give_up = float(g('safety_give_up').value)
        self.scan = None                     # (front, left, right, stamp) from the LiDAR
        self.safety_start = None             # when the safety layer started to block
        self.safety_last = -1e9
        self.n_safety = 0
        self.last_stale_warn = -1e9
        self.goal_time = -1e9
        self.last_goal = None
        self.done = False                    # mission finished: target found
        self.rejected = None                 # (goal, time): a goal we said is unreachable
        self.moving = False
        self.state = 'idle'

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        me = self.me
        self.create_subscription(OccupancyGrid, f'/{me}/merged_map', self.on_map, MAP_QOS)
        self.create_subscription(PoseStamped, f'/{me}/target', self.on_goal, 5)
        self.create_subscription(PoseStamped, f'/{me}/mission_done', self.on_done, 5)
        self.create_subscription(LaserScan, f'/{me}/scan', self.on_scan, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, f'/{me}/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, f'/{me}/path', 5)
        self.unreach_pub = self.create_publisher(PoseStamped, f'/{me}/unreachable', 5)

        self.create_timer(1.0 / float(g('rate').value), self.control)
        self.create_timer(1.0, self.publish_path)
        self.create_timer(float(g('stats_period').value), self.report)
        self.get_logger().info(f'path follower for {me}: A* + pure pursuit, '
                               f'v_max={g("v_max").value} m/s, margin={g("inflate_cells").value} cells')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg):
        h, w = msg.info.height, msg.info.width
        data = np.array(msg.data, dtype=np.int8).reshape(h, w)
        self.nav.set_map(data, msg.info.resolution,
                         (msg.info.origin.position.x, msg.info.origin.position.y))

    def on_scan(self, msg):
        r = np.array(msg.ranges, dtype=float)
        n = len(r)
        if n == 0:
            return
        ang = msg.angle_min + np.arange(n) * msg.angle_increment
        ang = np.arctan2(np.sin(ang), np.cos(ang))
        r = np.where(np.isneginf(r), 0.05, r)            # closer than the sensor minimum
        ok = np.isfinite(r) & (r > 0.0)
        def sector(lo, hi):
            m = ok & (ang >= lo) & (ang <= hi)
            return float(r[m].min()) if m.any() else None
        d35, d100 = math.radians(35), math.radians(100)
        front = sector(-d35, d35)
        left, right = sector(d35, d100), sector(-d100, -d35)
        st = msg.header.stamp
        self.scan = (front if front is not None else 9.0, left, right,
                     st.sec + st.nanosec * 1e-9)

    def on_done(self, msg):
        if not self.done:
            self.get_logger().info(f'[{self.me}] target found: mission done, stopping')
        self.done = True

    def on_goal(self, msg):
        self.last_goal = (msg.pose.position.x, msg.pose.position.y)
        self.goal_time = self.now()

    def pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', f'{self.me}/base_link',
                                                rclpy.time.Time())
        except TransformException:
            return None
        tr = t.transform.translation
        st = t.header.stamp
        return tr.x, tr.y, yaw_of(t.transform.rotation), st.sec + st.nanosec * 1e-9

    def control(self):
        p = self.pose()
        if p is None:
            return
        t = self.now()
        age = t - p[3]
        if age > self.pose_timeout:
            # the position we know is old (the computer is too slow / the TF is late):
            # driving on it would be driving blind, so stop and wait for a fresh one
            self.state = 'waiting for a fresh pose'
            if self.moving:
                self.cmd_pub.publish(Twist())
                self.moving = False
            if t - self.last_stale_warn > 5.0:
                self.last_stale_warn = t
                self.get_logger().warn(f'[{self.me}] robot pose is {age:.1f} s old, waiting '
                                       '(the computer is too slow or the TF is late)')
            return
        if self.done:                                       # mission finished: stay still
            self.nav.set_goal(None)
            self.state = 'mission done'
            if self.moving:
                self.cmd_pub.publish(Twist())
                self.moving = False
            return
        if self.rejected and t - self.rejected[1] > 10.0:
            self.rejected = None
        same_as_rejected = (self.rejected and self.last_goal and
                            math.hypot(self.last_goal[0] - self.rejected[0][0],
                                       self.last_goal[1] - self.rejected[0][1]) < 0.6)
        if t - self.goal_time > self.goal_timeout or same_as_rejected:
            # no goal from the allocator (or it still repeats the one we rejected)
            self.nav.set_goal(None)
        else:
            self.nav.set_goal(self.last_goal, t)
        goal_before = self.nav.goal
        v, w, events = self.nav.step(t, p[0], p[1], p[2])
        for e in events:
            if e == 'planned':
                self.get_logger().info(f'[{self.me}] path planned: {len(self.nav.path)} points')
            elif e == 'replanned':
                self.get_logger().info(f'[{self.me}] path blocked or robot stuck: planned again')
            elif e == 'stuck':
                self.get_logger().warn(f'[{self.me}] not moving for a long time')
            elif e == 'arrived':
                self.get_logger().info(f'[{self.me}] arrived at the goal')
            elif e == 'unreachable':
                self.get_logger().warn(f'[{self.me}] goal unreachable, asking for another one')
                if goal_before:
                    self.rejected = (goal_before, t)
                    m = PoseStamped()
                    m.header.frame_id = 'map'
                    m.header.stamp = self.get_clock().now().to_msg()
                    m.pose.position.x, m.pose.position.y = goal_before
                    m.pose.orientation.w = 1.0
                    self.unreach_pub.publish(m)
        self.state = ('idle' if self.nav.goal is None else
                      'arrived' if self.nav.arrived else
                      'driving' if self.nav.path else 'planning')
        # LiDAR safety layer: whatever the planner thinks, never drive into something
        front = left = right = None
        if self.scan and t - self.scan[3] < 1.0:
            front, left, right = self.scan[0], self.scan[1], self.scan[2]
        v, w, active = safety_filter(v, w, front, left, right,
                                     stop=self.safety_stop, slow=self.safety_slow)
        if active:
            self.safety_last = t
            if self.safety_start is None:
                self.safety_start = t
                self.n_safety += 1
                self.get_logger().warn(f'[{self.me}] obstacle {front:.2f} m ahead: safety layer '
                                       'is stopping / turning the robot')
            elif t - self.safety_start > self.safety_give_up and self.nav.goal and goal_before:
                # blocked for too long: this goal cannot be reached from here
                self.get_logger().warn(f'[{self.me}] blocked for {self.safety_give_up:.0f} s: giving up this goal')
                self.rejected = (goal_before, t)
                m = PoseStamped()
                m.header.frame_id = 'map'
                m.header.stamp = self.get_clock().now().to_msg()
                m.pose.position.x, m.pose.position.y = goal_before
                m.pose.orientation.w = 1.0
                self.unreach_pub.publish(m)
                self.nav.set_goal(None)
                self.safety_start = None
        elif self.safety_start is not None and t - self.safety_last > 2.0:
            self.safety_start = None
        if v != 0.0 or w != 0.0:
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = float(v), float(w)
            self.cmd_pub.publish(cmd)
            self.moving = True
        elif self.moving:                                    # stop once, then stay quiet
            self.cmd_pub.publish(Twist())
            self.moving = False

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        p = self.pose()
        if p and self.nav.path and not self.nav.arrived:
            for x, y in self.nav.follower.remaining(p[0], p[1]):
                ps = PoseStamped()
                ps.header = msg.header
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = x, y, 0.05
                ps.pose.orientation.w = 1.0
                msg.poses.append(ps)
        self.path_pub.publish(msg)

    def report(self):
        p = self.pose()
        if p is None:
            return
        n = self.nav
        d = (f'{math.hypot(n.goal[0] - p[0], n.goal[1] - p[1]):.1f} m to goal'
             if n.goal else 'no goal')
        self.get_logger().info(
            f'[follower {self.me}] state={self.state} | {d} | plans={n.n_plans} '
            f'replans={n.n_replans} arrived={n.n_arrived} unreachable={n.n_unreachable} '
            f'stuck={n.n_stuck} safety_stops={self.n_safety}')


def main(args=None):
    rclpy.init(args=args)
    node = PathFollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())      # leave the robot standing
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
