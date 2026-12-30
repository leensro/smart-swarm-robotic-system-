"""Task allocator: one copy runs for each robot (no central boss).

What it does every second
  1. reads this robot's frontiers  (/<me>/frontiers, size in pose.position.z)
  2. reads where I am               (/<me>/status)
     and where the peer is          (/<me>/rx/<peer>/status, through the radio link)
     and which goal the peer chose  (/<me>/rx/<peer>/target, through the radio link)
  3. picks ONE goal for me with the greedy rule (see allocation.py)
  4. publishes it on /<me>/target  -> comm_link sends it to the peer,
     and the path follower (A*) reads it too and drives there.
  5. if the path follower says "unreachable" (/<me>/unreachable), the goal is
     dropped and not chosen again for a while.

Rules that keep the two robots from doing the same job
  * a goal the peer announced is treated as taken
  * if both picked the same place at the same time (messages are delayed or
    lost), the robot with the larger name gives it up
  * I keep my goal until I reach it, or until that area is no longer a frontier
  * a place I reached is ignored for a while (so I do not come back to it)
"""
import csv
import math
import os

import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import Point, PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from .allocation import GoalChooser, sweep_goal
from .planner import Reach

MAP_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)

CSV_HEADER = ['sim_time_s', 'robot', 'event', 'goal_x', 'goal_y', 'n_frontiers']


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class TaskAllocator(Node):
    def __init__(self):
        super().__init__('task_allocator')
        self.declare_parameter('robot_name', 'robot1')
        self.declare_parameter('peer_name', 'robot2')
        self.declare_parameter('color', [0.1, 0.5, 1.0])
        self.declare_parameter('resolution', 0.1)
        self.declare_parameter('size_weight', 0.5)     # bonus per metre of frontier
        self.declare_parameter('reach_radius', 0.6)    # m: "I arrived"
        self.declare_parameter('keep_radius', 1.0)     # m: goal still on a frontier
        self.declare_parameter('claim_radius', 1.5)    # m: same place as the peer's goal
        self.declare_parameter('blacklist_radius', 1.0)
        self.declare_parameter('blacklist_time', 20.0)  # s
        self.declare_parameter('stale_after', 5.0)     # s: peer info older than this is ignored
        self.declare_parameter('rate', 1.0)            # Hz
        self.declare_parameter('stats_period', 5.0)
        self.declare_parameter('csv_path', '~/swarm_alloc_stats.csv')
        g = self.get_parameter
        self.me = g('robot_name').value
        self.peer = g('peer_name').value
        self.color = list(g('color').value)

        self.own = None            # (x, y)
        self.peer_pose = None      # (x, y, stamp)
        self.peer_goal = None      # (x, y, stamp)
        self.frontiers = []        # [(x, y, size_cells)]
        self.chooser = GoalChooser(
            self.me, self.peer,
            size_weight=float(g('size_weight').value),
            res=float(g('resolution').value),
            reach_radius=float(g('reach_radius').value),
            keep_radius=float(g('keep_radius').value),
            claim_radius=float(g('claim_radius').value),
            blacklist_radius=float(g('blacklist_radius').value),
            blacklist_time=float(g('blacklist_time').value))

        me, peer = self.me, self.peer
        self.create_subscription(PoseStamped, f'/{me}/status', self.on_own, 5)
        self.create_subscription(PoseStamped, f'/{me}/rx/{peer}/status',
                                 self.on_peer_pose, 5)
        self.create_subscription(PoseStamped, f'/{me}/rx/{peer}/target',
                                 self.on_peer_goal, 5)
        self.create_subscription(PoseArray, f'/{me}/frontiers',
                                 self.on_frontiers, 5)
        self.create_subscription(PoseStamped, f'/{me}/unreachable',
                                 self.on_unreachable, 5)
        self.create_subscription(PoseStamped, f'/{me}/mission_done',
                                 self.on_done, 5)
        self.map = None            # (data, res, origin)
        self.trail = []            # places that I or the peer have been close to
        self.declare_parameter('seen_radius', 1.8)   # m: a place this close to a robot counts as searched
        self.create_subscription(OccupancyGrid, f'/{me}/merged_map', self.on_map, MAP_QOS)
        self.done = False
        self.target_pub = self.create_publisher(PoseStamped, f'/{me}/target', 5)
        self.marker_pub = self.create_publisher(MarkerArray,
                                                f'/{me}/goal_markers', 5)

        path = os.path.expanduser(g('csv_path').value)
        base, ext = os.path.splitext(path)
        self.csv_file = open(f'{base}_{me}{ext}', 'w', newline='')
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(CSV_HEADER)

        self.create_timer(1.0 / float(g('rate').value), self.tick)
        self.create_timer(float(g('stats_period').value), self.report)
        self.get_logger().info(
            f'task allocator for {me} (peer {peer}): greedy, '
            f'size_weight={g("size_weight").value}')

    @property
    def goal(self):
        return self.chooser.goal

    # ----------------------------------------------------------- input
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def add_trail(self, p):
        """Remember where the robots have been (both of them), one point every ~0.5 m."""
        if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.5 for q in self.trail[-60:]):
            self.trail.append(p)

    def on_own(self, msg):
        self.own = (msg.pose.position.x, msg.pose.position.y)
        self.add_trail(self.own)

    def on_peer_pose(self, msg):
        self.peer_pose = (msg.pose.position.x, msg.pose.position.y,
                          stamp_s(msg.header.stamp))
        self.add_trail(self.peer_pose[:2])

    def on_peer_goal(self, msg):
        self.peer_goal = (msg.pose.position.x, msg.pose.position.y,
                          stamp_s(msg.header.stamp))

    def on_frontiers(self, msg):
        # detector puts the cluster size (cells) in position.z
        self.frontiers = [(p.position.x, p.position.y, p.position.z)
                          for p in msg.poses]

    def on_map(self, msg):
        h, w = msg.info.height, msg.info.width
        self.map = (np.array(msg.data, dtype=np.int8).reshape(h, w), msg.info.resolution,
                    (msg.info.origin.position.x, msg.info.origin.position.y))

    def dist_fns(self, pp):
        """Driving distance (A* rules) for me and for the peer. Lazy: the map is only
        searched when a goal really has to be chosen."""
        if self.map is None:
            return None
        data, res, origin = self.map
        fns = {self.me: Reach(data, res, origin, self.own)}
        if pp:
            fns[self.peer] = Reach(data, res, origin, pp[:2])
        return fns

    def on_done(self, msg):
        # the target was found: no more goals
        self.done = True
        self.chooser.goal = None

    def on_unreachable(self, msg):
        # the path follower could not find a path to this goal: give it up
        g = self.goal
        if g and math.hypot(g[0] - msg.pose.position.x, g[1] - msg.pose.position.y) < 0.6:
            self.get_logger().warn(f'[{self.me}] goal ({g[0]:.1f}, {g[1]:.1f}) is unreachable, '
                                   'choosing another one')
            self.event('unreachable', g)
            self.chooser.give_up(self.now())

    def fresh(self, item):
        return (item is not None and
                self.now() - item[2] <= float(self.get_parameter('stale_after').value))

    # ----------------------------------------------------------- logic
    def event(self, name, goal):
        gx, gy = goal if goal else ('', '')
        self.csv.writerow([f'{self.now():.1f}', self.me, name, gx, gy,
                           len(self.frontiers)])
        self.csv_file.flush()

    def tick(self):
        if self.own is None or self.done:
            if self.done:
                self.publish_markers()
            return
        pg = self.peer_goal if self.fresh(self.peer_goal) else None
        pp = self.peer_pose if self.fresh(self.peer_pose) else None
        old_goal = self.goal
        events = self.chooser.update(
            self.now(), self.own, self.frontiers,
            peer_pose=pp[:2] if pp else None, peer_goal=pg[:2] if pg else None,
            dist_fns=self.dist_fns(pp))
        if self.goal is None and self.map is not None:
            # nothing to explore (or nothing reachable): search the places nobody has seen
            fns = self.dist_fns(pp)
            data, res, origin = self.map
            sg = sweep_goal(data, res, origin, fns[self.me], self.trail,
                            avoid=[pg[:2]] if pg else [],
                            blacklist=[(r[0], r[1]) for r in self.chooser.reached],
                            seen_radius=float(self.get_parameter('seen_radius').value))
            if sg is not None:
                self.chooser.start_sweep(sg)
                events.append('sweep')
        for e in events:
            if e == 'sweep':
                self.get_logger().info(f'[{self.me}] no frontier left: searching an unvisited place '
                                       f'({self.goal[0]:.1f}, {self.goal[1]:.1f})')
            elif e == 'reached':
                self.get_logger().info(f'[{self.me}] reached goal '
                                       f'({old_goal[0]:.1f}, {old_goal[1]:.1f})')
            elif e == 'explored':
                self.get_logger().info(f'[{self.me}] goal area explored, choosing a new one')
            elif e == 'conflict':
                self.get_logger().warn(f'[{self.me}] same goal as {self.peer}, giving way')
            elif e == 'assigned':
                self.get_logger().info(
                    f'[{self.me}] new goal ({self.goal[0]:.1f}, {self.goal[1]:.1f})')
            self.event(e, old_goal if e not in ('assigned', 'sweep') else self.goal)

        # announce the goal (the peer receives it through comm_link)
        if self.goal:
            m = PoseStamped()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.pose.position.x, m.pose.position.y = self.goal
            m.pose.orientation.w = 1.0
            self.target_pub.publish(m)
        self.publish_markers()

    def publish_markers(self):
        arr = MarkerArray()
        clear = Marker()
        clear.header.frame_id = 'map'
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        if self.goal and self.own:
            c = ColorRGBA(r=self.color[0], g=self.color[1], b=self.color[2], a=0.9)
            s = Marker()
            s.header.frame_id = 'map'
            s.ns, s.id, s.type, s.action = 'goal', 0, Marker.CYLINDER, Marker.ADD
            s.pose.position.x, s.pose.position.y, s.pose.position.z = \
                self.goal[0], self.goal[1], 0.05
            s.pose.orientation.w = 1.0
            s.scale.x = s.scale.y = 0.7
            s.scale.z = 0.1
            s.color = c
            arr.markers.append(s)
            ln = Marker()
            ln.header.frame_id = 'map'
            ln.ns, ln.id, ln.type, ln.action = 'goal_line', 1, Marker.LINE_STRIP, Marker.ADD
            ln.pose.orientation.w = 1.0
            ln.scale.x = 0.05
            ln.color = c
            ln.points = [Point(x=self.own[0], y=self.own[1], z=0.1),
                         Point(x=self.goal[0], y=self.goal[1], z=0.1)]
            arr.markers.append(ln)
            tx = Marker()
            tx.header.frame_id = 'map'
            tx.ns, tx.id, tx.type, tx.action = 'goal_text', 2, Marker.TEXT_VIEW_FACING, Marker.ADD
            tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = \
                self.goal[0], self.goal[1], 0.9
            tx.pose.orientation.w = 1.0
            tx.scale.z = 0.4
            tx.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            tx.text = f'{self.me} goal'
            arr.markers.append(tx)
        self.marker_pub.publish(arr)

    def report(self):
        if self.own is None:
            return
        c = self.chooser
        goal = (f'({self.goal[0]:.1f}, {self.goal[1]:.1f}) '
                f'{math.hypot(self.goal[0] - self.own[0], self.goal[1] - self.own[1]):.1f} m away'
                if self.goal else 'none')
        pg = (f'({self.peer_goal[0]:.1f}, {self.peer_goal[1]:.1f})'
              if self.fresh(self.peer_goal) else 'unknown')
        self.get_logger().info(
            f'[allocator {self.me}] goal={goal} | peer goal={pg} | '
            f'frontiers={len(self.frontiers)} | assigned={c.n_assigned} '
            f'reached={c.n_reached} explored={c.n_explored} '
            f'conflicts={c.n_conflicts} unreachable={c.n_unreachable} '
            f'no_reachable_frontier={c.n_no_goal} sweeps={c.n_sweeps}')


def main(args=None):
    rclpy.init(args=args)
    node = TaskAllocator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.csv_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
