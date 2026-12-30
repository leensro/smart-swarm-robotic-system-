"""Simulated wireless link between the robots.

Every robot publishes on its own topics:
    /<robot>/map      its local occupancy grid
    /<robot>/status   its pose (published here from TF, for now)
    /<robot>/target   the exploration goal it chose
    /<robot>/found    "I found the missing person" (sent again every second)

The robots do NOT read each other's topics directly. This node plays the role
of the radio channel: it receives each message, decides (range / loss / delay)
whether the other robot gets it, and re-publishes it on
    /<other>/rx/<robot>/<kind>      kind = map | status | target | found

It also measures the link (messages, drops, bytes, rate, latency) and shows
the link state in RViz on /comm/viz.
"""
import csv
import math
import os

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy)
from rclpy.serialization import serialize_message
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException

from .channel import Channel

# QoS = the delivery contract of ROS 2 / DDS between a publisher and a subscriber.
# The mapper publishes maps as RELIABLE + TRANSIENT_LOCAL (late subscribers
# still get the last map), so we subscribe with the same settings.
MAP_SRC_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
LINK_QOS = QoSProfile(depth=2, history=HistoryPolicy.KEEP_LAST,
                      reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE)

KINDS = {
    'map': (OccupancyGrid, MAP_SRC_QOS),
    'status': (PoseStamped, LINK_QOS),
    'target': (PoseStamped, LINK_QOS),
    'found': (PoseStamped, LINK_QOS),
}
COLORS = [(0.1, 0.5, 1.0), (1.0, 0.6, 0.0), (0.2, 0.8, 0.2), (0.8, 0.2, 0.8)]
CSV_HEADER = ['sim_time_s', 'src', 'dst', 'kind', 'distance_m', 'sent',
              'delivered', 'drop_range', 'drop_loss', 'pdr_percent',
              'bytes_delivered', 'rate_kbit_s', 'mean_latency_ms']


class CommLink(Node):
    def __init__(self):
        super().__init__('comm_link')
        self.declare_parameter('robots', ['robot1', 'robot2'])
        self.declare_parameter('comm_range', 14.0)   # metres
        self.declare_parameter('loss_prob', 0.05)    # 0..1
        self.declare_parameter('latency', 0.10)      # seconds
        self.declare_parameter('jitter', 0.05)       # seconds (random 0..jitter)
        self.declare_parameter('status_rate', 2.0)   # Hz
        self.declare_parameter('stats_period', 5.0)  # seconds
        self.declare_parameter('csv_path',
                               os.path.expanduser('~/swarm_comm_stats.csv'))

        self.robots = list(self.get_parameter('robots').value)
        self.channel = Channel()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pose = {}          # robot -> (x, y, qz, qw) in the map frame
        self.stats = {}         # (src, dst, kind) -> counters
        self.prev_bytes = {}
        self.dead_timers = []
        self.pubs = {}
        self.status_pubs = {}
        self.viz_pub = self.create_publisher(MarkerArray, '/comm/viz', 5)

        for src in self.robots:
            self.status_pubs[src] = self.create_publisher(
                PoseStamped, f'/{src}/status', LINK_QOS)
            for kind, (mtype, qos) in KINDS.items():
                for dst in self.robots:
                    if dst != src:
                        self.pubs[(src, dst, kind)] = self.create_publisher(
                            mtype, f'/{dst}/rx/{src}/{kind}', LINK_QOS)
                self.create_subscription(
                    mtype, f'/{src}/{kind}',
                    lambda msg, s=src, k=kind: self.on_msg(s, k, msg), qos)

        self.create_timer(0.2, self.update_poses)
        self.create_timer(1.0 / max(float(self.p('status_rate')), 0.1),
                          self.publish_status)
        self.create_timer(0.5, self.publish_viz)
        self.create_timer(float(self.p('stats_period')), self.report)
        self.get_logger().info(
            f'comm_link up for {self.robots}: range={self.p("comm_range")} m, '
            f'loss={self.p("loss_prob")}, latency={self.p("latency")} s')

    # ---------------------------------------------------------------- helpers
    def p(self, name):
        # read every time, so `ros2 param set /comm_link comm_range 5.0` works live
        return self.get_parameter(name).value

    def update_poses(self):
        for name in self.robots:
            try:
                t = self.tf_buffer.lookup_transform(
                    'map', f'{name}/base_link', Time())
            except TransformException:
                continue
            tr, q = t.transform.translation, t.transform.rotation
            self.pose[name] = (tr.x, tr.y, q.z, q.w)

    def distance(self, a, b):
        if a not in self.pose or b not in self.pose:
            return None
        return math.hypot(self.pose[a][0] - self.pose[b][0],
                          self.pose[a][1] - self.pose[b][1])

    def stat(self, key):
        if key not in self.stats:
            self.stats[key] = dict(sent=0, delivered=0, drop_range=0,
                                   drop_loss=0, bytes=0, lat_sum=0.0)
        return self.stats[key]

    def later(self, delay, fn):
        """Run fn once after `delay` seconds (this is the link latency)."""
        if delay <= 0.0:
            fn()
            return
        box = []

        def cb():
            box[0].cancel()
            fn()

        box.append(self.create_timer(delay, cb))
        self.dead_timers.append(box[0])

    # ------------------------------------------------------------ the channel
    def on_msg(self, src, kind, msg):
        size = None
        for dst in self.robots:
            if dst == src:
                continue
            key = (src, dst, kind)
            st = self.stat(key)
            st['sent'] += 1
            d = self.distance(src, dst)
            if d is None:               # positions not known yet
                st['drop_range'] += 1
                continue
            status, delay = self.channel.transmit(
                d, float(self.p('comm_range')), float(self.p('loss_prob')),
                float(self.p('latency')), float(self.p('jitter')))
            if status == 'out_of_range':
                st['drop_range'] += 1
                continue
            if status == 'lost':
                st['drop_loss'] += 1
                continue
            if size is None:
                try:
                    size = len(serialize_message(msg))
                except Exception:
                    size = 0
            self.later(delay, lambda k=key, m=msg, sz=size, dl=delay:
                       self.deliver(k, m, sz, dl))

    def deliver(self, key, msg, size, delay):
        self.pubs[key].publish(msg)
        st = self.stat(key)
        st['delivered'] += 1
        st['bytes'] += size
        st['lat_sum'] += delay

    # ----------------------------------------------------------------- status
    def publish_status(self):
        now = self.get_clock().now().to_msg()
        for name, (x, y, qz, qw) in list(self.pose.items()):
            m = PoseStamped()
            m.header.stamp = now
            m.header.frame_id = 'map'
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.orientation.z = qz
            m.pose.orientation.w = qw
            self.status_pubs[name].publish(m)

    # -------------------------------------------------------------------- viz
    def _marker(self, mtype, mid, ns, rgba, scale):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = scale
        m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
        m.lifetime = Duration(sec=2)
        return m

    def publish_viz(self):
        if not self.pose:
            return
        arr = MarkerArray()
        for i, name in enumerate(self.robots):
            if name not in self.pose:
                continue
            x, y = self.pose[name][:2]
            m = self._marker(Marker.SPHERE, i, 'robots',
                             COLORS[i % len(COLORS)] + (1.0,), (0.35, 0.35, 0.35))
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.2
            arr.markers.append(m)
        mid = 100
        rng = float(self.p('comm_range'))
        for i in range(len(self.robots)):
            for j in range(i + 1, len(self.robots)):
                a, b = self.robots[i], self.robots[j]
                d = self.distance(a, b)
                if d is None:
                    continue
                up = d <= rng
                rgba = (0.1, 0.8, 0.1, 1.0) if up else (0.9, 0.1, 0.1, 1.0)
                line = self._marker(Marker.LINE_STRIP, mid, 'link', rgba,
                                    (0.06, 0.0, 0.0))
                for n in (a, b):
                    line.points.append(Point(x=self.pose[n][0],
                                             y=self.pose[n][1], z=0.2))
                arr.markers.append(line)
                txt = self._marker(Marker.TEXT_VIEW_FACING, mid + 1, 'link_text',
                                   (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.5))
                txt.pose.position.x = (self.pose[a][0] + self.pose[b][0]) / 2.0
                txt.pose.position.y = (self.pose[a][1] + self.pose[b][1]) / 2.0
                txt.pose.position.z = 0.8
                txt.text = f'{d:.1f} m  ' + ('LINK UP' if up else 'LINK DOWN')
                arr.markers.append(txt)
                mid += 2
        self.viz_pub.publish(arr)

    # ------------------------------------------------------------------ stats
    def report(self):
        # free the one-shot timers that already fired
        keep = []
        for t in self.dead_timers:
            if t.is_canceled():
                self.destroy_timer(t)
            else:
                keep.append(t)
        self.dead_timers = keep

        period = float(self.p('stats_period'))
        now_s = self.get_clock().now().nanoseconds * 1e-9
        rows = []
        for key in sorted(self.stats):
            src, dst, kind = key
            st = self.stats[key]
            sent, ok = st['sent'], st['delivered']
            pdr = 100.0 * ok / sent if sent else 0.0
            lat = 1000.0 * st['lat_sum'] / ok if ok else 0.0
            kbps = (st['bytes'] - self.prev_bytes.get(key, 0)) * 8.0 / 1000.0 / period
            self.prev_bytes[key] = st['bytes']
            d = self.distance(src, dst)
            rows.append([f'{now_s:.1f}', src, dst, kind,
                         f'{d:.2f}' if d is not None else '', sent, ok,
                         st['drop_range'], st['drop_loss'], f'{pdr:.1f}',
                         st['bytes'], f'{kbps:.2f}', f'{lat:.0f}'])
            if kind == 'map':
                up = d is not None and d <= float(self.p('comm_range'))
                self.get_logger().info(
                    f'[map {src}->{dst}] dist='
                    f'{"n/a" if d is None else f"{d:.1f} m"} '
                    f'link={"UP" if up else "DOWN"} sent={sent} ok={ok} '
                    f'drop(range={st["drop_range"]}, loss={st["drop_loss"]}) '
                    f'PDR={pdr:.0f}% rate={kbps:.1f} kbit/s latency~{lat:.0f} ms')
        self.write_csv(rows)

    def write_csv(self, rows):
        path = self.p('csv_path')
        if not path or not rows:
            return
        try:
            new = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(CSV_HEADER)
                w.writerows(rows)
        except OSError as e:
            self.get_logger().warn(f'cannot write {path}: {e}')


def main():
    rclpy.init()
    node = CommLink()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
