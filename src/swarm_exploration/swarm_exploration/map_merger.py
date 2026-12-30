"""Map merger: one copy runs for each robot.

robot1's merger takes
    /robot1/map              robot1's own map
    /robot1/rx/robot2/map    robot2's map AFTER it crossed the wireless link
and publishes /robot1/merged_map.

If the link goes down, the merger keeps using the last peer map it received
(a stale but still useful picture) and reports how old it is.
"""
import csv
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy)
from nav_msgs.msg import OccupancyGrid

from .merge import merge_maps, known_percent

MAP_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
LINK_QOS = QoSProfile(depth=2, history=HistoryPolicy.KEEP_LAST,
                      reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE)
CSV_HEADER = ['sim_time_s', 'robot', 'own_known_percent', 'peer_known_percent',
              'merged_known_percent', 'peer_map_age_s']


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class MapMerger(Node):
    def __init__(self):
        super().__init__('map_merger')
        self.declare_parameter('robot_name', 'robot1')
        self.declare_parameter('peer_name', 'robot2')
        self.declare_parameter('stats_period', 5.0)
        self.declare_parameter('stale_after', 5.0)
        self.declare_parameter('csv_path',
                               os.path.expanduser('~/swarm_merge_stats.csv'))
        self.me = self.get_parameter('robot_name').value
        self.peer_name = self.get_parameter('peer_name').value

        self.local = None
        self.peer = None
        self.peer_stamp = None
        self.dirty = False
        self.last = None
        self.lat_sum = 0.0
        self.lat_n = 0
        self.warned = False

        self.create_subscription(OccupancyGrid, f'/{self.me}/map',
                                 self.on_local, MAP_QOS)
        self.create_subscription(
            OccupancyGrid, f'/{self.me}/rx/{self.peer_name}/map',
            self.on_peer, LINK_QOS)
        self.pub = self.create_publisher(OccupancyGrid,
                                         f'/{self.me}/merged_map', MAP_QOS)
        self.create_timer(1.0, self.merge_and_publish)
        self.create_timer(float(self.get_parameter('stats_period').value),
                          self.report)
        self.get_logger().info(
            f'merger for {self.me}: own map + {self.peer_name} map via the link')

    def on_local(self, msg):
        self.local = msg
        self.dirty = True

    def on_peer(self, msg):
        self.peer = msg
        self.peer_stamp = stamp_seconds(msg.header.stamp)
        now = self.get_clock().now().nanoseconds * 1e-9
        self.lat_sum += max(now - self.peer_stamp, 0.0)   # end-to-end latency
        self.lat_n += 1
        self.dirty = True

    @staticmethod
    def to_array(msg):
        return np.array(msg.data, dtype=np.int8).reshape(msg.info.height,
                                                         msg.info.width)

    @staticmethod
    def same_geometry(a, b):
        ia, ib = a.info, b.info
        return (ia.width == ib.width and ia.height == ib.height
                and abs(ia.resolution - ib.resolution) < 1e-9
                and abs(ia.origin.position.x - ib.origin.position.x) < 1e-9
                and abs(ia.origin.position.y - ib.origin.position.y) < 1e-9)

    def merge_and_publish(self):
        if self.local is None or not self.dirty:
            return
        self.dirty = False
        own = self.to_array(self.local)
        peer = None
        if self.peer is not None:
            if self.same_geometry(self.local, self.peer):
                peer = self.to_array(self.peer)
            elif not self.warned:
                self.warned = True
                self.get_logger().warn('peer map has a different size/origin: ignored')
        merged = merge_maps(own, peer)
        out = OccupancyGrid()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'map'
        out.info = self.local.info
        out.data = merged.reshape(-1).tolist()
        self.pub.publish(out)
        self.last = (own, peer, merged)

    def report(self):
        if self.last is None:
            return
        own, peer, merged = self.last
        now = self.get_clock().now().nanoseconds * 1e-9
        own_k = known_percent(own)
        peer_k = known_percent(peer) if peer is not None else 0.0
        merged_k = known_percent(merged)
        age = (now - self.peer_stamp) if self.peer_stamp is not None else None
        lat = 1000.0 * self.lat_sum / self.lat_n if self.lat_n else 0.0
        note = ''
        if age is None:
            note = '  (no map received from the peer yet)'
        elif age > float(self.get_parameter('stale_after').value):
            note = '  (link down? using the last received peer map)'
        self.get_logger().info(
            f'[merge {self.me}] known: own={own_k:.1f}% peer={peer_k:.1f}% '
            f'merged={merged_k:.1f}% | peer map age='
            f'{"n/a" if age is None else f"{age:.1f} s"} | '
            f'end-to-end latency~{lat:.0f} ms (n={self.lat_n}){note}')
        path = self.get_parameter('csv_path').value
        if path:
            try:
                new = not os.path.exists(path) or os.path.getsize(path) == 0
                with open(path, 'a', newline='') as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(CSV_HEADER)
                    w.writerow([f'{now:.1f}', self.me, f'{own_k:.2f}',
                                f'{peer_k:.2f}', f'{merged_k:.2f}',
                                '' if age is None else f'{age:.1f}'])
            except OSError as e:
                self.get_logger().warn(f'cannot write {path}: {e}')


def main():
    rclpy.init()
    node = MapMerger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
