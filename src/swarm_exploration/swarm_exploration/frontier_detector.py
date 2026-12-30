"""Frontier detector: one copy runs for each robot, on that robot's merged map.

Publishes
    /<robot>/frontiers         PoseArray, one pose per frontier cluster, biggest first.
                               pose.position.z holds the cluster size in cells
                               (read by task_allocator)
    /<robot>/frontier_markers  MarkerArray for RViz (cells, targets, size labels)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       HistoryPolicy)
from geometry_msgs.msg import Point, Pose, PoseArray
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from .frontiers import find_frontiers, cluster_target

MAP_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class FrontierDetector(Node):
    def __init__(self):
        super().__init__('frontier_detector')
        self.declare_parameter('robot_name', 'robot1')
        self.declare_parameter('color', [0.1, 0.5, 1.0])
        self.declare_parameter('free_threshold', 35)
        self.declare_parameter('occupied_threshold', 65)
        self.declare_parameter('min_cluster_size', 8)   # cells (8 cells = 0.8 m): ignore tiny gaps
        self.declare_parameter('max_labels', 15)
        self.declare_parameter('stats_period', 5.0)
        self.me = self.get_parameter('robot_name').value
        self.color = list(self.get_parameter('color').value)

        self.create_subscription(OccupancyGrid, f'/{self.me}/merged_map',
                                 self.on_map, MAP_QOS)
        self.pose_pub = self.create_publisher(PoseArray, f'/{self.me}/frontiers', 5)
        self.marker_pub = self.create_publisher(
            MarkerArray, f'/{self.me}/frontier_markers', 5)
        self.summary = None
        self.create_timer(float(self.get_parameter('stats_period').value),
                          self.report)
        self.get_logger().info(f'frontier detector for {self.me} '
                               f'(reads /{self.me}/merged_map)')

    def marker(self, mtype, mid, ns, scale, alpha=1.0):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = scale
        m.color = ColorRGBA(r=self.color[0], g=self.color[1], b=self.color[2],
                            a=alpha)
        return m

    def on_map(self, msg):
        h, w = msg.info.height, msg.info.width
        res = msg.info.resolution
        ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
        data = np.array(msg.data, dtype=np.int8).reshape(h, w)

        clusters = find_frontiers(
            data,
            free_thr=int(self.get_parameter('free_threshold').value),
            occ_thr=int(self.get_parameter('occupied_threshold').value),
            min_size=int(self.get_parameter('min_cluster_size').value))
        targets = [cluster_target(c, res, ox, oy) for c in clusters]

        poses = PoseArray()
        poses.header.frame_id = 'map'
        poses.header.stamp = msg.header.stamp
        for x, y, size in targets:
            p = Pose()
            p.position.x, p.position.y = x, y
            p.position.z = float(size)        # cluster size (cells) for the allocator
            p.orientation.w = 1.0
            poses.poses.append(p)
        self.pose_pub.publish(poses)

        arr = MarkerArray()
        clear = Marker()
        clear.header.frame_id = 'map'
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        cells = self.marker(Marker.POINTS, 0, 'frontier_cells',
                            (res * 0.9, res * 0.9, 0.0), 0.7)
        n_cells = 0
        for cluster in clusters:
            for r, c in cluster:
                cells.points.append(Point(x=ox + (c + 0.5) * res,
                                          y=oy + (r + 0.5) * res, z=0.05))
                n_cells += 1
        arr.markers.append(cells)

        spheres = self.marker(Marker.SPHERE_LIST, 1, 'frontier_targets',
                              (0.3, 0.3, 0.3))
        for x, y, _ in targets:
            spheres.points.append(Point(x=x, y=y, z=0.15))
        arr.markers.append(spheres)

        for i, (x, y, size) in enumerate(
                targets[:int(self.get_parameter('max_labels').value)]):
            t = self.marker(Marker.TEXT_VIEW_FACING, 10 + i, 'frontier_labels',
                            (0.0, 0.0, 0.35))
            t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            t.pose.position.x, t.pose.position.y, t.pose.position.z = x, y, 0.6
            t.text = f'#{i} ({size})'
            arr.markers.append(t)
        self.marker_pub.publish(arr)

        self.summary = (len(clusters), n_cells,
                        targets[0] if targets else None)

    def report(self):
        if self.summary is None:
            return
        n, cells, first = self.summary
        big = ''
        if first is not None:
            big = f', biggest at ({first[0]:.1f}, {first[1]:.1f}) with {first[2]} cells'
        self.get_logger().info(
            f'[frontiers {self.me}] {n} clusters, {cells} frontier cells{big}')


def main():
    rclpy.init()
    node = FrontierDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
