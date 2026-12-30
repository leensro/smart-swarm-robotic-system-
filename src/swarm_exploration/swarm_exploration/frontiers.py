"""Frontier detection on an occupancy grid. No ROS here.

A frontier cell is a FREE cell that touches an UNKNOWN cell: it is the border
between what the robot knows and what it has not seen yet.

Detail that matters: mapping leaves a thin strip of unknown cells right in front
of every wall (the free-space marking stops one cell before the wall). Those
cells touch an occupied cell, so they are ignored; otherwise every wall would
look like a frontier.
"""
from collections import deque

import numpy as np

NEIGH8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def any_neighbor(mask):
    """True where at least one of the 8 neighbours is True."""
    h, w = mask.shape
    p = np.pad(mask, 1)
    out = np.zeros_like(mask)
    for dy, dx in NEIGH8:
        out |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def find_frontiers(data, free_thr=35, occ_thr=65, min_size=5):
    """data: int8 array [row=y, col=x]. Returns a list of clusters, biggest first.

    Each cluster is a list of (row, col) frontier cells (8-connected).
    """
    unknown = data < 0
    occupied = data >= occ_thr
    free = (data >= 0) & (data < free_thr)
    real_unknown = unknown & ~any_neighbor(occupied)
    frontier = free & any_neighbor(real_unknown)

    pts = set(map(tuple, np.argwhere(frontier).tolist()))
    clusters = []
    while pts:
        start = pts.pop()
        comp = [start]
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            for dr, dc in NEIGH8:
                n = (r + dr, c + dc)
                if n in pts:
                    pts.remove(n)
                    comp.append(n)
                    queue.append(n)
        if len(comp) >= min_size:
            clusters.append(comp)
    clusters.sort(key=len, reverse=True)
    return clusters


def cluster_target(cluster, res, ox, oy):
    """(x, y, size) in metres: the cluster cell closest to the cluster centre.

    Using a real frontier cell (not the plain average) guarantees the point is on
    free space, so a robot can drive there.
    """
    mr = sum(p[0] for p in cluster) / len(cluster)
    mc = sum(p[1] for p in cluster) / len(cluster)
    best = min(cluster, key=lambda p: (p[0] - mr) ** 2 + (p[1] - mc) ** 2)
    return (ox + (best[1] + 0.5) * res, oy + (best[0] + 0.5) * res, len(cluster))
