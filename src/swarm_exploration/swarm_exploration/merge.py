"""Merge two occupancy grids that share the same frame and geometry. No ROS here.

Maps use the ROS convention: -1 = unknown, 0..100 = probability of occupied.

Rules, cell by cell:
  * known in only one map  -> take that value
  * known in both maps     -> add the evidence of both robots (log-odds sum)
  * unknown in both        -> stays unknown
"""
import numpy as np


def _logodds(values):
    p = np.clip(values.astype(np.float32) / 100.0, 0.01, 0.99)
    return np.log(p / (1.0 - p))


def merge_maps(a, b=None, l_limit=4.0):
    """a, b: int8 arrays of the same shape. b may be None (nothing received yet)."""
    if b is None:
        return a.copy()
    out = np.full(a.shape, -1, dtype=np.int8)
    ka = a >= 0
    kb = b >= 0
    only_a = ka & ~kb
    only_b = kb & ~ka
    both = ka & kb
    out[only_a] = a[only_a]
    out[only_b] = b[only_b]
    if both.any():
        l = np.clip(_logodds(a[both]) + _logodds(b[both]), -l_limit, l_limit)
        out[both] = np.round(100.0 / (1.0 + np.exp(-l))).astype(np.int8)
    return out


def known_percent(arr):
    return 100.0 * float((arr >= 0).mean())
