"""Pure-numpy occupancy grid (log-odds). No ROS here, so it is easy to test."""
import numpy as np


class OccupancyGrid2D:
    def __init__(self, size_m=20.0, resolution=0.1, origin=(-10.0, -10.0),
                 l_free=-0.3, l_occ=1.0, l_min=-4.0, l_max=4.0):
        self.res = resolution
        self.ox, self.oy = origin
        self.n = int(round(size_m / resolution))
        self.l_free, self.l_occ = l_free, l_occ
        self.l_min, self.l_max = l_min, l_max
        self.logodds = np.zeros((self.n, self.n), dtype=np.float32)  # [row=y, col=x]
        self.seen = np.zeros((self.n, self.n), dtype=bool)

    def _cells(self, xs, ys):
        ix = np.floor((xs - self.ox) / self.res).astype(int)
        iy = np.floor((ys - self.oy) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix, iy, ok

    def integrate_scan(self, x, y, yaw, ranges, angle_min, angle_inc,
                       range_min, range_max):
        ranges = np.asarray(ranges, dtype=float)
        angles = yaw + angle_min + np.arange(len(ranges)) * angle_inc
        step = self.res * 0.5
        occ_flat = []
        for a, r in zip(angles, ranges):
            hit = np.isfinite(r) and range_min <= r < range_max - 1e-3
            if np.isfinite(r):
                r = min(r, range_max)
            else:
                r = range_max
            if r < range_min:
                continue
            c, s = np.cos(a), np.sin(a)
            # for a hit, stop free-marking one cell before the wall so small
            # pose errors do not erase the wall
            r_free = max(r - self.res, 0.0) if hit else r
            ts = np.arange(0.0, r_free, step)
            ix, iy, ok = self._cells(x + ts * c, y + ts * s)
            flat = np.unique(iy[ok] * self.n + ix[ok])
            if hit:
                ex, ey, eok = self._cells(np.array([x + r * c]), np.array([y + r * s]))
                if eok[0]:
                    end = int(ey[0] * self.n + ex[0])
                    flat = flat[flat != end]
                    occ_flat.append(end)
            if flat.size:
                self.logodds.flat[flat] += self.l_free
                self.seen.flat[flat] = True
        if occ_flat:
            occ = np.array(occ_flat)
            np.add.at(self.logodds.reshape(-1), occ, self.l_occ)
            self.seen.flat[occ] = True
        np.clip(self.logodds, self.l_min, self.l_max, out=self.logodds)

    def to_ros_data(self):
        """int8 array: -1 unknown, 0..100 occupancy probability."""
        p = 1.0 / (1.0 + np.exp(-self.logodds))
        data = np.round(p * 100.0).astype(np.int8)
        data[~self.seen] = -1
        return data.reshape(-1)

    def coverage(self):
        return float(self.seen.sum()) / float(self.seen.size)
