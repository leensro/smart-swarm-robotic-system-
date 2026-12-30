"""A* path planning on an occupancy grid. No ROS here, so it is easy to test.

Input is the same grid the other nodes use: int8 array [row=y, col=x],
-1 = unknown, 0..100 = chance of an obstacle.

Steps:
 1. Mark cells as BLOCKED: occupied cells, and unknown cells (we do not drive
    into places we have not seen).
 2. Make the obstacles FATTER (inflate) by the robot radius plus a margin, so the
    robot centre keeps a safe distance from walls.
 3. A*: find the cheapest path over the free cells (8 directions).
 4. Smooth: drop waypoints that are not needed (straight shortcuts that do not
    touch a blocked cell).
"""
import heapq
import math

import numpy as np

SQRT2 = math.sqrt(2.0)
NEIGH8 = [(-1, -1, SQRT2), (-1, 0, 1.0), (-1, 1, SQRT2), (0, -1, 1.0),
          (0, 1, 1.0), (1, -1, SQRT2), (1, 0, 1.0), (1, 1, SQRT2)]


def blocked_map(data, occ_thr=65, inflate_cells=3, unknown_blocked=True):
    """True where the robot centre may NOT go."""
    occ = data >= occ_thr
    if unknown_blocked:
        occ = occ | (data < 0)
    # unknown cells next to nothing are blocked, but only OCCUPIED cells are
    # inflated: otherwise the whole border of the known area would grow inward.
    hard = data >= occ_thr
    blocked = occ.copy()
    h, w = data.shape
    r = int(inflate_cells)
    if r > 0:
        p = np.pad(hard, r)
        grown = np.zeros_like(hard)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r + 1:
                    grown |= p[r + dy:r + dy + h, r + dx:r + dx + w]
        blocked |= grown
    return blocked


def world_to_cell(x, y, res, ox, oy):
    return int(math.floor((y - oy) / res)), int(math.floor((x - ox) / res))


def cell_to_world(row, col, res, ox, oy):
    return ox + (col + 0.5) * res, oy + (row + 0.5) * res


def nearest_free(blocked, cell, max_radius):
    """Closest not-blocked cell to `cell` within max_radius cells, or None."""
    h, w = blocked.shape
    r0, c0 = cell
    if 0 <= r0 < h and 0 <= c0 < w and not blocked[r0, c0]:
        return cell
    best, best_d = None, None
    for r in range(max(0, r0 - max_radius), min(h, r0 + max_radius + 1)):
        for c in range(max(0, c0 - max_radius), min(w, c0 + max_radius + 1)):
            if blocked[r, c]:
                continue
            d = (r - r0) ** 2 + (c - c0) ** 2
            if d <= max_radius ** 2 and (best_d is None or d < best_d):
                best, best_d = (r, c), d
    return best


def astar(blocked, start, goal):
    """start, goal: (row, col), both free. Returns (list of cells, cost) or (None, inf)."""
    h, w = blocked.shape
    gr, gc = goal

    def heur(r, c):                       # octile distance: never too big
        dy, dx = abs(r - gr), abs(c - gc)
        return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)

    g = {start: 0.0}
    parent = {}
    heap = [(heur(*start), 0.0, start)]
    closed = set()
    while heap:
        _, gcur, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1], gcur
        closed.add(cur)
        r, c = cur
        for dr, dc, step in NEIGH8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or blocked[nr, nc]:
                continue
            if dr != 0 and dc != 0 and (blocked[r + dr, c] or blocked[r, c + dc]):
                continue                  # do not cut a corner
            ng = gcur + step
            nxt = (nr, nc)
            if ng < g.get(nxt, float('inf')):
                g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + heur(nr, nc), ng, nxt))
    return None, float('inf')


def distance_field(blocked, start):
    """Dijkstra from `start` (row, col) over the free cells: the real driving distance
    (in cells) to EVERY cell, inf where there is no way. One run answers 'how far is
    each frontier by road?' for all frontiers at once."""
    h, w = blocked.shape
    inf = float('inf')
    dist = [inf] * (h * w)
    flat = blocked.ravel().tolist()
    s0 = start[0] * w + start[1]
    dist[s0] = 0.0
    heap = [(0.0, s0)]
    steps = [(dr, dc, c) for dr, dc, c in NEIGH8]
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        d, i = pop(heap)
        if d > dist[i]:
            continue
        r, c = divmod(i, w)
        for dr, dc, cost in steps:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w:
                j = rr * w + cc
                if flat[j]:
                    continue
                if dr and dc and (flat[r * w + cc] or flat[rr * w + c]):
                    continue                      # no corner cutting (same rule as A*)
                nd = d + cost
                if nd < dist[j]:
                    dist[j] = nd
                    push(heap, (nd, j))
    return np.array(dist, dtype=float).reshape(h, w)


class Reach:
    """Driving distance (metres) from a robot to points of the map, computed lazily
    (only when a robot really has to choose a goal)."""

    def __init__(self, data, res, origin, pos, inflate_cells=3, snap_cells=8):
        self.data, self.res, self.origin = data, res, origin
        self.pos, self.inflate, self.snap = pos, inflate_cells, snap_cells
        self.field = None
        self.blocked = None

    def _build(self):
        ox, oy = self.origin
        h, w = self.data.shape
        blocked = blocked_map(self.data, 65, self.inflate)
        s = world_to_cell(*self.pos, self.res, ox, oy)
        self.field = False
        if 0 <= s[0] < h and 0 <= s[1] < w:
            blocked = free_around_robot(blocked, self.data, s, 65, self.inflate)
            s = nearest_free(blocked, s, self.snap)
            if s is not None:
                self.blocked = blocked
                self.field = distance_field(blocked, s)

    def __call__(self, x, y):
        """Driving distance in metres to (x, y), or inf if it cannot be reached."""
        if self.field is None:
            self._build()
        if self.field is False:
            return float('inf')
        ox, oy = self.origin
        h, w = self.data.shape
        g = world_to_cell(x, y, self.res, ox, oy)
        if not (0 <= g[0] < h and 0 <= g[1] < w):
            return float('inf')
        g = nearest_free(self.blocked, g, self.snap)
        if g is None:
            return float('inf')
        return float(self.field[g]) * self.res


def line_free(blocked, a, b):
    """True if the straight line between cells a and b touches no blocked cell."""
    (r0, c0), (r1, c1) = a, b
    n = max(abs(r1 - r0), abs(c1 - c0))
    if n == 0:
        return not blocked[r0, c0]
    for i in range(n + 1):
        t = i / n
        r = int(round(r0 + (r1 - r0) * t))
        c = int(round(c0 + (c1 - c0) * t))
        if blocked[r, c]:
            return False
    return True


def smooth(blocked, cells):
    """Keep only the corner points; shortcut whenever the straight line is free."""
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not line_free(blocked, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def path_length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def free_around_robot(blocked, data, cell, occ_thr=65, inflate_cells=3):
    """The robot may stand inside a safety margin (close to a wall). Free the margin
    cells around it so it can always leave; real walls and unknown cells stay blocked."""
    h, w = blocked.shape
    hard = (data >= occ_thr) | (data < 0)
    r = inflate_cells + 1
    r0, r1 = max(0, cell[0] - r), min(h, cell[0] + r + 1)
    c0, c1 = max(0, cell[1] - r), min(w, cell[1] + r + 1)
    out = blocked.copy()
    out[r0:r1, c0:c1] = hard[r0:r1, c0:c1]
    return out


def plan(data, res, origin, start_xy, goal_xy, occ_thr=65, inflate_cells=3,
         snap_cells=8, do_smooth=True):
    """Plan from start_xy to goal_xy (metres, map frame).

    Returns a list of (x, y) waypoints (first = start, last = goal) or None.
    The start and goal are moved to the nearest free cell if they sit inside the
    safety margin (a frontier is often right next to a wall).
    """
    ox, oy = origin
    blocked = blocked_map(data, occ_thr, inflate_cells)
    h, w = data.shape
    s = world_to_cell(*start_xy, res, ox, oy)
    g = world_to_cell(*goal_xy, res, ox, oy)
    if not (0 <= s[0] < h and 0 <= s[1] < w and 0 <= g[0] < h and 0 <= g[1] < w):
        return None
    # the robot is where it is: never refuse to leave a cell it already stands in
    blocked = free_around_robot(blocked, data, s, occ_thr, inflate_cells)
    g = nearest_free(blocked, g, snap_cells)
    if g is None:
        return None
    cells, _ = astar(blocked, s, g)
    if cells is None:
        return None
    if do_smooth:
        cells = smooth(blocked, cells)
    return [cell_to_world(r, c, res, ox, oy) for r, c in cells]


def path_is_clear(data, res, origin, path, occ_thr=65, inflate_cells=3):
    """Replanning check: does the path still avoid every blocked cell?"""
    ox, oy = origin
    blocked = blocked_map(data, occ_thr, inflate_cells)
    h, w = data.shape
    cells = [world_to_cell(x, y, res, ox, oy) for x, y in path]
    if cells and 0 <= cells[0][0] < h and 0 <= cells[0][1] < w:
        blocked = free_around_robot(blocked, data, cells[0], occ_thr, inflate_cells)
    for a, b in zip(cells, cells[1:]):
        if not (0 <= a[0] < h and 0 <= a[1] < w and 0 <= b[0] < h and 0 <= b[1] < w):
            return False
        # the first cell is the robot itself: ignore it
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        for i in range(1 if a == cells[0] else 0, n + 1):
            t = i / n if n else 0
            r = int(round(a[0] + (b[0] - a[0]) * t))
            c = int(round(a[1] + (b[1] - a[1]) * t))
            if blocked[r, c]:
                return False
    return True
