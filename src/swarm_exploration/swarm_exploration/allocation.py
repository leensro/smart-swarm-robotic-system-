"""Greedy task allocation. No ROS here, so it is easy to test.

A "task" is one frontier (a place the swarm has not explored yet).
Cost of sending robot R to frontier F:

    cost = distance(R, F) - size_weight * (size of F in metres)

so close frontiers are cheap, and big frontiers get a small bonus.

Greedy rule: look at ALL (robot, frontier) pairs, take the cheapest pair, give
that frontier to that robot, remove both from the list, repeat.
A frontier is never given to two robots.
"""
import math

import numpy as np


def cost(robot_xy, frontier, size_weight=0.5, res=0.1):
    x, y, size = frontier
    return math.hypot(x - robot_xy[0], y - robot_xy[1]) - size_weight * size * res


def greedy_assign(robots, frontiers, size_weight=0.5, res=0.1, taken=None, dist_fns=None):
    """robots:    {name: (x, y)}
    frontiers: [(x, y, size_in_cells), ...]
    taken:     {name: frontier_index}  already given (e.g. the peer's announced goal)
    dist_fns:  {name: f(x, y) -> driving distance in m (inf = no way)}. Without it the
               straight-line distance is used (it ignores walls!).

    Returns {name: frontier_index}. A robot gets no entry if nothing is left.
    """
    assign = dict(taken or {})
    used = set(assign.values())
    pairs = []
    for name, xy in robots.items():
        if name in assign:
            continue
        for i, f in enumerate(frontiers):
            if i not in used:
                fn = (dist_fns or {}).get(name)
                if fn is None:
                    pairs.append((cost(xy, f, size_weight, res), name, i))
                else:
                    d = fn(f[0], f[1])
                    if d != float('inf'):          # a frontier behind a wall is not a task
                        pairs.append((d - size_weight * f[2] * res, name, i))
    pairs.sort()                      # ties are broken by robot name, then index
    for _, name, i in pairs:
        if name in assign or i in used:
            continue
        assign[name] = i
        used.add(i)
    return assign


def frontier_near(point, frontiers, radius):
    """Index of the frontier closest to `point` within `radius`, or None."""
    best, best_d = None, radius
    for i, (x, y, _) in enumerate(frontiers):
        d = math.hypot(x - point[0], y - point[1])
        if d <= best_d:
            best, best_d = i, d
    return best


def sweep_goal(data, res, origin, reach, trail, avoid=(), blacklist=(), seen_radius=1.8,
               stride=10, avoid_radius=3.0, black_radius=1.0):
    """No frontier is left, but the target has not been found: it can only be in a place
    that no robot has been close to yet. Pick the nearest (by road) free place that nobody
    has been within `seen_radius` of.

    data: occupancy grid, reach: planner.Reach of this robot, trail: [(x, y)] places where
    the robots have been (both of them), avoid: places the peer is going to,
    blacklist: places that turned out unreachable. Returns (x, y) or None.
    """
    free = (data >= 0) & (data < 35)
    rows, cols = np.nonzero(free[::stride, ::stride])
    if len(rows) == 0:
        return None
    xs = origin[0] + (cols * stride + 0.5) * res
    ys = origin[1] + (rows * stride + 0.5) * res
    pts = np.stack([xs, ys], axis=1)
    keep = np.ones(len(pts), dtype=bool)
    if len(trail):
        tr = np.asarray(trail, dtype=float)
        d = np.sqrt(((pts[:, None, :] - tr[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        keep &= d > seen_radius
    for lst, rad in ((avoid, avoid_radius), (blacklist, black_radius)):
        for p in lst:
            keep &= np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) > rad
    best, best_d = None, float('inf')
    for x, y in pts[keep]:
        dist = reach(float(x), float(y))
        if dist < best_d:
            best, best_d = (float(x), float(y)), dist
    return best


class GoalChooser:
    """The decision logic of one robot's allocator (kept free of ROS so it can be tested).

    update() is called once per cycle. peer_pose / peer_goal are (x, y) or None
    (None = not received, or too old).
    """

    def __init__(self, me, peer, size_weight=0.5, res=0.1, reach_radius=0.6,
                 keep_radius=1.0, claim_radius=1.5, blacklist_radius=1.0,
                 blacklist_time=20.0):
        self.me, self.peer = me, peer
        self.size_weight, self.res = size_weight, res
        self.reach_radius, self.keep_radius = reach_radius, keep_radius
        self.claim_radius = claim_radius
        self.blacklist_radius, self.blacklist_time = blacklist_radius, blacklist_time
        self.goal = None
        self.reached = []                 # [(x, y, time)]
        self.n_assigned = self.n_reached = self.n_conflicts = self.n_explored = 0
        self.n_unreachable = 0
        self.sweep = False                # the current goal is a 'search the unvisited area' goal
        self.n_sweeps = 0
        self.n_no_goal = 0                # cycles with frontiers but none reachable

    def start_sweep(self, goal):
        self.goal, self.sweep = goal, True
        self.n_sweeps += 1
        self.n_assigned += 1

    def give_up(self, t, hold=120.0):
        """The path planner says the goal cannot be reached (no path / stuck).
        Forget it and do not choose that place again for `hold` seconds."""
        if self.goal is None:
            return False
        # same blacklist as "reached", but the entry lives longer
        self.reached.append((self.goal[0], self.goal[1], t + hold - self.blacklist_time))
        self.goal = None
        self.n_unreachable += 1
        return True

    def update(self, t, own, frontiers, peer_pose=None, peer_goal=None, dist_fns=None):
        """Returns a list of event names that happened in this cycle."""
        events = []
        if self.sweep:                    # a search goal: keep it until reached (or given up)
            if self.goal is None:
                self.sweep = False
            elif math.hypot(self.goal[0] - own[0], self.goal[1] - own[1]) < self.reach_radius:
                self.reached.append((self.goal[0], self.goal[1], t))
                self.n_reached += 1
                events.append('reached')
                self.goal, self.sweep = None, False
                return events
            else:
                return events
        # 1) did I arrive?
        if self.goal and math.hypot(self.goal[0] - own[0], self.goal[1] - own[1]) \
                < self.reach_radius:
            self.reached.append((self.goal[0], self.goal[1], t))
            self.n_reached += 1
            events.append('reached')
            self.goal = None
        # 2) is my goal still a frontier?
        if self.goal and frontier_near(self.goal, frontiers, self.keep_radius) is None:
            self.n_explored += 1
            events.append('explored')
            self.goal = None
        # 3) same goal as the peer? the larger name gives way
        if self.goal and peer_goal and self.me > self.peer and math.hypot(
                self.goal[0] - peer_goal[0], self.goal[1] - peer_goal[1]) < self.claim_radius:
            self.n_conflicts += 1
            events.append('conflict')
            self.goal = None
        # 4) choose a new goal (greedy)
        if self.goal is None:
            self.reached = [r for r in self.reached if t - r[2] < self.blacklist_time]
            cand = [f for f in frontiers
                    if all(math.hypot(f[0] - r[0], f[1] - r[1]) > self.blacklist_radius
                           for r in self.reached)]
            robots = {self.me: own}
            taken = {}
            if peer_goal:
                i = frontier_near(peer_goal, cand, self.claim_radius)
                if i is not None:
                    taken[self.peer] = i
            if peer_pose and self.peer not in taken:
                robots[self.peer] = peer_pose
            res = greedy_assign(robots, cand, self.size_weight, self.res, taken, dist_fns)
            if self.me not in res and cand:
                self.n_no_goal += 1
            if self.me in res:
                f = cand[res[self.me]]
                self.goal = (f[0], f[1])
                self.n_assigned += 1
                events.append('assigned')
        return events
