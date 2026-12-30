"""Path follower and navigator. No ROS here, so it is easy to test.

PathFollower  = "how do I drive along a list of points?"  (pure pursuit)
Navigator     = PathFollower + the planner + the re-planning rules:
                  * a new goal        -> plan a path (A*)
                  * the path is blocked by something new on the map -> plan again
                  * no movement for a long time (stuck) -> plan again, and if it
                    happens again give up on that goal
                  * no path at all     -> say "unreachable" (the allocator picks
                    another goal)

Pure pursuit in one sentence: look at a point on the path a little way AHEAD of
the robot (the "look-ahead point") and steer towards it. As the robot moves, the
point moves along the path, so the robot follows the path smoothly.
"""
import math

from . import planner


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def safety_filter(v, w, front, left, right, stop=0.22, slow=0.45, back=0.14,
                  slow_v=0.10, turn_w=0.6, back_v=-0.08):
    """Last line of defence, using the LiDAR only (it does not trust the map or the pose).

    front / left / right = the closest obstacle (metres) in the sector in front of the
    robot / on its left / on its right (None = no scan).
    Returns (v, w, active):
      * something closer than `back`   -> drive backwards a little
      * something closer than `stop`   -> do not drive forward, turn towards the freer side
      * something closer than `slow`   -> drive slowly
    """
    if front is None:
        return v, w, False
    if front < back:
        return back_v, 0.0, True
    if v > 0 and front < stop:
        l = left if left is not None else 9.0
        r = right if right is not None else 9.0
        return 0.0, (turn_w if l >= r else -turn_w), True
    if v > 0 and front < slow:
        return min(v, slow_v), w, False
    return v, w, False


class PathFollower:
    def __init__(self, v_max=0.25, w_max=0.9, lookahead=0.5, goal_tol=0.35,
                 k_w=1.8, turn_in_place=0.9, slow_dist=0.8):
        self.v_max, self.w_max = v_max, w_max
        self.lookahead, self.goal_tol = lookahead, goal_tol
        self.k_w, self.turn_in_place, self.slow_dist = k_w, turn_in_place, slow_dist
        self.pts = []
        self.seg = 0                      # the robot is on segment pts[seg] -> pts[seg+1]

    def set_path(self, pts):
        self.pts = list(pts)
        self.seg = 0

    def remaining(self, x, y):
        """The part of the path that is still ahead, starting at the robot."""
        if not self.pts:
            return []
        return [(x, y)] + self.pts[self.seg + 1:]

    def _project(self, x, y):
        """Closest point on the current segment: (px, py, t) with t in 0..1."""
        (ax, ay), (bx, by) = self.pts[self.seg], self.pts[self.seg + 1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else clip(((x - ax) * dx + (y - ay) * dy) / L2, 0.0, 1.0)
        return ax + t * dx, ay + t * dy, t

    def step(self, x, y, yaw):
        """Returns (v, w, arrived)."""
        if len(self.pts) < 2:
            return 0.0, 0.0, True
        gx, gy = self.pts[-1]
        d_goal = math.hypot(gx - x, gy - y)
        if d_goal < self.goal_tol:
            return 0.0, 0.0, True
        # move on to the next segment when we are at the end of this one
        while self.seg < len(self.pts) - 2:
            _, _, t = self._project(x, y)
            if t < 1.0:
                break
            self.seg += 1
        px, py, _ = self._project(x, y)
        # look-ahead point: walk `lookahead` metres along the path from (px, py)
        lx, ly, left, i = px, py, self.lookahead, self.seg
        while True:
            bx, by = self.pts[i + 1]
            seg_len = math.hypot(bx - lx, by - ly)
            if seg_len >= left or i == len(self.pts) - 2:
                f = 1.0 if seg_len == 0 else min(1.0, left / seg_len)
                lx, ly = lx + f * (bx - lx), ly + f * (by - ly)
                break
            left -= seg_len
            lx, ly = bx, by
            i += 1
        alpha = wrap(math.atan2(ly - y, lx - x) - yaw)      # heading error
        if abs(alpha) > self.turn_in_place:                  # facing the wrong way: turn first
            return 0.0, clip(self.k_w * alpha, -self.w_max, self.w_max), False
        v = self.v_max * max(0.15, math.cos(alpha))
        v = min(v, max(0.06, self.v_max * d_goal / self.slow_dist))   # slow down at the goal
        w = clip(self.k_w * alpha, -self.w_max, self.w_max)
        return v, w, False


class Navigator:
    def __init__(self, inflate_cells=2, occ_thr=65, check_period=1.0,
                 retry_period=2.0, stuck_time=8.0, goal_change=0.5, **follower_kw):
        self.inflate, self.occ_thr = inflate_cells, occ_thr
        self.check_period, self.retry_period = check_period, retry_period
        self.stuck_time, self.goal_change = stuck_time, goal_change
        self.follower = PathFollower(**follower_kw)
        self.data = self.res = self.origin = None
        self.goal = None
        self.path = None
        self.arrived = False
        self.last_check = self.last_try = -1e9
        self.ref = None                   # (t, x, y, yaw) for stuck detection
        self.stuck_on_goal = 0
        self.n_plans = self.n_replans = self.n_unreachable = self.n_stuck = 0
        self.n_arrived = 0

    def set_map(self, data, res, origin):
        self.data, self.res, self.origin = data, res, origin

    def set_goal(self, goal, t=0.0):
        """goal = (x, y) or None. A goal within `goal_change` of the old one is the same goal."""
        if goal is None:
            self.goal = None
            self.path = None
            return
        if self.goal and math.hypot(goal[0] - self.goal[0], goal[1] - self.goal[1]) \
                < self.goal_change:
            return
        self.goal = goal
        self.path = None
        self.arrived = False
        self.stuck_on_goal = 0
        self.ref = None
        self.last_try = -1e9

    def _plan(self, t, x, y, why):
        self.last_try = t
        p = planner.plan(self.data, self.res, self.origin, (x, y), self.goal,
                         occ_thr=self.occ_thr, inflate_cells=self.inflate)
        if p is None or len(p) < 2:
            return None
        self.path = p
        self.follower.set_path(p)
        self.ref = None
        if why == 'new':
            self.n_plans += 1
        else:
            self.n_replans += 1
        return p

    def step(self, t, x, y, yaw):
        """Called ~10-20 times a second. Returns (v, w, events)."""
        events = []
        if self.goal is None or self.data is None:
            return 0.0, 0.0, events

        # 1) no path yet: plan one (retry every few seconds when the map is the problem)
        if self.path is None:
            if t - self.last_try < self.retry_period:
                return 0.0, 0.0, events
            if self._plan(t, x, y, 'new') is None:
                self.n_unreachable += 1
                events.append('unreachable')
                self.goal = None
                return 0.0, 0.0, events
            events.append('planned')

        # 2) once a second: is the path still free on the newest map?
        elif t - self.last_check >= self.check_period and not self.arrived:
            self.last_check = t
            if not planner.path_is_clear(self.data, self.res, self.origin,
                                         self.follower.remaining(x, y),
                                         self.occ_thr, self.inflate):
                if self._plan(t, x, y, 'replan') is None:
                    self.n_unreachable += 1
                    events.append('unreachable')
                    self.goal = None
                    self.path = None
                    return 0.0, 0.0, events
                events.append('replanned')

        # 3) stuck? (no real movement for a long time)
        if self.path is not None and not self.arrived:
            if self.ref is None:
                self.ref = (t, x, y, yaw)
            t0, x0, y0, yaw0 = self.ref
            if t - t0 >= self.stuck_time:
                moved = math.hypot(x - x0, y - y0)
                turned = abs(wrap(yaw - yaw0))
                if moved < 0.10 and turned < 0.3:
                    self.n_stuck += 1
                    self.stuck_on_goal += 1
                    events.append('stuck')
                    if self.stuck_on_goal >= 2 or self._plan(t, x, y, 'replan') is None:
                        self.n_unreachable += 1
                        events.append('unreachable')
                        self.goal = None
                        self.path = None
                        return 0.0, 0.0, events
                    events.append('replanned')
                self.ref = (t, x, y, yaw)

        # 4) drive
        if self.path is None:
            return 0.0, 0.0, events
        v, w, arrived = self.follower.step(x, y, yaw)
        if arrived and not self.arrived:
            self.arrived = True
            self.n_arrived += 1
            events.append('arrived')
        return v, w, events
