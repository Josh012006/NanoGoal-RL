"""Classical (non-learning) controllers for NanoEnv, to use as baselines next to the RL policies.

Every controller maps the SAME observation the RL agent gets to the SAME action ([dv, dtheta] in [-1, 1]),
so a comparison is fair and the Brownian-noise variants of the environment apply to them as well
(with heading_obs="dead_reckoning" they read the dead-reckoned heading, like the policy does).
Only OracleNavigator also reads the map (it is an upper reference, not a competitor with the same sensing).

    ctrl = make_controller("bug2")
    obs, _ = env.reset(seed=s);  ctrl.reset(env, obs, seed=0)
    while not done:  obs, r, term, trunc, info = env.step(ctrl.act(obs))

  greedy      steer straight at the goal at full speed (what a policy that ignores walls does)
  potential   artificial potential field: goal attraction + lidar repulsion (reactive, classic local minima)
  bug2        Bug2 with lidar: go to the goal, follow the wall on a hit, leave on the start-goal line
  run_tumble  bacterial chemotaxis: straight runs, random tumbles whose rate depends on whether the goal
              distance has been decreasing (temporal gradient only) + a bump reflex on walls
  oracle      shortest-path field (Dijkstra on the true map) + lookahead pursuit: a global-planner reference
"""
from collections import deque
import numpy as np

SIZE = 125                 # grid size of NanoEnv
MAX_V = 6.0                # NanoEnv default max_v
V_STEP = 2.0               # dv of an action of 1 (velocity units per step)
TH_STEP = np.pi / 6        # dtheta of an action of 1 (rad per step)
LIDAR_RANGE = 60.0
AGENT_R = 1.2


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Sense:
    """What the controllers extract from an observation (heading as reported by the observation)."""
    def __init__(self, obs):
        self.pos = (np.asarray(obs["agent"], dtype=float) + 1.0) / 2.0 * (SIZE - 1)
        self.dg = np.asarray(obs["delta_goal"], dtype=float) * SIZE            # goal - position (clipped at +-SIZE)
        self.v = float(obs["mvt"][0]) * MAX_V
        # the heading vector is h = (-cos th, sin th) = (mvt[2], mvt[1]); alpha is its angle in the x-y plane
        self.alpha = float(np.arctan2(obs["mvt"][1], obs["mvt"][2]))
        self.d_goal = float(np.hypot(*self.dg))
        self.goal_angle = float(np.arctan2(self.dg[1], self.dg[0]))
        self.lidar = np.asarray(obs["lidar"], dtype=float) * LIDAR_RANGE       # distance from the centre to the wall
        n = len(self.lidar)
        # ray k points at alpha - 2 pi k / n (see _lidar_walls_jit)
        self.ray_angles = self.alpha - 2 * np.pi * np.arange(n) / n

    def clearance_toward(self, angle):
        """Free distance along `angle` (interpolated: min of the two rays that bracket it)."""
        n = len(self.lidar)
        rel = wrap(self.alpha - angle) % (2 * np.pi) / (2 * np.pi) * n       # fractional ray index
        k0 = int(np.floor(rel)) % n
        return float(min(self.lidar[k0], self.lidar[(k0 + 1) % n]))


def steer(s, alpha_des, v_des):
    """Action that turns the heading toward alpha_des and the speed toward v_des."""
    err = wrap(alpha_des - s.alpha)
    dtheta = np.clip(-err / TH_STEP, -1.0, 1.0)      # a larger heading angle alpha is a SMALLER theta
    dv = np.clip((v_des - s.v) / V_STEP, -1.0, 1.0)
    return np.array([dv, dtheta], dtype=np.float32), err


class Controller:
    name = "controller"
    def reset(self, env, obs, seed=0):
        pass
    def act(self, obs):
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────────────────────
class GreedyController(Controller):
    """Turn toward the goal and go: the naive controller. Stops being useful at the first wall."""
    name = "greedy"
    def act(self, obs):
        s = Sense(obs)
        a, err = steer(s, s.goal_angle, MAX_V * max(0.25, np.cos(err_of(s))))
        return a


def err_of(s):
    return wrap(s.goal_angle - s.alpha)


# ─────────────────────────────────────────────────────────────────────────────────────────────
class PotentialFieldController(Controller):
    """Goal attraction (unit vector) + repulsion from every lidar ray closer than d0."""
    name = "potential"
    def __init__(self, d0=8.0, k_rep=0.25):
        self.d0, self.k_rep = d0, k_rep
    def act(self, obs):
        s = Sense(obs)
        force = s.dg / max(s.d_goal, 1e-6)
        for d, ang in zip(s.lidar, s.ray_angles):
            if d < self.d0:
                w = self.d0 / max(d, AGENT_R) - 1.0
                force = force - self.k_rep * w * np.array([np.cos(ang), np.sin(ang)])
        des = float(np.arctan2(force[1], force[0]))
        ahead = s.clearance_toward(s.alpha)
        v_des = MAX_V * np.clip(ahead / 10.0, 0.3, 1.0) * max(0.3, np.cos(wrap(des - s.alpha)))
        return steer(s, des, v_des)[0]


# ─────────────────────────────────────────────────────────────────────────────────────────────
class Bug2Controller(Controller):
    """Bug2 (Lumelsky & Stepanov) with lidar. GO: head to the goal. On a wall within `d_hit` toward the goal:
    remember the hit distance and FOLLOW the wall; go back to GO when back on the start-goal line (the m-line)
    strictly closer to the goal than the hit point and with the way to the goal clear."""
    name = "bug2"
    def __init__(self, d_hit=5.0, d_follow=3.5, k_follow=0.5, eps_line=0.7, side="auto"):
        self.d_hit, self.d_follow, self.k_follow, self.eps_line, self.side = d_hit, d_follow, k_follow, eps_line, side
    def reset(self, env, obs, seed=0):
        s = Sense(obs)
        self.start, self.goal = s.pos.copy(), s.pos + s.dg
        self.state, self.hit_d, self.wall_side, self.t_follow = "go", None, None, 0
    def _line_dist(self, pos):
        u = self.goal - self.start
        return abs(u[0] * (pos[1] - self.start[1]) - u[1] * (pos[0] - self.start[0])) / max(np.hypot(*u), 1e-6)
    def act(self, obs):
        s = Sense(obs)
        c_goal = s.clearance_toward(s.goal_angle)
        if self.state == "go" and c_goal < self.d_hit and c_goal < s.d_goal:
            self.state, self.hit_d, self.t_follow = "follow", s.d_goal, 0
            if self.side == "auto":     # travel toward the more open side: wall on the opposite side
                left_open = s.clearance_toward(s.alpha + np.pi / 2)
                right_open = s.clearance_toward(s.alpha - np.pi / 2)
                self.wall_side = "right" if left_open >= right_open else "left"
            else:
                self.wall_side = self.side
        if self.state == "follow":
            self.t_follow += 1
            if (self.t_follow > 10 and self._line_dist(s.pos) < self.eps_line
                    and s.d_goal < self.hit_d - 1.0 and c_goal > 1.2 * self.d_hit):
                self.state = "go"
        if self.state == "go":
            return steer(s, s.goal_angle, MAX_V * max(0.25, np.cos(wrap(s.goal_angle - s.alpha))))[0]
        # FOLLOW: normal n points to the nearest wall; travel along the tangent, keep d_follow from the wall
        k = int(np.argmin(s.lidar)); d_min, n_ang = s.lidar[k], s.ray_angles[k]
        t_ang = n_ang - np.pi / 2 if self.wall_side == "left" else n_ang + np.pi / 2
        n = np.array([np.cos(n_ang), np.sin(n_ang)]); t = np.array([np.cos(t_ang), np.sin(t_ang)])
        corr = np.clip(self.k_follow * (d_min - self.d_follow), -1.5, 1.5)
        des = t + corr * n
        v_des = MAX_V * np.clip(s.clearance_toward(float(np.arctan2(des[1], des[0]))) / 8.0, 0.35, 1.0)
        return steer(s, float(np.arctan2(des[1], des[0])), v_des)[0]


# ─────────────────────────────────────────────────────────────────────────────────────────────
class RunTumbleController(Controller):
    """Chemotaxis of a bacterium. It only senses a scalar 'concentration' (minus the goal distance), through
    its temporal change over the last `window` steps: if it improved, it tumbles rarely, otherwise often.
    A tumble stops the swimmer, turns it by a random angle (Gaussian, ~E. coli's ~60 deg on average) and restarts. A bump reflex (wall straight
    ahead) forces a tumble toward an open direction."""
    name = "run_tumble"
    def __init__(self, window=10, p_good=0.002, p_bad=0.03, tumble_sigma=1.1, d_bump=4.0):
        self.window, self.p_good, self.p_bad, self.tumble_sigma, self.d_bump = window, p_good, p_bad, tumble_sigma, d_bump
    def reset(self, env, obs, seed=0):
        self.rng = np.random.default_rng(seed)
        self.hist = deque(maxlen=self.window + 1)
        self.target = None            # heading being turned to during a tumble
    def act(self, obs):
        s = Sense(obs)
        self.hist.append(s.d_goal)
        if self.target is None:
            ahead = min(s.clearance_toward(s.alpha), s.clearance_toward(s.alpha + 0.3), s.clearance_toward(s.alpha - 0.3))
            improving = len(self.hist) <= self.window or (self.hist[0] - s.d_goal) > 0.3 * self.window * 0.3 * np.clip(s.d_goal / 12.0, 0.25, 1.0)   # (> 30 % of a straight run's progress)
            if ahead < self.d_bump:
                open_rays = np.flatnonzero(s.lidar > 3 * self.d_bump)
                k = self.rng.choice(open_rays) if len(open_rays) else self.rng.integers(len(s.lidar))
                self.target = float(s.ray_angles[k])
            elif self.rng.random() < (self.p_good if improving else self.p_bad):
                self.target = float(wrap(s.alpha + self.rng.normal(0.0, self.tumble_sigma)))
        if self.target is not None:
            a, err = steer(s, self.target, 0.0)
            if abs(err) < 0.12 and s.v < 0.5:
                self.target = None
            return a
        return steer(s, s.alpha, MAX_V * np.clip(s.d_goal / 12.0, 0.25, 1.0))[0]   # run straight, slower when the signal is strong (close)


# ─────────────────────────────────────────────────────────────────────────────────────────────
class OracleNavigator(Controller):
    """Reference with a global planner: Dijkstra shortest-path field from the goal over the navigable cells of
    the TRUE map (wall clearance >= `nav` cells), then pursuit of the farthest point (up to `lookahead` cells)
    of the path, from the cell the agent is in, that it can reach in a straight line. The clearance margin is
    what keeps the agent (radius 1.2) from snagging on wall corners; when no path exists with the first margin
    of `navs`, the next, smaller one is used. Uses the observation for its own position and heading (so the
    noise affects it)."""
    name = "oracle"
    def __init__(self, navs=(2.3, 1.7, 1.3), goal_r=3.2, lookahead=15):
        self.navs, self.goal_r, self.lookahead = navs, goal_r, lookahead
    def _build(self, topo, goal, nav):
        from scipy.ndimage import distance_transform_edt
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        N = topo.shape[0]
        free = topo == 0
        edt = distance_transform_edt(np.pad(free, 1, constant_values=False))[1:-1, 1:-1]
        ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        src = (np.hypot(ii + 0.5 - goal[0], jj + 0.5 - goal[1]) <= self.goal_r) & free
        ok = ((edt >= nav) | src) & free
        idx = ii * N + jj
        rows, cols, w = [], [], []
        for di, dj, c in [(-1, 0, 1.), (1, 0, 1.), (0, -1, 1.), (0, 1, 1.), (-1, -1, 2**.5), (-1, 1, 2**.5), (1, -1, 2**.5), (1, 1, 2**.5)]:
            a0, a1 = max(0, -di), N - max(0, di); b0, b1 = max(0, -dj), N - max(0, dj)
            m = ok[a0:a1, b0:b1] & ok[a0 + di:a1 + di, b0 + dj:b1 + dj]
            rows.append(idx[a0:a1, b0:b1][m]); cols.append(idx[a0 + di:a1 + di, b0 + dj:b1 + dj][m]); w.append(np.full(m.sum(), c))
        g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(N * N, N * N)).tocsr()
        srcs = np.flatnonzero(src.ravel())
        if len(srcs) == 0:
            srcs = np.array([int(goal[0]) * N + int(goal[1])])
        dist, pred, _ = dijkstra(g, directed=False, indices=srcs, min_only=True, return_predecessors=True)
        return N, dist, pred, ok, edt
    def reset(self, env, obs, seed=0):
        e = env.unwrapped
        topo = np.asarray(e._vessel_topology)
        goal = np.asarray(e._target_location, dtype=float)
        start = (np.asarray(obs["agent"], dtype=float) + 1.0) / 2.0 * (SIZE - 1)
        for nav in self.navs:
            self.N, self.dist, self.pred, self.ok, self.edt = self._build(topo, goal, nav)
            self.los_clear = nav - 0.1
            if self._nearest_reachable(self._cell(start)) is not None:
                break
    def _cell(self, pos):
        return int(np.clip(np.floor(pos[0]), 0, self.N - 1)), int(np.clip(np.floor(pos[1]), 0, self.N - 1))
    def _nearest_reachable(self, c):
        """The agent can sit in a cell that is not in the navigable mask (near a wall): take the closest one that is."""
        i, j = c
        if np.isfinite(self.dist[i * self.N + j]):
            return c
        for r in range(1, 8):
            best = None
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    a, b = i + di, j + dj
                    if 0 <= a < self.N and 0 <= b < self.N and np.isfinite(self.dist[a * self.N + b]):
                        d = self.dist[a * self.N + b] + np.hypot(di, dj)
                        if best is None or d < best[0]:
                            best = (d, (a, b))
            if best is not None:
                return best[1]
        return None
    def _clear_line(self, p, q):
        """Straight segment p -> q stays at least `los_clear` from every wall (EDT sampled every 0.5 cell)."""
        n = max(2, int(np.hypot(*(q - p)) / 0.5))
        for t in np.linspace(0.0, 1.0, n):
            x, y = p + t * (q - p)
            i, j = int(np.clip(np.floor(x), 0, self.N - 1)), int(np.clip(np.floor(y), 0, self.N - 1))
            if self.edt[i, j] < self.los_clear:
                return False
        return True
    def act(self, obs):
        s = Sense(obs)
        c = self._nearest_reachable(self._cell(s.pos))
        target = None
        if c is not None:
            node = c[0] * self.N + c[1]
            nodes = []
            for _ in range(self.lookahead):
                nxt = self.pred[node]
                if nxt < 0:
                    break
                node = nxt
                nodes.append(np.array([node // self.N + 0.5, node % self.N + 0.5]))
            for q in reversed(nodes):                 # the farthest point of the path that can be reached in a straight line
                if self._clear_line(s.pos, q):
                    target = q
                    break
            if target is None and nodes:
                target = nodes[0]
        if target is None or s.d_goal < 6.0:
            des = s.goal_angle
        else:
            des = float(np.arctan2(target[1] - s.pos[1], target[0] - s.pos[0]))
        return steer(s, des, MAX_V * max(0.3, np.cos(wrap(des - s.alpha))))[0]


BASELINES = {
    "greedy": GreedyController,
    "potential": PotentialFieldController,
    "bug2": Bug2Controller,
    "run_tumble": RunTumbleController,
    "oracle": OracleNavigator,
}

def make_controller(name, **kw):
    if name not in BASELINES:
        raise ValueError(f"Unknown controller {name!r}; choose among {sorted(BASELINES)}.")
    return BASELINES[name](**kw)
