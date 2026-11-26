"""RRT* in joint space (ported from TAMPanda, generic in the number of joints).

Like the TAMPanda version it stops at the first connection to the goal
(rewiring still shortens the tree up to that point); shortcut smoothing is
applied afterwards by the caller.  Nearest/near queries are vectorised.
"""

from typing import List, Optional

import numpy as np

from piperx_tamp.core.base import BaseMotionPlanner


class RRTStar(BaseMotionPlanner):
    def __init__(self, env, max_iterations: int = 3000, step_size: float = 0.25,
                 search_radius: float = 0.6, goal_sample_rate: float = 0.15,
                 goal_threshold: float = 0.25, rng: Optional[np.random.Generator] = None):
        self.env = env
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.search_radius = search_radius
        self.goal_sample_rate = goal_sample_rate
        self.goal_threshold = goal_threshold
        self.rng = rng or np.random.default_rng()
        self.lower, self.upper = env.lower, env.upper

    def _steer(self, a, b):
        d = b - a
        n = np.linalg.norm(d)
        return b.copy() if n <= self.step_size else a + d * (self.step_size / n)

    def plan(self, start, goal, max_iterations: Optional[int] = None) -> Optional[List[np.ndarray]]:
        env = self.env
        if not (env.is_collision_free(start) and env.is_collision_free(goal)):
            return None
        dof = len(start)
        cap = (max_iterations or self.max_iterations) + 2
        nodes = np.zeros((cap, dof))
        cost = np.zeros(cap)
        parent = np.full(cap, -1)
        nodes[0] = start
        n = 1

        for _ in range(max_iterations or self.max_iterations):
            sample = goal if self.rng.random() < self.goal_sample_rate else \
                self.rng.uniform(self.lower, self.upper)
            dist = np.linalg.norm(nodes[:n] - sample, axis=1)
            i_near = int(np.argmin(dist))
            new = self._steer(nodes[i_near], sample)
            if not env.is_edge_collision_free(nodes[i_near], new):
                continue

            # choose parent among near nodes
            radius = min(self.search_radius,
                         self.search_radius * (np.log(n + 1) / (n + 1)) ** (1.0 / dof) * 3)
            d_new = np.linalg.norm(nodes[:n] - new, axis=1)
            near = np.flatnonzero(d_new < max(radius, self.step_size * 1.01))
            best, best_cost = i_near, cost[i_near] + d_new[i_near]
            for j in near[np.argsort(cost[near] + d_new[near])]:
                c = cost[j] + d_new[j]
                if c >= best_cost:
                    break
                if env.is_edge_collision_free(nodes[j], new):
                    best, best_cost = j, c
                    break
            k = n
            nodes[k], cost[k], parent[k] = new, best_cost, best
            n += 1

            # rewire
            for j in near:
                c = best_cost + d_new[j]
                if c < cost[j] and env.is_edge_collision_free(new, nodes[j]):
                    delta = cost[j] - c
                    parent[j] = k
                    # propagate the improvement to the subtree
                    stack = [j]
                    while stack:
                        x = stack.pop()
                        cost[x] -= delta
                        stack.extend(np.flatnonzero(parent[:n] == x).tolist())

            if np.linalg.norm(new - goal) < self.goal_threshold and \
                    env.is_edge_collision_free(new, goal):
                nodes[n], parent[n] = goal, k
                return self._extract(nodes, parent, n)
        return None

    @staticmethod
    def _extract(nodes, parent, i) -> List[np.ndarray]:
        path = []
        while i >= 0:
            path.append(nodes[i].copy())
            i = parent[i]
        return path[::-1]
