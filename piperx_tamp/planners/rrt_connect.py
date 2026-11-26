"""Bidirectional RRT-Connect (Kuffner & LaValle 2000) in joint space."""

from typing import List, Optional

import numpy as np

from piperx_tamp.core.base import BaseMotionPlanner


class _Tree:
    def __init__(self, root, cap):
        self.nodes = np.zeros((cap, len(root)))
        self.parent = np.full(cap, -1)
        self.nodes[0] = root
        self.n = 1

    def nearest(self, q) -> int:
        return int(np.argmin(np.linalg.norm(self.nodes[:self.n] - q, axis=1)))

    def add(self, q, parent) -> int:
        if self.n >= len(self.nodes):
            self.nodes = np.vstack([self.nodes, np.zeros_like(self.nodes)])
            self.parent = np.concatenate([self.parent, np.full(len(self.parent), -1)])
        self.nodes[self.n], self.parent[self.n] = q, parent
        self.n += 1
        return self.n - 1

    def branch(self, i) -> List[np.ndarray]:
        out = []
        while i >= 0:
            out.append(self.nodes[i].copy())
            i = self.parent[i]
        return out


class RRTConnect(BaseMotionPlanner):
    def __init__(self, env, max_iterations: int = 3000, step_size: float = 0.25,
                 rng: Optional[np.random.Generator] = None):
        self.env = env
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.rng = rng or np.random.default_rng()

    def _extend(self, tree: _Tree, q):
        """One step from the nearest node towards q: ('reached'|'advanced'|'trapped', index)."""
        i = tree.nearest(q)
        a = tree.nodes[i]
        d = q - a
        dist = np.linalg.norm(d)
        new = q.copy() if dist <= self.step_size else a + d * (self.step_size / dist)
        if not self.env.is_edge_collision_free(a, new):
            return "trapped", i
        j = tree.add(new, i)
        return ("reached" if dist <= self.step_size else "advanced"), j

    def _connect(self, tree: _Tree, q):
        while True:
            state, j = self._extend(tree, q)
            if state != "advanced":
                return state, j

    def plan(self, start, goal, max_iterations: Optional[int] = None) -> Optional[List[np.ndarray]]:
        env = self.env
        if not (env.is_collision_free(start) and env.is_collision_free(goal)):
            return None
        a, b = _Tree(start, 1024), _Tree(goal, 1024)
        a_is_start = True
        for _ in range(max_iterations or self.max_iterations):
            sample = self.rng.uniform(env.lower, env.upper)
            state, i = self._extend(a, sample)
            if state != "trapped":
                state_b, j = self._connect(b, a.nodes[i])
                if state_b == "reached":
                    pa, pb = a.branch(i)[::-1], b.branch(j)
                    path = pa + pb[1:]
                    return path if a_is_start else path[::-1]
            a, b = b, a
            a_is_start = not a_is_start
        return None
