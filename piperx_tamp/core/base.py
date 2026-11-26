"""Abstract interfaces shared by all modules.

Kept small on purpose: each robot-specific implementation (PiperXEnv,
MinkIK, ...) only has to fill these in for the planners and the task layer
to work unchanged.
"""

import enum
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np


class BaseEnvironment(ABC):
    @abstractmethod
    def step(self, n: int = 1): ...

    @abstractmethod
    def reset(self): ...

    @abstractmethod
    def is_collision_free(self, q: np.ndarray) -> bool: ...

    @abstractmethod
    def is_edge_collision_free(self, q1: np.ndarray, q2: np.ndarray) -> bool: ...


class BaseIK(ABC):
    """Position + orientation IK for the TCP site, targets in the world frame."""

    @abstractmethod
    def solve(self, pos: np.ndarray, quat: np.ndarray,
              seed: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Joint solution (ndof,) for one seed, or None."""

    @abstractmethod
    def solve_multi(self, pos: np.ndarray, quat: np.ndarray,
                    seeds: Optional[Sequence[np.ndarray]] = None,
                    max_solutions: int = 4) -> List[np.ndarray]:
        """Distinct solutions from several seeds, nearest to the first seed first."""


class BaseMotionPlanner(ABC):
    @abstractmethod
    def plan(self, start: np.ndarray, goal: np.ndarray) -> Optional[List[np.ndarray]]:
        """Collision-free joint path from start to goal (inclusive), or None."""


class ControllerStatus(enum.Enum):
    IDLE = "idle"
    MOVING = "moving"


class BaseController(ABC):
    @abstractmethod
    def update(self):
        """Called once per physics step, before mj_step."""

    @abstractmethod
    def status(self) -> ControllerStatus: ...

    @abstractmethod
    def stop(self): ...
