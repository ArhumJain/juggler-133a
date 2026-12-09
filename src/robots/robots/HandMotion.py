from collections import deque
import numpy as np

from utils.TrajectoryUtils import spline

class HandMotion:
    def __init__(self, p0=np.zeros(3), v0=np.zeros(3)):
        self.p = p0.copy()
        self.v = v0.copy()
        self.goals = deque()

    def then(self, p, v, t):
        self.goals.append((p.copy(), v.copy(), t))

    def go(self, p, v, t):
        self.goals.clear()
        self.goals.append((p.copy(), v.copy(), t))

    def idle(self):
        return not self.goals

    def step(self, t, dt) -> tuple[np.ndarray, np.ndarray]:
        """returns (p, v)"""
        if self.idle():
            self.v = np.zeros(3)
            return (self.p, self.v)

        pg, vg, tg = self.goals[0]
        T = tg - (t - dt)

        if T < dt + 1e-9:
            self.p = pg
            self.v = vg
            self.goals.popleft()
        else:
            self.p, self.v = spline(dt, T, self.p, pg, self.v, vg)

        return self.p, self.v

