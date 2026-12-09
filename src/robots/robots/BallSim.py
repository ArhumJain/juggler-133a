'''BallSim.py

   Physics for the juggling balls. There is no ROS in here (just numpy)
   so any node can create a BallSim and step it.

   sim = BallSim(num_balls)

      Create the balls. They all start out held at the origin.

   sim.hold(i, p)

      Ball i is held at position p (i.e. it is in a hand).

   sim.throw(i, v)

      Let go of ball i with velocity v. Some noise gets added to v.

   sim.step(dt)

      Move all the balls that are in the air forward by dt.

   All positions and velocities are wrt the same fixed frame, with z up.

'''

import numpy as np
import math

from enum import IntEnum

# The states a ball can be in
class BallStatus(IntEnum):
    HELD = 0        # in a hand
    FLYING = 1      # in the air
    DROPPED = 2     # dropped
    GROUND = 3
    GONE = 4

GRAVITY = np.array([0.0, 0.0, -9.81 / 4])    # a quarter of real gravity so it is easier to watch

def predict_landing(p, v, z_catch) -> tuple[float, np.ndarray] | None:
    """returns (time, position) the ball comes back down to z_catch. None if it won't
       we solve z_catch = z + v_z * t + 0.5 * g * t^2 => determinant < 0 returns None
       determinant >= 0 return the later t if positive, else None
    """
    det = v[2] ** 2 - 4 * GRAVITY[2] * 0.5 * (p[2] - z_catch)
    if det < 0:
        return None

    later_t = (-v[2] - math.sqrt(det)) / GRAVITY[2]
    if later_t < 0:
        return None

    return (later_t, p + v * later_t + 0.5 * GRAVITY * later_t ** 2)

def launch_velocity(p0, pf, T):
    return (pf - p0) / T - 0.5 * GRAVITY * T


class BallSim():
    """This stores the position, velocity and state of every ball, and moves them with step()

    self.p: a num_balls x 3 array, row i is the position of ball i
    self.v: a num_balls x 3 array, row i is the velocity of ball i
    self.state: a list where entry i is the state of ball i
    """
    def __init__(self, num_balls, radius=0.03, vel_noise=0.0, floor_z=-0.035, seed=None, ground_time_limit=1.0):
        """vel_noise is the standard deviation (m/s, for each axis) of the noise added to every throw.
        floor_z is the height of the floor
        Using the same seed gives the same noise every run, None gives different noise every run.
        """
        self.num_balls = num_balls
        self.radius = radius
        self.vel_noise = vel_noise
        self.floor_z = floor_z
        self.rng = np.random.default_rng(seed)

        self.p = np.zeros((num_balls, 3))
        self.v = np.zeros((num_balls, 3))
        self.state = [BallStatus.HELD] * num_balls

        self.restitution = 0.6
        self.floor_friction = 0.8
        self.rest_speed = 0.2

        self.ground_time = np.zeros(num_balls)
        self.ground_time_limit = ground_time_limit

        self.wind = np.zeros(3)
        self.drag = 0.0
        self.gust_strength = 0.0
        self.gust_time = 1.0
        self.gust = np.zeros(3)

    def add_ball(self):
        """Adds one more ball and returns its number. Like the others it starts out held at the origin."""
        self.p = np.vstack([self.p, np.zeros(3)])
        self.v = np.vstack([self.v, np.zeros(3)])
        self.state.append(BallStatus.HELD)
        self.ground_time = np.append(self.ground_time, 0.0)
        self.num_balls += 1
        return self.num_balls - 1

    def hold(self, i, p):
        """Ball i is held at position p. Used for catching a ball, and for moving
        a ball that is already held.
        """
        self.p[i] = p
        self.v[i] = np.zeros(3)
        self.state[i] = BallStatus.HELD

    def throw(self, i, v):
        """Lets go of ball i with velocity v, plus some random noise so that
        the throws are not perfect.
        """
        if self.state[i] != BallStatus.HELD:
            raise Exception(f"Ball {i} is not being held so it can't be thrown")

        noise = self.vel_noise * self.rng.standard_normal(3)
        self.v[i] = v + noise
        self.state[i] = BallStatus.FLYING

    def step(self, dt):
        """Moves every ball that is in the air forward by dt. Balls that are held
        or resting on the floor don't move.
        """
        self.gust[:2] += -self.gust[:2] * (dt/self.gust_time) + self.gust_strength * np.sqrt(2 * dt / self.gust_time) * self.rng.standard_normal(2)

        flying = np.array([int(BallStatus.FLYING) <= s <= int(BallStatus.GROUND) for s in self.state], dtype=bool)
        a = GRAVITY + self.drag * (self.wind + self.gust - self.v)
        self.p[flying] += self.v[flying] * dt + 0.5 * a[flying] * dt**2
        self.v[flying] += a[flying] * dt

        for i in range(self.num_balls):
            if self.state[i] == BallStatus.GROUND:            
                self.ground_time[i] += dt
                if (self.ground_time[i] > self.ground_time_limit):
                    self.state[i] = BallStatus.GONE

            lowest_z = self.floor_z + self.radius
            if self.p[i, 2] <= lowest_z:
                if self.state[i] == BallStatus.FLYING:
                    self.state[i] = BallStatus.DROPPED
                if self.v[i, 2] < 0:
                    depth = lowest_z - self.p[i, 2]
                    v_hit = np.sqrt(max(self.v[i, 2]**2 + 2 * GRAVITY[2] * depth, 0))
                    self.p[i, 2] = lowest_z
                    self.v[i, 2] = self.restitution * v_hit
                    self.v[i, :-1] *= self.floor_friction

                    if self.state[i] == BallStatus.DROPPED and self.v[i, 2] < self.rest_speed:
                        self.state[i] = BallStatus.GROUND
                        self.ground_time[i] = 0

