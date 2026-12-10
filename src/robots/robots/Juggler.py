'''Juggler.py

   Runs the juggling: keeps the balls (BallSim), says where the two palms
   should go (HandMotion), and decides who catches what and when to throw.
   No ROS in here.

   Every cycle:

      targets = juggler.plan(t)       desired (p, v) of each palm
      ... move the robot ...
      juggler.advance(t, palms)       palms = actual (p, v) of each palm

   Hand 0 is the left hand, hand 1 is the right hand.

'''

import itertools
import numpy as np

from robots.BallSim     import BallSim, BallStatus, launch_velocity, predict_landing
from robots.HandMotion  import HandMotion


class Juggler:
    def __init__(self, p_home, num_balls=3, dt=0.01, seed=0):
        self.p_home = np.array(p_home, dtype=float)     # 2 x 3, where each palm rests
        self.z_catch = self.p_home[:, 2].mean()         # balls are caught at this height
        self.dt = dt
        self.num_balls = num_balls

        self.sim = BallSim(num_balls, seed=seed)
        self.rng = self.sim.rng
        self.hands = [HandMotion(p) for p in self.p_home]

        # settings, all of these can be changed while it is running
        self.flight_min = 1.2       # time in the air is picked between these two
        self.flight_max = 1.2
        self.side_spread = 0.0      # how far from the other hand a throw can be aimed
        self.hold_time = 0.3        # usual time from a catch to the next throw
        self.min_hold = 0.2         # the quickest a hand can get rid of a ball
        self.stroke_time = 0.1      # length of the wind up (and of the follow through)
        self.catch_radius = 0.08
        self.reach = 0.65           # how far from its rest position a hand will go
        self.hand_speed = 2.0
        self.margin = 0.05          # spare time wanted before a throw is allowed
        self.respawn = False         # whether dropped balls come back
        self.look_ahead = 4         # how many of the balls coming down get planned for

        self.held = [None, None]        # ball in each hand
        self.release = [None, None]     # cycle at which each hand lets go
        self.thrown = [None, None]      # (ball, landing time, landing point) of a throw that is
                                        # planned but hasn't left the hand yet
        self.landings = []              # same thing for every ball in the air, earliest first
        self.catcher = {}               # ball -> hand going for it, None if neither can
        self.why = {}                   # ball -> why neither can
        self.missed = set()             # balls that fell past the hands
        self.waiting = list(range(num_balls))   # balls not in play yet
        self.last_feed = (-1000, 1)     # (cycle, hand) of the last ball handed in
        self.events = []                # (t, what, ball, hand, extra)

        for i in range(self.sim.num_balls):
            self.sim.state[i] = BallStatus.GONE

    def plan(self, t):
        """desired (p, v) of each palm at time t"""
        return [hand.step(t, self.dt) for hand in self.hands]

    def advance(self, t, palms):
        n = round(t / self.dt)
        self.sim.step(self.dt)
        self.carry(t, n, palms)
        self.catch(t, palms)
        self.pick_up()
        self.predict(t)
        self.assign(t)
        self.feed(t, n, palms)
        for h in (0, 1):
            if self.held[h] is not None and self.release[h] is None:
                self.plan_throw(h, t, n)
        self.move_hands(t)

    def carry(self, t, n, palms):
        """held balls go with the palm, and leave with its velocity when it is time"""
        for h in (0, 1):
            i = self.held[h]
            if i is None:
                continue
            p, v = palms[h]
            self.sim.hold(i, p)
            if self.release[h] is not None and n >= self.release[h]:
                self.sim.throw(i, v)
                self.held[h] = self.release[h] = self.thrown[h] = None
                self.events.append((t, 'throw', i, h, np.array(v)))

    def catch(self, t, palms):
        for i in range(self.sim.num_balls):
            if self.sim.state[i] != BallStatus.FLYING or i in self.missed:
                continue
            if self.sim.v[i, 2] >= 0:
                continue

            dist = [np.linalg.norm(self.sim.p[i] - palms[h][0]) for h in (0, 1)]
            for h in sorted((0, 1), key=lambda h: dist[h]):
                # caught once it is close and has stopped getting closer
                r = self.sim.p[i] - palms[h][0]
                w = self.sim.v[i] - palms[h][1]
                if self.held[h] is None and dist[h] < self.catch_radius and r @ w >= 0:
                    self.sim.hold(i, palms[h][0])
                    self.held[h] = i
                    self.hands[h].go(self.hands[h].p, np.zeros(3), t)
                    self.catcher.pop(i, None)
                    self.events.append((t, 'catch', i, h, dist[h]))
                    break
            else:
                if self.sim.p[i, 2] < self.z_catch - self.catch_radius:
                    h = self.catcher.pop(i, None)
                    if h is None:
                        reason = self.why.get(i, 'out of reach')
                    elif self.held[h] is not None:
                        reason = 'hand occupied'
                    else:
                        reason = 'missed'
                    self.missed.add(i)
                    self.events.append((t, 'drop', i, h, reason))

    def pick_up(self):
        """a dropped ball that has disappeared off the floor goes back in the queue"""
        for i in list(self.missed):
            if self.sim.state[i] == BallStatus.GONE and self.respawn:
                self.missed.remove(i)
                if i < self.num_balls:      # balls that were shot at the robot don't come back
                    self.waiting.append(i)

    def shoot(self):
        """Fires another ball at the robot from 2m in front. It comes down somewhere
        around the hands, sometimes too far out to reach.
        """
        # use a shot ball that has gone again if there is one, otherwise make a new ball
        for i in range(self.num_balls, self.sim.num_balls):
            if self.sim.state[i] == BallStatus.GONE:
                break
        else:
            i = self.sim.add_ball()
        self.missed.discard(i)

        middle = self.p_home.mean(axis=0)
        p0 = middle + np.array([2.0, self.rng.uniform(-0.5, 0.5), 0.0])
        aim = middle + np.array([self.rng.uniform(-0.1, 0.1), self.rng.uniform(-0.4, 0.4), 0.0])
        self.sim.hold(i, p0)
        self.sim.throw(i, launch_velocity(p0, aim, 0.8))

    def predict(self, t):
        self.landings = []
        for i in range(self.sim.num_balls):
            if self.sim.state[i] != BallStatus.FLYING or i in self.missed:
                continue
            hit = predict_landing(self.sim.p[i], self.sim.v[i], self.z_catch)
            if hit is not None:
                self.landings.append((i, t + hit[0], hit[1]))
        self.landings.sort(key=lambda b: b[1])

    def coming(self):
        """Balls in the air plus the ones about to be thrown, earliest first. Only the
        next few, with more than that trying every way to share them out takes too long.
        """
        planned = [b for b in self.thrown if b is not None]
        return sorted(self.landings + planned, key=lambda b: b[1])[:self.look_ahead]

    def hand_free(self, h, t):
        """(where, when) hand h can next set off for a ball"""
        if self.held[h] is None:
            return self.hands[h].p, t
        if self.release[h] is None:
            return self.hands[h].p, t + self.min_hold + self.stroke_time
        return self.hands[h].p, self.release[h] * self.dt + self.stroke_time

    def can_catch(self, h, start, balls, margin=0.0):
        """Can hand h catch these balls one after the other, starting from start = (where, when)?
        Returns (distance moved, None) if it can and (None, why not) if it can't.
        """
        p, t_free = start
        full = self.held[h] is not None
        moved = 0.0
        for (i, t_land, p_land) in balls:
            if np.linalg.norm(p_land - self.p_home[h]) > self.reach:
                return None, 'out of reach'
            d = np.linalg.norm(p_land - p)
            # 1.5 because a spline that starts and ends at rest peaks at 1.5x its average speed
            if t_free + 1.5 * d / self.hand_speed + margin > t_land:
                return None, 'hand occupied' if full else 'too late'
            moved += d
            # now it is holding this one, so it has to throw it (from right there) before the next catch
            p = p_land
            t_free = t_land + self.min_hold + self.stroke_time
            full = True
        return moved, None

    def count(self, balls, starts, who, margin=0.0):
        """(balls caught, distance moved) if the balls are shared out as in who.
        who[k] is the hand for balls[k], or None to let it drop. -1 caught if a hand can't keep up.
        """
        moved = 0.0
        for h in (0, 1):
            mine = [b for (b, w) in zip(balls, who) if w == h]
            d, _ = self.can_catch(h, starts[h], mine, margin)
            if d is None:
                return -1, 0.0
            moved += d
        return sum(w is not None for w in who), moved

    def share_out(self, balls, starts, margin=0.0):
        """Tries every way of giving each ball to the left hand, the right hand or nobody.
        Picks the one that catches the most, and out of those the one that moves the hands least.
        Returns (balls caught, who).
        """
        best = (-1, 0.0)
        best_who = None
        for who in itertools.product((0, 1, None), repeat=len(balls)):
            caught, moved = self.count(balls, starts, who, margin)
            if (caught, -moved) > best:
                best = (caught, -moved)
                best_who = who
        return best[0], best_who

    def assign(self, t):
        balls = self.coming()
        starts = [self.hand_free(h, t) for h in (0, 1)]
        caught, who = self.share_out(balls, starts)

        # keep the last plan unless the new one catches more, so the hands
        # don't keep changing their minds
        old = tuple(self.catcher.get(b[0]) for b in balls)
        if self.count(balls, starts, old)[0] >= caught:
            who = old

        for (b, h) in zip(balls, who):
            self.catcher[b[0]] = h
            if h is None:
                self.why[b[0]] = self.why_not(b, balls, starts)

    def why_not(self, ball, balls, starts):
        together = sum(abs(b[1] - ball[1]) < self.min_hold for b in balls)
        if together > 2:
            return 'needed more than two hands'
        whys = [self.can_catch(h, starts[h], [ball])[1] for h in (0, 1)]
        if whys[0] == 'out of reach' and whys[1] == 'out of reach':
            return 'out of reach'
        if 'too late' in whys and 'hand occupied' not in whys:
            return 'too late'
        return 'hand occupied'

    def next_catch(self, h):
        for b in self.coming():
            if self.catcher.get(b[0]) == h:
                return b
        return None

    def feed(self, t, n, palms):
        """puts a waiting ball into an empty hand, one at a time and alternating hands"""
        last_n, last_h = self.last_feed
        if not self.waiting or n < last_n + round(self.hold_time / self.dt):
            return

        # the hand needs enough time to throw this ball before its next catch
        busy = self.min_hold + self.stroke_time + self.margin + 1.5 * self.reach / self.hand_speed
        for h in (1 - last_h, last_h):
            nxt = self.next_catch(h)
            if self.held[h] is None and (nxt is None or nxt[1] > t + busy):
                i = self.waiting.pop(0)
                self.sim.hold(i, palms[h][0])
                self.held[h] = i
                self.last_feed = (n, h)
                self.events.append((t, 'feed', i, h, None))
                return

    def plan_throw(self, h, t, n):
        """Picks when hand h throws the ball it is holding, and where to.
        A throw is only made if every ball can still be caught afterwards. If there is no
        throw like that the hand hangs on to the ball and tries again next cycle, unless
        it needs to be empty for a catch.
        """
        p_rel = self.hands[h].p.copy()      # the ball is thrown from where the hand is holding it
        ts = max(self.stroke_time, self.dt)

        # usually let go after hold_time, sooner if this hand has another ball to catch
        n_rel = n + round(self.hold_time / self.dt)
        nxt = self.next_catch(h)
        if nxt is not None:
            t_leave = nxt[1] - self.margin - ts - 1.5 * np.linalg.norm(nxt[2] - p_rel) / self.hand_speed
            n_rel = min(n_rel, int(np.floor(t_leave / self.dt)))
        # but never sooner than min_hold, and the wind up has to fit in before
        n_rel = max(n_rel, n + round(self.min_hold / self.dt), n + round(ts / self.dt) + 1)
        t_rel = n_rel * self.dt

        balls = self.coming()
        starts = [self.hand_free(0, t), self.hand_free(1, t)]
        starts[h] = (p_rel, t_rel + ts)
        before, _ = self.share_out(balls, starts, self.margin)

        # a few random throws first, then straight ones over the whole range of flight times
        lo, hi = sorted((self.flight_min, self.flight_max))
        spread = abs(self.side_spread)
        tries = [(self.rng.uniform(lo, hi), self.rng.uniform(-spread, spread, 2)) for _ in range(10)]
        tries += [(T, np.zeros(2)) for T in np.linspace(lo, hi, 11)]

        best = None
        for (T, offset) in tries:
            aim = self.p_home[1 - h] + np.array([offset[0], offset[1], 0.0])
            aim[2] = self.z_catch
            new = (self.held[h], t_rel + T, aim)
            after, _ = self.share_out(sorted(balls + [new], key=lambda b: b[1]), starts, self.margin)
            if best is None or after > best[0]:
                best = (after, T, aim)
            if after == before + 1:
                break

        after, T, aim = best
        if after <= before:
            if nxt is None:
                return
            self.events.append((t, 'forced', self.held[h], h, None))

        # wind up, release at p_rel with velocity v, follow through
        v = launch_velocity(p_rel, aim, T)
        self.hands[h].go(p_rel - 0.5 * v * ts, np.zeros(3), t_rel - ts)
        self.hands[h].then(p_rel, v, t_rel)
        self.hands[h].then(p_rel + 0.5 * v * ts, np.zeros(3), t_rel + ts)
        self.release[h] = n_rel
        self.thrown[h] = (self.held[h], t_rel + T, aim)

    def move_hands(self, t):
        """sends each empty hand to where its next ball comes down"""
        for h in (0, 1):
            if self.held[h] is not None:
                continue

            mine = [b for b in self.landings if self.catcher.get(b[0]) == h]
            if not mine:
                # nothing to do, so have a go at a ball that would otherwise be dropped
                mine = [b for b in self.landings if self.catcher.get(b[0]) is None
                        and np.linalg.norm(b[2] - self.p_home[h]) < self.reach]

            if mine:
                (i, t_land, p_land) = mine[0]
                t_there = t + 1.5 * np.linalg.norm(p_land - self.hands[h].p) / self.hand_speed
                self.hands[h].go(p_land, np.zeros(3), max(t_land, t_there))
            elif self.hands[h].idle() and not np.allclose(self.hands[h].p, self.p_home[h]):
                self.hands[h].go(self.p_home[h], np.zeros(3), t + 0.3)
