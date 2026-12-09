'''balls.py

   Demo of the juggling balls without the robot. The balls get thrown
   back and forth between two fixed points, which are where the hands
   of the robot are when all the joints are at zero.

   Node:        /balls
   Publish:     /visualization_marker_array     visualization_msgs/MarkerArray

'''

import rclpy
import numpy as np

from math                   import ceil

from rclpy.node             import Node
from rclpy.duration         import Duration
from geometry_msgs.msg      import Point, Vector3, Quaternion
from std_msgs.msg           import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from robots.BallSim         import BallSim, launch_velocity
from robots.BallSim         import HELD, FLYING, RESTING


#
#   Ball Demo Node Class
#
class BallNode(Node):
    # Initialization.
    def __init__(self, name):
        # Initialize the node
        super().__init__(name)

        # Everything is wrt the right foot, same as the baseframe in main.py
        self.baseframe = 'right_ankle_roll_link'

        # Positions of the two hands (left then right). These are just the positions of
        # the rubber hands when q is all zeros, later they should come from the real hands
        self.p_hands = np.array([[0.24,  0.27, 0.85],
                                 [0.24, -0.03, 0.85]])

        # Define constants needed for the juggling pattern
        self.num_balls = 3
        self.flight_time = 0.6      # time a ball spends in the air
        self.dwell_time = 0.3       # time a ball sits in a hand before being thrown again
        self.cycle_time = self.flight_time + self.dwell_time    # time between throws of the same ball
        self.beat_time = self.cycle_time / self.num_balls       # time between throws of any ball
        self.catch_radius = 0.08    # a ball is caught if it gets this close to the hand
        self.pickup_time = 1.0      # how long a dropped ball is left on the floor

        # Set up the ball physics. The floor is at the bottom of the foot, which is
        # 0.035 below the ankle frame in the URDF
        self.vel_noise = 0.04       # noise on the throws, make this bigger to see more drops
        self.sim = BallSim(self.num_balls, radius=0.03, vel_noise=self.vel_noise, floor_z=-0.035)

        # Colors of the balls (r, g, b)
        self.colors = [(1.0, 0.2, 0.2), (0.2, 0.8, 0.2), (0.3, 0.5, 1.0)]

        # Initialise variables that are updated every loop
        self.throw_count = [0] * self.num_balls     # how many throws each ball has had
        self.dropped = [False] * self.num_balls     # whether each ball is waiting to be picked up

        # every ball starts in the hand that throws it first
        for i in range(self.num_balls):
            self.sim.hold(i, self.p_hands[self.throw_hand(i, 0)])

        # Add a publisher to send the ball markers to RVIZ
        self.pubmarkers = self.create_publisher(MarkerArray, '/visualization_marker_array', 10)

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    def throw_time(self, i, k):
        """ Gives the time when ball i should be thrown for the kth time (k starts at 0).
        Ball 0 is thrown at t=0, ball 1 one beat later, and so on. Then each ball is
        thrown again every cycle_time.
        """
        return i * self.beat_time + k * self.cycle_time

    def throw_hand(self, i, k):
        """ Gives which hand (0 = left, 1 = right) throws ball i for the kth time.
        The hands take turns every beat, and throw k of ball i happens on beat number
        i + k * num_balls. For an odd number of balls this means a ball changes hands
        every throw (cascade), for an even number the ball stays in the same hand (fountain)
        """
        return (i + k * self.num_balls) % 2

    # Update - move the balls and publish them every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t = self.t + self.dt

        # move the balls that are in the air
        self.sim.step(self.dt)

        # decide whether each ball should be caught / thrown / picked up
        for i in range(self.num_balls):
            k = self.throw_count[i]     # the next throw of this ball is its kth throw

            if self.sim.state[i] == FLYING:
                # catch the ball if it is coming down and close enough to the hand it was thrown to
                p_hand = self.p_hands[self.throw_hand(i, k)]
                distance = np.linalg.norm(self.sim.p[i] - p_hand)
                if self.sim.v[i][2] < 0 and distance < self.catch_radius:
                    self.sim.hold(i, p_hand)

            elif self.sim.state[i] == RESTING and not self.dropped[i]:
                # the ball was just dropped. Skip ahead to the first throw that still leaves
                # enough time for the ball to lie on the floor and then sit in the hand
                self.get_logger().info("Dropped ball %d" % i)
                self.dropped[i] = True
                t_ready = self.t + self.pickup_time + self.dwell_time
                self.throw_count[i] = ceil((t_ready - i * self.beat_time) / self.cycle_time)

            elif self.sim.state[i] == RESTING:
                # put the dropped ball back in the hand, one dwell_time before it is thrown
                if self.t >= self.throw_time(i, k) - self.dwell_time:
                    self.dropped[i] = False
                    self.sim.hold(i, self.p_hands[self.throw_hand(i, k)])

            elif self.sim.state[i] == HELD:
                # throw the ball towards the hand that will throw it next
                if self.t >= self.throw_time(i, k):
                    p_target = self.p_hands[self.throw_hand(i, k + 1)]
                    v = launch_velocity(self.sim.p[i], p_target, self.flight_time)
                    self.sim.throw(i, v)
                    self.throw_count[i] = k + 1

        ##############################################################
        # Finish by publishing the balls as sphere markers
        now = self.get_clock().now().to_msg()
        diameter = 2 * self.sim.radius
        markers = MarkerArray()
        for i in range(self.num_balls):
            (x, y, z) = self.sim.p[i].tolist()
            (r, g, b) = self.colors[i % len(self.colors)]
            marker = Marker()
            marker.header.frame_id = self.baseframe
            marker.header.stamp = now
            marker.ns = 'balls'
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position = Point(x=x, y=y, z=z)
            marker.pose.orientation = Quaternion(w=1.0)
            marker.scale = Vector3(x=diameter, y=diameter, z=diameter)
            marker.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
            marker.lifetime = Duration(seconds=0.5).to_msg()    # so the balls disappear when the node stops
            markers.markers.append(marker)
        self.pubmarkers.publish(markers)


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Initialize the ball demo node.
    node = BallNode('balls')

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted.
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    # Shutdown the node and ROS.
    node.shutdown()
    rclpy.try_shutdown()

if __name__ == "__main__":
    main()
