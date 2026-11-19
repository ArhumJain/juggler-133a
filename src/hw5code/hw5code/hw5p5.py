'''hw5p5.py

   This HW5 Problem 5, reading/examining the kinematic chain.

   Please see the kinematic chain code in KinematicChain.py!

   Node:        /kintest
   Subscribe:   /robot_description      std_msgs/String

'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node

# Grab the kinematic chain
from hw5code.KinematicChain     import KinematicChain


#
#  Define the test conditions
#
BASEFRAME  = 'world'
TIPFRAME   = 'tip'
JOINTNAMES = ['theta1', 'theta2', 'theta3', 'theta4']


#
#   Kinematics Test Node Class
#
#   This inherits all the standard ROS node stuff.  It does nothing
#   after examining the kinematic chain in the initialization.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class KinematicsTestNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE THE NODE!

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!
        self.jointnames = JOINTNAMES

        # Set up the kinematic chain object, from 'world' to 'tip'!
        self.chain = KinematicChain(self, BASEFRAME, TIPFRAME, self.jointnames)

        # Report and test.
        self.get_logger().info("Examining the kinematic chain (from the URDF)")
        self.chain.report()

    # Shutdown
    def shutdown(self):
        # Simply shut down the node.
        self.destroy_node()


#
#  Main Code
#
def main(args=None):
    # Set the print options to something we can read.
    np.set_printoptions(precision=3, suppress=True)

    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    kintest = KinematicsTestNode('kintest', future)

    # Do no bother spinning - to test, we just initialize the node.

    # Shutdown the node and ROS.
    kintest.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
