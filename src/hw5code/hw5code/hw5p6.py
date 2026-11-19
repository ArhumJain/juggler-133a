'''hw5p6.py

   This HW5 Problem 6, checking the forward kinematic calculations.

   Please edit the kinematic chain code in KinematicChain.py!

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
JOINTNAMES = ['theta1', 'theta2', 'd3', 'theta4']

TESTCASES = [
    (np.array( [ 0.123400, -0.427800, -0.509900, -0.248300]),
     np.array( [-1.293868,  0.034230,  0.612139]),
     np.array([[-0.277038, -0.208846,  0.937888],
               [-0.038704,  0.977726,  0.206285],
               [-0.960079,  0.020848, -0.278951]]),
     np.array([[ 0.028204,  0.001183, -0.437338,  0.062135],
               [-1.367153,  0.300169,  0.465227,  0.022994],
               [ 0.368863,  0.492096,  0.769610,  0.143564]]),
     np.array([[-0.022624,  0.342470,  0.      ,  0.874476],
               [ 0.259987,  0.801720,  0.      ,  0.246247],
               [ 0.965347, -0.489856,  0.      , -0.417916]])),

    (np.array( [-0.482400,  0.378500,  0.226800, -0.571800]),
     np.array( [-0.742813,  0.962192,  1.504422]),
     np.array([[-0.482976,  0.541096,  0.68844 ],
               [ 0.471970,  0.823102, -0.315826],
               [-0.737549,  0.172387, -0.65292 ]]),
     np.array([[-0.635619,  0.656591,  0.235074,  0.097891],
               [-0.815007, -0.731000,  0.076402, -0.070565],
               [ 0.204601,  0.471087,  0.968970,  0.102167]]),
     np.array([[-0.022624,  0.795837,  0.      ,  0.634423],
               [ 0.259987,  0.464517,  0.      , -0.200683],
               [ 0.965347, -0.388416,  0.      , -0.746481]])),
    ]


#
#   Helper Function: Compare two NumPy arrays
#
# Define the check utility
def check(name, answer, correct):
    answerstr  = " " + str(answer).replace("\n", "\n ")
    correctstr = " " + str(correct).replace("\n", "\n ")
    print(f"{name}(q)\n" + answerstr)
    fail = any(abs(answer - correct).flatten() > 1e-3)
    if fail:
        print(f"WARNING DIFFERENT FROM CORRECT {name}:\n" + correctstr)
    return fail


#
#   Kinematics Test Node Class
#
#   This inherits all the standard ROS node stuff.  It does nothing
#   after testing the kinematic chain in the initialization.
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


        # Run the test cases.
        self.get_logger().info("Testing the kinematic chain (from the URDF)")
        for (i, case) in enumerate(TESTCASES):
            # Grab the case data:
            (q, ptip_correct, Rtip_correct, Jv_correct, Jw_correct) = case

            # Run the forward kinematics.
            (ptip, Rtip, Jv, Jw) = self.chain.fkin(q)

            # Print and compare:
            print(f"Testcase {i}:")
            print("-----------")
            print("q\n", q)
            fail = check('ptip', ptip, ptip_correct)
            fail = check('Rtip', Rtip, Rtip_correct) or fail
            fail = check('Jv',   Jv,   Jv_correct)   or fail
            fail = check('Jw',   Jw,   Jw_correct)   or fail
            print("----------------------------------------");

            # Abort if this failed.
            if (fail):
                raise Exception("Above Test Condition failed!")

        # Report success
        print("All above cases succeeded!")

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
