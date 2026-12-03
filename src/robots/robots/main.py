'''hw6p3sol.py

   This is a skeleton for HW6 Problem 3.  PLEASE EDIT (SEARCH FOR FIXME)!

   This combines position and orientation movements.  It moves (a)
   from the initial position to the starting point, then (b) up/down
   while rotating the tip (cube).

   Node:        /trajectory
   Publish:     /joint_states           sensor_msgs/JointState
                /pose                   geometry_msgs.msg/PoseStamped
                /twist                  geometry_msgs.msg/TwistStamped

'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header

# Grab the Utilities
from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import *

# Grab the general fkin from HW5 P6.
from robots.KinematicChainPlusPlus import KinematicChain, read_HTML


#
#   Trajectory Generator Node Class
#
#   This inherits all the standard ROS node stuff, but adds an
#   update() method to be called regularly by an internal timer and a
#   shutdown method to stop the timer.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!
        self.jointnames=[
            'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
            'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
            'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
            'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
            'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
            'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
            'left_shoulder_yaw_joint', 'left_elbow_joint',
            'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
            'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
            'right_shoulder_yaw_joint', 'right_elbow_joint',
            'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
        self.dofs = len(self.jointnames)
        
        self.baseframe = 'right_ankle_roll_link'


        # Set up the kinematic chain object
        # (not to be confused with the self.chains that is defined within the KinematicChain class).
        self.chain = KinematicChain(self, 'pelvis', self.jointnames, read_HTML(self))

        # Define the matching initial joint/task positions.
        self.q0_COM = np.radians(np.zeros(self.dofs))
        self.chain.update_fkin_variables(self.q0_COM)
        self.p0_COM, _ = self.chain.fkin_overall_COM_base(self.baseframe)
        self.p0_left_COM, _, _, _ = self.chain.fkin_tip_COM_base("left_rubber_hand", self.baseframe)

        # Define constants needed for trajectory
        self.pcenter_COM = self.p0_COM
        self.radius_COM  = 0.2
        self.zamp_COM    = 0
        self.pstart_COM  = self.pcenter_COM + np.array([self.radius_COM, 0.0, 0.0])

        self.pcenter_left_COM = self.p0_left_COM
        self.radius_left_COM = 0.2
        self.zamp_left_COM = 0.1
        self.pstart_left_COM = self.pcenter_left_COM + np.array([self.radius_left_COM, 0.0, 0.0])


        # Define variables needed for inverse kinematics
        self.lam = 20
        self.lam_l = 20
        self.prev_qc = self.q0_COM
        self.prev_pd_COM = self.p0_COM
        self.prev_pd_left_COM = self.p0_left_COM
        w_COM = np.ones(29)
        # w[0:12] = 25.0 # weight legs so they don't go as crazy
        self.W_COM = np.diag(1 / np.sqrt(w_COM))
        # self.W_COM = np.diag(w_COM)


        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()


    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)
        
        t = fmod(self.t, 11)
        ##############################################################
        # COMPUTE THE TRAJECTORY FOR THE CENTER OF MASS AT THIS TIME INSTANCE.

        # # Stop everything after 11s - makes the graphing nicer.
        if self.t > 11.0:
            self.future.set_result("Trajectory has ended")
            return

        # Decide which phase we are in:
        if self.t < 3.0:
            # Approach movement:
            (s0_COM, s0dot_COM) = goto(self.t, 3.0, 0.0, 1.0)

            pd_COM = self.p0_COM + (self.pstart_COM - self.p0_COM) * s0_COM
            vd_COM = (self.pstart_COM - self.p0_COM) * s0dot_COM

            pd_left_COM = self.p0_left_COM
            vd_left_COM = np.zeros(3)
            Rd_left_COM = np.eye(3)
            wd_left_COM = np.zeros(3)
        else:
            # Pre-compute the path variables.  To show different
            # options, we compute the position path variable using
            # sinusoids and the orientation variable via splines.
            t  = (self.t - 3.0)
            t1 = (self.t - 3.0) % 8.0
    
            (theta_COM, thetadot_COM) = goto(t, 8.0, 0.0, 4*pi)
            (theta_left_COM, thetadot_left_COM) = goto(t, 8.0, 0.0, 4*pi)

            # Use the path variables to compute the trajectory.
            r = self.radius_COM
            pd_COM = self.pcenter_COM + np.array([r*cos(theta_COM), 
                                                  r*sin(theta_COM), 
                                                  self.zamp_COM*sin(2*theta_COM)])
            vd_COM = np.array([-r*sin(theta_COM), 
                               r*cos(theta_COM), 
                               2*self.zamp_COM*cos(2*theta_COM)]) * thetadot_COM

            pd_left_COM = self.pcenter_left_COM
            vd_left_COM = np.zeros(3)
            Rd_left_COM = np.eye(3)
            wd_left_COM = np.zeros(3)


        # calculate and store values for next cycle
        self.chain.update_fkin_variables(self.prev_qc)

        pc_COM, Jv_COM = self.chain.fkin_overall_COM_base(self.baseframe)
        pc_left_COM, R_left_COM, Jv_left_COM, Jw_left_COM = self.chain.fkin_tip_COM_base("left_rubber_hand", self.baseframe)
        J_left_COM = np.concatenate([Jv_left_COM, Jw_left_COM])

        e_COM = self.prev_pd_COM - pc_COM
        e_left_COM = np.concatenate([self.prev_pd_left_COM - pc_left_COM, eR(Rd_left_COM, R_left_COM)])
        
        # COMPUTE THE INVERSE KINEMATICS FOR THE CENTER OF MASS

        # do inverse kinematics
        xrdot_COM = vd_COM + self.lam * (e_COM)
        
        xrdot_left_COM = np.concatenate([vd_left_COM, wd_left_COM]) + self.lam_l * (e_left_COM)
        qcdot_left_COM = np.linalg.pinv(J_left_COM) @ xrdot_left_COM
        
        Jv_COM_Weighted_Inv = self.W_COM @ np.linalg.pinv(Jv_COM @ self.W_COM)
        J_left_COMstar = J_left_COM @ (np.eye(self.dofs) - Jv_COM_Weighted_Inv @ Jv_COM)
        qcdot_left_COM = np.linalg.pinv(J_left_COMstar) @ (xrdot_left_COM - J_left_COM @ Jv_COM_Weighted_Inv @ xrdot_COM)


        qcdot = Jv_COM_Weighted_Inv @ (xrdot_COM - Jv_COM @ qcdot_left_COM) + qcdot_left_COM
        qc = self.prev_qc + self.dt * qcdot

        self.prev_qc = qc
        self.prev_pd_COM = pd_COM
        self.prev_pd_left_COM = pd_left_COM

        Rd = np.eye(3)
        pd = pd_COM
        vd = vd_COM
        wd = np.zeros(3)

        # Implementation of 6-vector inverse kinematics that involves rotation
        # Does not apply to the COM above because only position of COM is defined
        # ptip, rtip, Jv, Jw = self.chain.fkin(qclast);
        # J = np.vstack((Jv, Jw));
        # v6d = np.concatenate((vd, wd)); # full state desired
        # # qcdot = np.linalg.pinv(J) @ (v6d + self.lam * (elast)) # unweighted standard moore penrose pseudoinverse
        # qcdot = self.W @ np.linalg.pinv(J @ self.W) @ (v6d + self.lam * (elast)) # weighted inverse

        # qc = qclast + self.dt * qcdot
        # ptipc, rtipc, _, _ = self.chain.fkin(qc)
        # e = np.concatenate((pd - ptipc, eR(Rd, rtipc)));

        # self.qc = qc
        # self.e = e


        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header=Header(stamp=self.now.to_msg(), frame_id=self.baseframe)
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()))
        self.pubpose.publish(PoseStamped(
            header=header,
            pose=Pose_from_Rp(Rd,pd)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vd,wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rd,pd)))


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('trajectory', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
