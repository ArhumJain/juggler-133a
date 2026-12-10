'''main.py

   Node:        /trajectory
   Publish:     /joint_states                   sensor_msgs/JointState
                /pose                           geometry_msgs.msg/PoseStamped
                /twist                          geometry_msgs.msg/TwistStamped
                /visualization_marker_array     visualization_msgs/MarkerArray
   Subscribe:   /shoot                          std_msgs/Empty

   Settings can be changed while it is running, e.g.
      ros2 param set /trajectory flight_max 0.9
   and a ball gets shot at the robot with
      ros2 topic pub --once /shoot std_msgs/msg/Empty

'''

import rclpy
import numpy as np
import tf2_ros

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio            import Future
from rclpy.node         import Node
from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from geometry_msgs.msg  import Point, Vector3
from sensor_msgs.msg    import JointState
from std_msgs.msg       import Header, ColorRGBA, Empty
from visualization_msgs.msg import Marker, MarkerArray
from rcl_interfaces.msg import SetParametersResult

# Grab the Utilities
from utils.TransformHelpers     import *
from utils.TrajectoryUtils      import *

# Grab the general fkin from HW5 P6.
from robots.KinematicChainPlusPlus import KinematicChain, read_HTML

from robots.BallSim import BallStatus
from robots.Juggler import Juggler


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
        self.secondary_frame_left = "left_rubber_hand"
        self.secondary_frame_right = "right_rubber_hand"

        # Set up the kinematic chain object
        # (not to be confused with the self.chains that is defined within the KinematicChain class).
        self.chain = KinematicChain(self, 'pelvis', self.jointnames, read_HTML(self))

        # Define the matching initial joint/task positions.
        self.q0_COM = np.radians(np.zeros(self.dofs))
        self.chain.update_fkin_variables(self.q0_COM)
        self.p0_COM, _ = self.chain.fkin_overall_COM_base(self.baseframe)
        self.p0_left_COM, self.R0_left_COM, _, _ = self.chain.fkin_tip_COM_base(self.secondary_frame_left, self.baseframe)
        self.p0_right_COM, self.R0_right_COM, _, _ = self.chain.fkin_tip_COM_base(self.secondary_frame_right, self.baseframe)

        # Define constants needed for COM trajectory
        self.pcenter_COM = np.zeros(3)
        #self.radius_COM  = 0.1
        #self.zamp_COM    = 0
        #self.pstart_COM  = self.pcenter_COM + np.array([self.radius_COM, 0.0, 0.0])
        self.pstart_COM  = np.zeros(3)

        # Define the constants needed for the hand trajectory
        # self.pcenter_left_COM = self.p0_left_COM
        # self.radius_left_COM = 0.2
        # self.zamp_left_COM = 0.1
        # self.pstart_left_COM = self.pcenter_left_COM + np.array([self.radius_left_COM, 0.0, 0.0])

        # Juggling starts once the palms are facing up. A ball sits a bit above the hand COM
        self.t_juggle = 3.0
        self.palm = np.array([0.0, 0.0, 0.05])
        self.p_palms = [self.p0_left_COM + self.palm + [0.1, 0.1, 0.1], self.p0_right_COM + self.palm +
                        [0.1, -0.5, -0.1]]
        self.v_palms = [np.zeros(3), np.zeros(3)]
        self.juggler = Juggler(self.p_palms, num_balls=0, dt=0.01)
        self.events_logged = 0
        self.colors = [(1.0, 0.2, 0.2), (0.2, 0.8, 0.2), (0.3, 0.5, 1.0), (1.0, 0.9, 0.2),
                       (1.0, 0.5, 0.0), (0.7, 0.3, 1.0), (0.2, 0.9, 0.9), (1.0, 1.0, 1.0)]

        # Define constants needed for inverse kinematics
        self.gamma = 0.01           # gamma for explict SVD based damped inverse
        self.lam_primary = 20       # lambda to calculate xr for primary COM task
        self.lam_secondary = 20     # lambda to calculate xr for secondary COM task
        self.qgoal = self.q0_COM    # tertiary task joint position goal
        self.lam_tertiary = 5     # effort of returning joints to goal position
        w_COM = np.ones(29)
        # w[0:12] = 25.0 # weight legs so they don't go as crazy
        self.W_COM = np.diag(1 / np.sqrt(w_COM))
        w_hands = np.ones(29)
        w_hands[0:15] = 100.0       # legs and waist are expensive, so the arms do the reaching
        self.W_hands = np.diag(1 / np.sqrt(w_hands))

        # Initialise variables needed for inverse kinematics (updated every loop)
        self.prev_qc = self.q0_COM
        self.prev_pd_COM = self.p0_COM[:2]                  #primary
        self.prev_pd_left_COM = self.p0_left_COM            #seconary left
        self.prev_nd_left_COM = self.R0_left_COM[:, 1]
        self.prev_pd_right_COM = self.p0_right_COM          #seconary right
        self.prev_nd_right_COM = self.R0_right_COM[:, 1]

        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.pubballs = self.create_publisher(MarkerArray, '/visualization_marker_array', 10)
        self.tfbroad  = tf2_ros.TransformBroadcaster(self)
        self.subshoot = self.create_subscription(Empty, '/shoot', self.shoot, 1)

        # The settings that can be changed with ros2 param set. Wind only does
        # anything once drag is more than 0.
        sim = self.juggler.sim
        self.settings = {'flight_min': self.juggler, 'flight_max': self.juggler,
                         'side_spread': self.juggler, 'hold_time': self.juggler,
                         'respawn': self.juggler,
                         'drag': sim, 'gust_strength': sim, 'vel_noise': sim}
        for (name, obj) in self.settings.items():
            self.declare_parameter(name, getattr(obj, name))
        self.declare_parameter('wind_x', 0.0)
        self.declare_parameter('wind_y', 0.0)
        self.add_on_set_parameters_callback(self.change_settings)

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


    def change_settings(self, params):
        for param in params:
            if param.name == 'wind_x':
                self.juggler.sim.wind[0] = param.value
            elif param.name == 'wind_y':
                self.juggler.sim.wind[1] = param.value
            elif param.name in self.settings:
                setattr(self.settings[param.name], param.name, param.value)
        return SetParametersResult(successful=True)

    def shoot(self, msg):
        self.juggler.shoot()


    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################
        # COMPUTE THE TRAJECTORY TASKS AT THIS TIME INSTANCE.

        # Decide which phase we are in:
        if self.t < self.t_juggle:
            # Approach movement:
            (s0, s0dot) = goto(self.t, self.t_juggle, 0.0, 1.0)

            # Use the path variables to compute the primary COM trajectory.
            #print(self.pstart_COM.size)
            #print(self.p0_COM.size)
            pd_COM = self.p0_COM[:2] + ((self.pstart_COM - self.p0_COM) * s0)[:2]
            vd_COM = ((self.pstart_COM - self.p0_COM) * s0dot)[:2]

            # calculate the secondary hand trajectory
            #self.p_palms = [self.p0_left_COM + self.palm + [0.1, 0.1, 0.1], self.p0_right_COM + self.palm +
                        #[0.1, -0.5, -0.1]]
            pd_left_COM = (1-s0) * self.p0_left_COM + s0 * self.p_palms[0]
            vd_left_COM = s0dot * (self.p_palms[0] - self.p0_left_COM)
            nd_left_COM = np.array([0, cos(pi/2 * s0), -sin(pi/2 * s0)])   #rotate from palm in to palm up (-z)
            wd_left_COM = np.array([0, -pi/2 * s0dot * sin(pi/2 * s0), -pi/2 * s0dot * cos(pi/2 * s0)])

            pd_right_COM = (1-s0) * self.p0_right_COM + s0 * self.p_palms[1]
            vd_right_COM = s0dot * (self.p_palms[1] - self.p0_right_COM)
            nd_right_COM = np.array([0, cos(pi/2 * s0), sin(pi/2 * s0)])   #rotate from palm in to palm up (+z)
            wd_right_COM = np.array([0, -pi/2 * s0dot * sin(pi/2 * s0), pi/2 * s0dot * cos(pi/2 * s0)])

        else:
            # Pre-compute the path variables.  To show different
            # options, we compute the position path variable using
            # sinusoids and the orientation variable via splines.
            t1 = (self.t - self.t_juggle) % 8.0
    
            (theta_COM, thetadot_COM) = goto(t1, 8.0, 0.0, 4*pi)
            # (theta_left_COM, thetadot_left_COM) = goto(t1, 8.0, 0.0, 4*pi)

            # Use the path variables to compute the primary COM trajectory.
            #r = self.radius_COM
            #pd_COM = self.pcenter_COM[:2] + np.array([r*cos(theta_COM), r*sin(theta_COM)])
            pd_COM = self.pcenter_COM[:2]
            vd_COM = np.array([0, 0])

            # the hands go where the juggler wants the palms, keeping the palms up
            (p_left, v_left), (p_right, v_right) = self.juggler.plan(self.t - self.t_juggle)

            pd_left_COM = p_left - self.palm
            vd_left_COM = v_left
            nd_left_COM = np.array([0, 0, -1])
            wd_left_COM = np.array([0, 0, 0])

            pd_right_COM = p_right - self.palm
            vd_right_COM = v_right
            nd_right_COM = np.array([0, 0, 1])
            wd_right_COM = np.array([0, 0, 0])

        # INVERSE KINEMATICS
        # use fkin on qc from last cycle, then calculate errors based on stored desired tasks
        self.chain.update_fkin_variables(self.prev_qc)

        # compute the reference task velocity for the overall center of mass (primary task)
        pc_COM, Jv_COM = self.chain.fkin_overall_COM_base(self.baseframe)
        Jv_COM = Jv_COM[:-1, :]
        pc_COM = pc_COM[:-1]
        e_COM = self.prev_pd_COM - pc_COM
        xrdot_COM = vd_COM + self.lam_primary * (e_COM)
        
        # compute the reference task velocity for the hands (secondary tasks) then stack them together as one 10-task
        J_left_COM, xrdot_left_COM = self.tip_COM_5DoF_fkin(self.secondary_frame_left,
                                                            self.prev_pd_left_COM,
                                                            self.prev_nd_left_COM,
                                                            vd_left_COM,
                                                            wd_left_COM)

        J_right_COM, xrdot_right_COM = self.tip_COM_5DoF_fkin(self.secondary_frame_right,
                                                                    self.prev_pd_right_COM,
                                                                    self.prev_nd_right_COM,
                                                                    vd_right_COM,
                                                                    wd_right_COM)

        J_hands = np.vstack([J_left_COM, J_right_COM])
        xrdot_hands = np.concatenate([xrdot_left_COM, xrdot_right_COM])

        # Combine the tasks and calculate joint velocities with inverse kinematics for primary and secondary tasks,
        # using the appropriate Jacobian inverses based on GeneralizedInverse handout section 3
        Jv_COM_inv = self.SVD_inverse(Jv_COM, self.gamma)
        qcdot_COM = Jv_COM_inv @ xrdot_COM
        
        # Daniel Nov 11 class notes to calculate the optimal qdot for secondary
        J_handsstar = J_hands @ (np.eye(self.dofs) - Jv_COM_inv @ Jv_COM)

        qcdot_hands = self.W_hands @ self.SVD_inverse(J_handsstar @ self.W_hands, self.gamma) @ (xrdot_hands - J_hands @ Jv_COM_inv @ xrdot_COM)

        # Manipulability of each hand, from the SVD of the Jacobian the hand task actually
        # inverts (COM held still, joints weighted). Each singular value is scaled by how much
        # of it survives the damped inverse, then the position rows of a hand give its ellipsoid
        U, S, _ = np.linalg.svd(J_handsstar @ self.W_hands, full_matrices=False)
        keep = np.array([self.damping(s, self.gamma) for s in S])
        self.ellipsoids = []
        for rows in (slice(0, 3), slice(5, 8)):
            lengths, axes = np.linalg.eigh(U[rows] @ np.diag((S * keep)**2) @ U[rows].T)
            self.ellipsoids.append((axes, np.sqrt(np.maximum(lengths, 0))))

        # Using the less efficient but more readable version of the equation
        qcdot_primary_secondary = qcdot_COM + (np.eye(self.dofs) - Jv_COM_inv @ Jv_COM) @ qcdot_hands

        # including the desired joint velocity for the tertiary task (nov 13 lecture)
        qcdot_tertiary = self.lam_tertiary * (self.qgoal - self.prev_qc)
        J_primary_secondary = np.vstack([Jv_COM, J_hands])
        J_ps_inv = self.SVD_inverse(J_primary_secondary, self.gamma)
        qcdot = qcdot_primary_secondary + (np.eye(self.dofs) - J_ps_inv @ J_primary_secondary) @ qcdot_tertiary

        # Calculate joint positions through numerical integration of joint velocities
        qc = self.prev_qc + self.dt * qcdot

        # Store joint position and desired tasks for next cycle
        self.prev_qc = qc
        self.prev_pd_COM = pd_COM
        self.prev_pd_left_COM = pd_left_COM
        self.prev_nd_left_COM = nd_left_COM
        self.prev_pd_right_COM = pd_right_COM
        self.prev_nd_right_COM = nd_right_COM

        # Move the balls. The juggler needs where the palms really are and how fast they are
        # really going (a ball is thrown with the hand's velocity), so redo the fkin with the new qc
        if self.t >= self.t_juggle:
            self.chain.update_fkin_variables(qc)
            palms = []
            for k, frame in enumerate((self.secondary_frame_left, self.secondary_frame_right)):
                p_hand, _, _, _ = self.chain.fkin_tip_COM_base(frame, self.baseframe)
                p = p_hand + self.palm
                # (p - p_last) / dt is the average velocity over the last cycle, so it is half a
                # cycle old. Use the one before as well to extrapolate to now.
                v = (p - self.p_palms[k]) / self.dt
                palms.append((p, 1.5 * v - 0.5 * self.v_palms[k]))
                self.p_palms[k] = p
                self.v_palms[k] = v
            self.juggler.advance(self.t - self.t_juggle, palms)

            for (t_event, what, ball, hand, extra) in self.juggler.events[self.events_logged:]:
                if what == 'drop':
                    self.get_logger().info("t = %.2f: dropped ball %d (%s)" % (self.t, ball, extra))
            self.events_logged = len(self.juggler.events)

        # Arbitrary outputs for publishers
        Rd = np.eye(3)
        pd = np.concatenate([pd_COM, [0]])
        vd = np.concatenate([vd_COM, [0]])
        wd = np.zeros(3)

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

        # Balls as spheres in RVIZ. Balls that are gone get deleted.
        sim = self.juggler.sim
        diameter = 2 * sim.radius
        markers = MarkerArray()
        for i in range(sim.num_balls):
            marker = Marker(header=header, ns='balls', id=i, type=Marker.SPHERE)
            if sim.state[i] == BallStatus.GONE:
                marker.action = Marker.DELETE
            else:
                (x, y, z) = sim.p[i].tolist()
                (red, green, blue) = self.colors[i % len(self.colors)]
                marker.action = Marker.ADD
                marker.pose.position = Point(x=x, y=y, z=z)
                marker.pose.orientation.w = 1.0
                marker.scale = Vector3(x=diameter, y=diameter, z=diameter)
                marker.color = ColorRGBA(r=red, g=green, b=blue, a=1.0)
            markers.markers.append(marker)

        # Manipulability ellipsoid at each hand (drawn at 0.6 m per unit of singular value).
        # The colour follows the thinnest axis: green at 0.1 or more, red as it goes to zero.
        for k, (p, (axes, lengths)) in enumerate(zip((pd_left_COM, pd_right_COM), self.ellipsoids)):
            if np.linalg.det(axes) < 0:
                axes = axes * np.array([1, 1, -1])
            (x, y, z) = np.maximum(0.6 * lengths, 0.001).tolist()
            marker = Marker(header=header, ns='manipulability', id=k, type=Marker.SPHERE)
            marker.action = Marker.ADD
            marker.pose = Pose_from_Rp(axes, p)
            marker.scale = Vector3(x=x, y=y, z=z)
            good = min(lengths[0] / 0.1, 1.0)
            marker.color = ColorRGBA(r=1.0 - good, g=good, b=0.0, a=0.3)
            markers.markers.append(marker)
        self.pubballs.publish(markers)

    # def tip_COM_6DoF_fkin(self, tipframe, prev_pd_tip_COM, prev_Rd_tip_COM, vd_tip_COM, wd_tip_COM):
    #     """ For a given tip frame's COM, its previous desired position and orientation, and its current desired
    #     linear and angular velocity, computes and returns the 6 task Jacobian and the 6 task reference velocity.
    #     Can be used for both the left and right hand.
    #     """
    #     # compute the reference task velocity for the hands (secondary task)
    #     pc_tip_COM, Rc_tip_COM, Jv_tip_COM, Jw_tip_COM = self.chain.fkin_tip_COM_base(tipframe, self.baseframe)
    #     J_tip_COM = np.vstack([Jv_tip_COM, Jw_tip_COM])
    #     ep_tip_COM = prev_pd_tip_COM - pc_tip_COM
    #     eR_tip_COM = eR(prev_Rd_tip_COM, Rc_tip_COM)
    #     e_tip_COM = np.concatenate([ep_tip_COM, eR_tip_COM])
    #     xrdot_tip_COM = np.concatenate([vd_tip_COM, wd_tip_COM]) + self.lam_secondary * (e_tip_COM) 

    #     return J_tip_COM, xrdot_tip_COM

    def tip_COM_5DoF_fkin(self, tipframe, prev_pd_tip_COM, prev_nd_tip_COM, vd_tip_COM, wd_tip_COM):
        """ For a given tip frame's COM, its previous desired position and y axis normal vector (which points out the 
        back of the palm for the 29dof robot left hand and the front of the palm for the right hand), and its current
        desired linear and angular velocity, computes and returns the 5 task Jacobian and the 5 task reference velocity.
        The orientation task only has 2 dimensions because it only has to set the position of the normal vector.
        See Dec 02 notes in shared notability file for derivation
        Can be used for both the left and right hand.
        """
        pc_tip_COM, Rc_tip_COM, Jv_tip_COM, Jw_tip_COM = self.chain.fkin_tip_COM_base(tipframe, self.baseframe)
        A = np.array([[1, 0, 0],
                      [0, 0, 1]]) @ Rc_tip_COM.T

        # Jacobian
        J_tip_COM = np.vstack([Jv_tip_COM, A @ Jw_tip_COM]) # see notability for neccesity of A

        # translation calculated as usual
        ep_tip_COM = prev_pd_tip_COM - pc_tip_COM
        vr_tip_COM = vd_tip_COM + self.lam_secondary * ep_tip_COM

        # orientation error calculated with cross product
        nc = Rc_tip_COM[:, 1] # y unit vector (the thing that needs to be pointed in the desired direction)
        en_tip_COM = np.cross(nc, prev_nd_tip_COM) #error of normal vector, not rotation matrix
        wr_tip_COM = wd_tip_COM + self.lam_secondary * en_tip_COM

        # vertically stack
        xrdot_tip_COM = np.concatenate([vr_tip_COM, A @ wr_tip_COM]) # see notability for neccesity of A

        return J_tip_COM, xrdot_tip_COM

    def SVD_inverse(self, J, gamma):
        """Returns the inverse of J which is safe around singularities. Damping done explicitly with SVD, ensuring 
        accuracy for tasks not near singularities"""
        U, S, VT = np.linalg.svd(J, full_matrices=False)
        n = len(S)
        S_SVDinv = np.zeros(n)
        for i in range(n):
            if S[i] > gamma:
                S_SVDinv[i] = 1/S[i]
            elif S[i] > gamma/3:
                S_SVDinv[i] = S[i]**3/gamma**4
            else:
                S[i] = 0

        J_SVDinv = VT.T @ np.diag(S_SVDinv) @ U.T
        return J_SVDinv

    def damping(self, s, gamma):
        """Fraction of a task velocity that gets through SVD_inverse along a direction with
        singular value s. This is s * (the inverted singular value), so 1 when nothing is damped"""
        if s > gamma:
            return 1.0
        elif s > gamma/3:
            return s**4/gamma**4
        else:
            return 0.0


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
