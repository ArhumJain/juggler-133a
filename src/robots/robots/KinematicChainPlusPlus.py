'''KinematicChain.py

   This program came from HW5 Problem 5/6 and has more functionality added

   chain = KinematicChain(node, basefame, tipframe, expectedjointnames)

      Initialize the kinematic chain, reading from the URDF message on
      the topic '/robot_description', sent by the robot_state_publisher.
      Determine the kinematic steps walking from the baseframe to the
      tipframe.  This expects the active joints to match the given names.

   chain.report()

      Simply report the content of the kinematic chain (all steps)

   (ptip, Rtip, Jv, Jw) = chain.fkin(q)

      Compute the forward kinematics and return the results.


   Node:        As called
   Subscribe:   /robot_description      std_msgs/String

'''

import enum
import rclpy
import numpy as np

from rclpy.node                 import Node
from rclpy.qos                  import QoSProfile, DurabilityPolicy
from std_msgs.msg               import String
from urdf_parser_py.urdf        import Robot

# Grab the Utilities
from utils.TransformHelpers  import *


######################################################################
#################  HELPER CODE - FEEL FREE TO SKIP  ##################
######################################################################
#
#   Helper Functions: Report info and trigger an error
#
#   This uses the given Node's logger to post information (print) or
#   trigger an error.
#
def info(node, string):
    node.get_logger().info("KinematicChain: " + string)

def error(node, string):
    node.get_logger().error("KinematicChain: " + string)
    raise Exception(string)


#
#   Helper Function: Read URDF's HTML from /robot_description
#
#   This uses the given Node to read the URDF's HTML desctiption from
#   the standard /robot_description topic.
#
def read_HTML(node):
    # Report the action.
    info(node, "Waiting for the URDF to be published...")

    # Define the variable to receive the html and a callback function
    # to place the message content there.
    html = None
    def callback(msg):
        nonlocal html
        html = msg.data

    # Create a temporary subscriber to receive the URDF.  We use the
    # TRANSIENT_LOCAL durability, so that we see the last message
    # already published (if any).
    topic   = '/robot_description'
    quality = QoSProfile(durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1)
    sub     = node.create_subscription(String, topic, callback, quality)

    # Wait for the message.
    while html is None:
        rclpy.spin_once(node)

    # Destroy the subscriber and return the html!
    node.destroy_subscription(sub)
    return html


#
#   Helper Function: Parse HTML into the kinematic chain steps
#
#   Parse the given HTML to find the kinematic chain steps from
#   baseframe to tipframe.  It uses the given node to report problems
#   and errors.
#   
#   Look at the notability file I shared in the discord
#   Important: this function REQUIRES baseframe be the root of the URDF
#   (or at least, be in the same "branch" above teh tipframe).
#   if not, then the while loop fails when it reaches the root because
#   the root has no parents. Therefore, it alone is insufficient for 
#   finding a chain between two arbitrary links in a tree structure URDF.
#
#   Instead, the caller of this function is responsible for taking the
#   the non-root baseframe -> root chain and the tipframe -> root chain,
#   and appropriately combining them to get the non-root baseframe -> tipframe
#   chain.
#
def parse_HTML(node, html, baseframe, tipframe):
    # Convert the URDF string into a Robot object and report.
    robot = Robot.from_xml_string(html)
    info(node, f"Proccessing URDF for robot '{robot.name}'")
    info(node, f"Building chain from '{baseframe}' to '{tipframe}'")

    # Prepare the empty chain (list of kinematic steps).
    chain = []

    # Parse the Robot object into a list of URDF steps from the base
    # frame to the tip frame.  Search backwards, from the tip to the
    # base, as the robot could be a tree structure: while a parent may
    # have multiple children, every child has only one parent.  The
    # resulting chain of steps is unique.
    frame = tipframe
    while (frame != baseframe):
        # Look for the URDF joint to the parent frame.
        # in the line below, frame is a link, and joints is the list of all joints before that link (it should be unique)
        joints = [j for j in robot.joints if j.child == frame]
        if len(joints) == 0:
            error(node, f"Unable find joint connecting to '{frame}'")
        elif len(joints) != 1:
            error(node, f"Unable find unique joint connecting to '{frame}'")
        joint = joints[0]

        # Find the parent frame.
        if (joint.parent == frame):
            error(node, f"Joint '{joint.name}' connects '{frame}' to itself")
        frame = joint.parent

        # Check the type (use the above enumeration)
        if  (joint.type == 'revolute' or
             joint.type == 'continuous'):  type = JointType.REVOLUTE
        elif joint.type == 'prismatic':    type = JointType.LINEAR
        elif joint.type == 'fixed':        type = JointType.FIXED
        else:
            error(node, f"Joint '{joint.name}' has unknown type '{joint.type}'")

        # Check that the axis is normalized (of axis is expected).
        if type is JointType.FIXED:
            nlocal = None
        else:
            nlocal = n_from_URDF_axis(joint.axis)
            mag = np.sqrt(np.inner(nlocal, nlocal))
            if abs(mag - 1) > 1e-6:
                info(node, f"WARNING Joint '{joint.name}' axis normalized")
            nlocal = nlocal / mag

        # Grab the shift (or identity if none specified).
        if joint.origin is None:
            info(node, f"WARNING Joint '{joint.name}' has no <origin>")
            Tshift = Teye()
        else:
            Tshift = T_from_URDF_origin(joint.origin)

        # Convert the collected information into a single URDF step.
        # Note the axis (nlocal) is meaningless for a fixed joint.
        chain.insert(0, URDFStep(
            name=joint.name, type=type, Tshift=Tshift, nlocal=nlocal))

    # Return the chain.
    return chain


######################################################################
############################  MAIN CODE  #############################
######################################################################
#
#   Single URDF Step
#
#   This captures a single step from one frame to the next.  It be of type:
#
#     FIXED     Just a fixed T-matrix shift, nothing moving, not an active DOF.
#     REVOLUTE  A fixed T-matrix shift, followed by a rotation about an axis.
#     LINEAR    A fixed T-matrix shift, followed by a transation along an axis.
#
#   It contains several pieces of permanent data (coming from the URDF):
#
#     name      String showing the name
#     type      One of the above
#     Tshift    Fixed shift: Transform of this frame w.r.t. previous frame
#     nlocal    Joint axis (if applicable) in this local frame
#
#   We also add information how this relates to the active joints:
#
#     dof       If an active dof (not FIXED), the dof number
#
#   And this provides repr() and str() methods to display this information.
#

# Define the joint types.
class JointType(enum.Enum):
    FIXED    = 0
    REVOLUTE = 1
    LINEAR   = 2

# Define a single step in the URDF (kinematic chain).
# maybe TODO: add a joint name field for use in identification in the future,
# so that each jacobian consistently has 29 columns
# maybe TODO: add parent and child link name fields
# 
class URDFStep():
    def __init__(self, name, type, Tshift, nlocal):
        # Store the permanent/fixed/URDF data.
        self.name   = name      # Joint name
        self.type   = type      # Joint type (per above enumeration)
        self.Tshift = Tshift    # Fixed transform w.r.t. previous frame
        self.nlocal = nlocal    # Joint axis in this local frame

        # Match against the joint numbers
        self.dof    = None      # Joint DOF number (or None if FIXED)

    # Return a compact representation
    def __repr__(self):
        return ((f"{self.type.name:8} ") +
                (" "*6 if self.dof is None else f"DOF #{self.dof}") +
                (f" '{self.name}'"))

    # Return a complete multi-line description
    def __str__(self, prefix="step."):
        space = " " * (len(prefix) + 8)
        return (
            "-" * (len(prefix) + 31) + "\n" +
            f"{prefix}name    '{self.name}'\n" +
            f"{prefix}type    {self.type.name}\n" +
            f"{prefix}Tshift  {str(self.Tshift).replace("\n", "\n"+space)}\n" +
            f"{prefix}nlocal  {str(self.nlocal)}\n" +
            f"{prefix}dof     {str(self.dof)}\n")


#
#   Kinematic Chain Object
#
#   This stores the information provided by the URDF in the form of
#   kinematic chain (list of steps).  In particular, see the fkin()
#   function, as it walks up the chain to determine the transforms.
#   rootframe is the parent of all links, usually pelvis for humanoid
#

# Define the full kinematic chain

class KinematicChain():
    # Initialization - load the URDF and set up the chain.
    def __init__(self, node, rootframe, expectedjointnames, urdf):
        # Store the node (so we can properly report errors later).
        self.node = node
        self.rootframe = rootframe

        robot = Robot.from_xml_string(urdf)
        self.joints = [] # We create this list because traversing single branches is insufficient (a humanoid is
                         # a tree linkage) so we maintain a "database" of every joint, this also gives us flexibility
                         # for future alternate tasks.

        for j in robot.joints:
            self.joints.append({
                "name": j.name,
                "parent": j.parent,
                "child": j.child,
                "Tshift": T_from_URDF_origin(j.origin) if j.origin is not None else Teye(),
                "axis": n_from_URDF_axis(j.axis) if j.type == 'revolute' else None, # only relevant joints for us are revolute joints
            })
        
        self.jointnames = [j['name'] for j in self.joints if j['axis'] is not None]
        if self.jointnames != list(expectedjointnames):
            error(node, "URDF joints do not match the expected names: " + str(expectedjointnames)
                  + "\nURDF joints: " + str(self.jointnames))
                    
        self.dof = {name: i for i, name in enumerate(self.jointnames)} # List of dof id's, essentially each revolute joint is given
                                                                       # a 0-indexed id
        self.dofs = len(self.dof)
        
        self.links = {}
        for link in robot.links:
            if link.inertial is not None:
                self.links[link.name] = {"mass": link.inertial.mass, "origin": np.array(link.inertial.origin.xyz)}
        if self.rootframe not in self.links:
            error(node, f"URDF links don't contain the provided rootframe of {self.rootframe}. URDF links: {list(self.links)}")

        self.chains = {self.rootframe: []} # This is to essentially to map the joints that contribute to the motion of a given link wrt pelvis.
                                     # When calculating the Jacobian, this allows us to compute the total translational contribution of
                                     # each joint leading up to link in question. The keys are the link name and the values are a list
                                     # of the joints specified by their dof id. 

        for joint in self.joints:
            parent = self.chains[joint['parent']] #this is the list of joint dof ids that contribute to the movement of the parent link
            if joint['axis'] is not None:
                parent = parent + [(self.dof[joint['name']])]
            self.chains[joint['child']] = parent  #the child link contribution is the parent's joint dof id list, plus this joint


    # # Report the details of the chain (of each step).
    # def report(self):
    #     info(self.node, ("The chain steps are:\n" +
    #                      "".join(str(step) for step in self.chain)))

    """
    For a given joint position q, gives a dictionary of the T matrix of each link wrt the rootframe defined in init,
    gives a list of joint_positions wrt rootframe, and gives a list of joint revolute axes wrt rootframe
    """
    def fkin_compute_T_dict(self, q):
        if (len(q) != self.dofs):
            error(self.node, "Given %d joint angles, expected %d" %(len(q), self.dofs))

        joint_positions = np.zeros((self.dofs, 3))
        joint_axes = np.zeros((self.dofs, 3))
        T = {self.rootframe: Teye()} # list of transformations associated with joints AND links
        for joint in self.joints:
            Tjoint = T[joint['parent']] @ joint['Tshift'] # this only works as expected if all parents come before children 
                                                # in the URDF, which for the URDF we have is true
            if joint['axis'] is not None:
                i = self.dof[joint['name']]
                Tjoint = Tjoint @ T_from_Rp(Rotn(joint['axis'], q[i]), pzero())
                joint_positions[i] = p_from_T(Tjoint)
                joint_axes[i] = R_from_T(Tjoint) @ joint['axis']
            T[joint['child']] = Tjoint # the link which is a child of this joint k's frame should also have its frame be the same frame 
                                # as the joint k.
        return T, joint_positions, joint_axes

    """
    For a given tipframe (link) and joint position q, gives the position p, rotation R, velocity jacobian Jv,
    and rotation jacobian Jw with respect to the rootframe defined in init. For Jacobians, the columns
    representing joints that have no contribution to the specified tip are still there, just a 0 column.
    This ensures all returned Jacobians have the same dimension, regardless of tipframe
    """
    def fkin_root(self, tipframe, q):
        # compute the T matrix wrt rootframe (pelvis) of each link
        T, joint_positions, joint_axes = self.fkin_compute_T_dict(q)

        # Use T matricies to calculate tip position and orientaiton w.r.t the rootframe
        p = p_from_T(T['right_ankle_roll_link'])
        R = R_from_T(T['right_ankle_roll_link'])

        # Use joint_axes and joint_positions to calculate Jacobian wrt the rootframe
        Jv = np.zeros((3, self.dofs))
        Jw = np.zeros((3, self.dofs))
        for i in self.chains['right_ankle_roll_link']:
            Jv[:, i] = cross(joint_axes[i], p - joint_positions[i]) # pf and joint_positions also in pelvis frame
            Jw[:, i] = joint_axes[i]

        return p, R, Jv, Jw

    """
    For a given link and joint position q, gives the position of the center of mass of *just that link* (the mass
    distribution of other links do not contribute to this result), and the Jacobian which can be used to compute
    the translational veloctiy of *just that link*. The Jacobian output is 3xnum_joints regardless of link choice.
    """
    def fkin_single_link_COM(self, link_name, q):
        # rotate the COM position vector whose coords are w.r.t. the joint before it into the root frame
        # and also shift by the shift of the joint prior w.r.t to the root frame.
        p_com = R_from_T(T[link_name]) @ link['origin'] + p_from_T(T[name]) 
        TODO: instead of having every function call fkin_compute_T_dict, just require that main.py's update()
        call fkin_compute_T_dict, and then have fkin_compute_T_dict save to self.T etc so that each function
        here can access those values without having to redo computation
        
        return p_com, Jv_com

    # TODO: document this as the fkin which gives the COM, not the fkin to a general link
    # TODO: refactor this function to separate the distinct functionalities
    # TODO: maybe remove all the rotation outputs from this function, seeing COM is purely translational
    def fkin_COM(self, q):
        # compute the T matrix wrt rootframe (pelvis) of each link
        T, joint_positions, joint_axes = self.fkin_compute_T_dict(q)

        com = {} # for each link, stores centers of masses wrt root frame
        total_mass = 0.0
        weighted_sum = np.zeros(3)
        for name, link in self.links.items():
            com[name] = R_from_T(T[name]) @ link['origin'] + p_from_T(T[name]) # rotate the COM position vector whose coords
                                                                             # are w.r.t. the joint before it into the root frame
                                                                             # and also shift by the shift of the joint prior w.r.t
                                                                             # to the root frame.
            total_mass += link['mass']
            weighted_sum += link['mass'] * com[name]

        # both ptip and rtip are in the root (pelvis) frame
        ptip = weighted_sum / total_mass # ptip is really just com but this naming is to make it clear this is the task outputted
        rtip = np.eye(3)
        Jv = np.zeros((3,self.dofs)) # 3 x 29
        Jw = np.zeros((3, self.dofs))

        #TODO: maybe refactor to have fkin function that calculates J to each link's COM, then do weighted additions directly on 3x29 J matricies
        for name, link in self.links.items():
            for i in self.chains[name]: # for each link, iterate over the joints influencing it and thus influencing the total CoM
                Jv[:, i] += (link['mass'] / total_mass) * cross(joint_axes[i], com[name] - joint_positions[i])

        # Jacobians of the right foot velocity and angular velocity w.r.t to the PELVIS frame
        pf = p_from_T(T['right_ankle_roll_link']) # In pelvis frame
        Rf = R_from_T(T['right_ankle_roll_link']) # rotion of the right foot in the pelvis frame
        Jvf = np.zeros((3, self.dofs))
        Jwf = np.zeros((3, self.dofs))
        for i in self.chains['right_ankle_roll_link']:
            Jvf[:, i] = cross(joint_axes[i], pf - joint_positions[i]) # pf and joint_positions also in pelvis frame
            Jwf[:, i] = joint_axes[i]
        
        # World frame here is really just the frame of the foot which we define as "planted" in the world
        pworld = Rf.T @ (ptip - pf)
        Jvworld = Rf.T @ (Jv - Jvf + crossmat(ptip - pf) @ Jwf)

        return pworld, rtip, Jvworld, Jw



    # Compute the forward kinematics!
    # def fkin(self, q):
    #     # Check the number of joints
    #     if (len(q) != self.dofs):
    #         error(self.node, "Given %d joint angles, expected %d" %
    #               (len(q), self.dofs))
    #
    #     ### INITIALIZE ###
    #     # We will build up three lists.  For each DOF (non-fixed, active
    #     # step) collect the type, position (pi), axis (ni) w.r.t. the base.
    #     type = []
    #     p    = []
    #     n    = []
    #
    #     # Initialize the T matrix to walk up the chain, w.r.t. the base frame!
    #     T = Teye()
    #     ### PHASE 1: WALK UP THE CHAIN ###
    #     # We walk the chain, one URDF step at a time, adjusting T as we
    #     # go.  Each step could be a fixed or active URDF joint.
    #     for step in self.chain:
    #
    #         """
    #           The T varable is the T matrix of a step w.r.t. world.
    #           As the loop iterates over steps, adjust the T matrix to
    #           incorporate the step (move up the chain).
    #
    #           Note the step is of type URDFStep (see above) and contains:
    #             step.Tshift     Fixed transform w.r.t. the previous frame
    #             step.nlocal     Joint axis in the local (post-shift) frame
    #             step.dof        Joint number
    #           which also tell us
    #             q[step.dof]     Joint position (angle or displacement)
    #         """
    #
    #         # Take action based on the joint type: Move the transform T
    #         # up the kinematic chain (remaining w.r.t. the base frame).
    #         if step.type is JointType.REVOLUTE:
    #             # Revolute is a shift followed by a rotation:
    #             T = T @ step.Tshift @ T_from_Rp(Rotn(step.nlocal, q[step.dof]), pzero())
    #
    #         elif step.type is JointType.LINEAR:
    #             # Linear is a shift followed by a translation:
    #             T = T @ step.Tshift @ T_from_Rp(Reye(), step.nlocal * q[step.dof])
    #
    #         else:
    #             # Fixed is only a shift.
    #             T = T @ step.Tshift
    #
    #
    #         # For active joints (our DOFs), store the type, positon (pi),
    #         # and axis (ni) info, w.r.t. the base frame.
    #         if step.type != JointType.FIXED:
    #             type.append(step.type)
    #             p.append(p_from_T(T))
    #             n.append(R_from_T(T) @ step.nlocal)
    #
    #     # Collect the tip information.
    #     ptip = p_from_T(T)
    #     Rtip = R_from_T(T)
    #
    #     ### PHASE 2: USE ABOVE INFOMATION TO BUILD THE JACOBIAN ###
    #     # Collect the Jacobian for each active joint.
    #     Jv = np.zeros((3,self.dofs))
    #     Jw = np.zeros((3,self.dofs))
    #     for i in range(self.dofs):
    #
    #         """
    #           Calculate the Jacobian.
    #
    #           This loops over the dofs, effectively ignoring the fixed
    #           URDF joints.  They do not enter into the Jacobian.
    #
    #           After having walked up the chain above, we now have:
    #           type[i]   Joint type
    #           p[i]      Joint position w.r.t. world
    #           n[i]      Joint axis w.r.t. world
    #         """
    #
    #         # Fill in the appropriate Jacobian column based on the
    #         # type.  The Jacobian (like the data) is w.r.t. the base.
    #         if type[i] is JointType.REVOLUTE:
    #             # Revolute is a rotation:
    #
    #             Jv[:,i] = cross(n[i], ptip - p[i])
    #             Jw[:,i] = n[i]
    #
    #         elif type[i] is JointType.LINEAR:
    #             # Linear is a translation:
    #
    #             Jv[:,i] = n[i]
    #             Jw[:,i] = pzero()
    #
    #
    #     # Return the info
    #     return (ptip, Rtip, Jv, Jw)
