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


def read_HTML(node):
    """Helper Function: Read URDF's HTML from /robot_description

    This uses the given Node to read the URDF's HTML desctiption from
    the standard /robot_description topic.
    """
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
# def parse_HTML(node, html, baseframe, tipframe):
#     # Convert the URDF string into a Robot object and report.
#     robot = Robot.from_xml_string(html)
#     info(node, f"Proccessing URDF for robot '{robot.name}'")
#     info(node, f"Building chain from '{baseframe}' to '{tipframe}'")

#     # Prepare the empty chain (list of kinematic steps).
#     chain = []

#     # Parse the Robot object into a list of URDF steps from the base
#     # frame to the tip frame.  Search backwards, from the tip to the
#     # base, as the robot could be a tree structure: while a parent may
#     # have multiple children, every child has only one parent.  The
#     # resulting chain of steps is unique.
#     frame = tipframe
#     while (frame != baseframe):
#         # Look for the URDF joint to the parent frame.
#         # in the line below, frame is a link, and joints is the list of all joints before that link (it should be unique)
#         joints = [j for j in robot.joints if j.child == frame]
#         if len(joints) == 0:
#             error(node, f"Unable find joint connecting to '{frame}'")
#         elif len(joints) != 1:
#             error(node, f"Unable find unique joint connecting to '{frame}'")
#         joint = joints[0]

#         # Find the parent frame.
#         if (joint.parent == frame):
#             error(node, f"Joint '{joint.name}' connects '{frame}' to itself")
#         frame = joint.parent

#         # Check the type (use the above enumeration)
#         if  (joint.type == 'revolute' or
#              joint.type == 'continuous'):  type = JointType.REVOLUTE
#         elif joint.type == 'prismatic':    type = JointType.LINEAR
#         elif joint.type == 'fixed':        type = JointType.FIXED
#         else:
#             error(node, f"Joint '{joint.name}' has unknown type '{joint.type}'")

#         # Check that the axis is normalized (of axis is expected).
#         if type is JointType.FIXED:
#             nlocal = None
#         else:
#             nlocal = n_from_URDF_axis(joint.axis)
#             mag = np.sqrt(np.inner(nlocal, nlocal))
#             if abs(mag - 1) > 1e-6:
#                 info(node, f"WARNING Joint '{joint.name}' axis normalized")
#             nlocal = nlocal / mag

#         # Grab the shift (or identity if none specified).
#         if joint.origin is None:
#             info(node, f"WARNING Joint '{joint.name}' has no <origin>")
#             Tshift = Teye()
#         else:
#             Tshift = T_from_URDF_origin(joint.origin)

#         # Convert the collected information into a single URDF step.
#         # Note the axis (nlocal) is meaningless for a fixed joint.
#         chain.insert(0, URDFStep(
#             name=joint.name, type=type, Tshift=Tshift, nlocal=nlocal))

#     # Return the chain.
#     return chain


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
# class JointType(enum.Enum):
#     FIXED    = 0
#     REVOLUTE = 1
#     LINEAR   = 2

# Define a single step in the URDF (kinematic chain).
# 
# class URDFStep():
#     def __init__(self, name, type, Tshift, nlocal):
#         # Store the permanent/fixed/URDF data.
#         self.name   = name      # Joint name
#         self.type   = type      # Joint type (per above enumeration)
#         self.Tshift = Tshift    # Fixed transform w.r.t. previous frame
#         self.nlocal = nlocal    # Joint axis in this local frame

#         # Match against the joint numbers
#         self.dof    = None      # Joint DOF number (or None if FIXED)

#     # Return a compact representation
#     def __repr__(self):
#         return ((f"{self.type.name:8} ") +
#                 (" "*6 if self.dof is None else f"DOF #{self.dof}") +
#                 (f" '{self.name}'"))

#     # Return a complete multi-line description
#     def __str__(self, prefix="step."):
#         space = " " * (len(prefix) + 8)
#         return (
#             "-" * (len(prefix) + 31) + "\n" +
#             f"{prefix}name    '{self.name}'\n" +
#             f"{prefix}type    {self.type.name}\n" +
#             f"{prefix}Tshift  {str(self.Tshift).replace("\n", "\n"+space)}\n" +
#             f"{prefix}nlocal  {str(self.nlocal)}\n" +
#             f"{prefix}dof     {str(self.dof)}\n")


class KinematicChain():
    """This stores the information provided by the URDF in the form of
    kinematic chain (list of steps).  In particular, see the fkin()
    functions, which walk up the chain to determine the transforms.
    rootframe is the parent of all links, usually pelvis for humanoid.
    """
    def __init__(self, node, rootframe, expectedjointnames, urdf):
        """Initialization - load the URDF and set up the chain.
        
        Reads through the urdf and produces four main attributes:
        self.joints: a list of dictionaries recording the properties of each choint
        sefl.dof: a dictionary that maps each joint name to a unique 0-indexed id
        self.links: a dictionary where the keys are the name of each link and the values are
                    dictionaries recording the mass and center of mass of each link
        self.chains: a dictionary where the keys the name of each link and the values are
                     lists of the ids of joints that affect the link

        See shared notability file for notes on the data structure of each attribute
        """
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

    def update_fkin_variables(self, q):
        """Must be called before using any other fkin method
        For a given joint position q, updates the stored dictionary of the T matrix of each link wrt the rootframe,
        updates the list of joint_positions wrt rootframe, and updates a list of joint revolute axes wrt rootframe
        """
        if (len(q) != self.dofs):
            error(self.node, "Given %d joint angles, expected %d" %(len(q), self.dofs))

        self.joint_positions = np.zeros((self.dofs, 3))
        self.joint_axes = np.zeros((self.dofs, 3))
        self.T = {self.rootframe: Teye()} # list of transformations associated with joints AND links
        for joint in self.joints:
            Tjoint = self.T[joint['parent']] @ joint['Tshift'] # this only works as expected if all parents come before children 
                                                # in the URDF, which for the URDF we have is true
            if joint['axis'] is not None:
                i = self.dof[joint['name']]
                Tjoint = Tjoint @ T_from_Rp(Rotn(joint['axis'], q[i]), pzero())
                self.joint_positions[i] = p_from_T(Tjoint)
                self.joint_axes[i] = R_from_T(Tjoint) @ joint['axis']

            # the link which is a child of this joint k's frame should also have its frame be the same frame as the joint k.
            self.T[joint['child']] = Tjoint 

    def fkin_root(self, tipframe):
        """Must call update_fkin_variables once every loop before using this method.
        For a given tipframe (link) and joint position q, gives the position p, rotation R, velocity jacobian Jv,
        and rotation jacobian Jw with respect to the rootframe defined in init. For Jacobians, the columns
        representing joints that have no contribution to the specified tip are still there, just a 0 column.
        This ensures all returned Jacobians have the same dimension, regardless of tipframe
        """
        # Use T matricies to calculate tip position and orientaiton w.r.t the rootframe
        p = p_from_T(self.T[tipframe])
        R = R_from_T(self.T[tipframe])

        # Use joint_axes and joint_positions to calculate Jacobian wrt the rootframe
        Jv = np.zeros((3, self.dofs))
        Jw = np.zeros((3, self.dofs))
        for i in self.chains[tipframe]:
            Jv[:, i] = cross(self.joint_axes[i], p - self.joint_positions[i]) # pf and joint_positions also in pelvis frame
            Jw[:, i] = self.joint_axes[i]

        return p, R, Jv, Jw

    def fkin_single_link_COM_root(self, link_name):
        """Must call update_fkin_variables once every loop before using this method.
        For a given link and joint position q, gives the position of the center of mass of *just that link* (the mass
        distribution of other links do not contribute to this result), and the Jacobian which can be used to compute
        the translational veloctiy of the COM of *just that link*.
        The Jacobian output is 3xnum_joints regardless of link choice.
        The orientation of the COM of a link is the same as the orientation of the link.
        """
        # rotate the COM position vector whose coords are w.r.t. the joint before it into the root frame
        # and also shift by the shift of the joint prior w.r.t to the root frame.
        p_COM = R_from_T(self.T[link_name]) @ self.links[link_name]['origin'] + p_from_T(self.T[link_name]) 
        R_COM = R_from_T(self.T[link_name])

        # for each link, iterate over the joints influencing it and thus influencing the total CoM
        Jv_COM = np.zeros((3,self.dofs)) # 3 x 29
        Jw_COM = np.zeros((3,self.dofs)) # 3 x 29
        for i in self.chains[link_name]: 
            Jv_COM[:, i] += cross(self.joint_axes[i], p_COM - self.joint_positions[i])
            Jw_COM[:, i] = self.joint_axes[i]

        return p_COM, R_COM, Jv_COM, Jw_COM

    def fkin_overall_COM_root(self):
        """Must call update_fkin_variables once every loop before using this method.
        At the joint position q, gives the position of the COM of the whole robot wrt rootframe, and
        gives the translational velocity Jacobian matrix (3 rows) which encodes how the COM of the whole
        robot moves (wrt rootframe) with joint velocity.
        """
        total_mass = 0.0
        p_COM_weighted_sum = np.zeros(3) # the weighted sum of every COM, wrt rootframe
        Jv_COM_weighted_sum = np.zeros((3, self.dofs)) #3 x 29
               
        for name, link in self.links.items():
            total_mass += link['mass']
            p_COM, _, Jv_COM, _ = self.fkin_single_link_COM_root(name)
            p_COM_weighted_sum += link['mass'] * p_COM
            Jv_COM_weighted_sum += link['mass'] * Jv_COM

        p_overall_COM = p_COM_weighted_sum / total_mass
        Jv_overall_COM = Jv_COM_weighted_sum / total_mass

        return p_overall_COM, Jv_overall_COM


    def change_of_base_frame(self, p_tip_wrt_root, R_tip_wrt_root, Jv_tip_wrt_root, Jw_tip_wrt_root, base_frame_name):
        """Must call update_fkin_variables once every loop before using this method.
        For a set of given p, R, Jv, Jw describing a tip frame, which are assumed to
        be expressed wrt the common rootframe (usually pelvis), this method returns 
        those tip frame values wrt the provided base_frame (such as 'right_ankle_roll_link').

        See shared notability file for these equations written in more conventional algebraic style
        """
        if base_frame_name not in self.links:
            error(self.node, f"URDF links don't contain the provided baseframe of {base_frame_name}. URDF links: {list(self.links)}")
        
        # p, R, Jv, and Jw of baseframe wrt root frame
        p_base_wrt_root, R_base_wrt_root, Jv_base_wrt_root, Jw_base_wrt_root = self.fkin_root(base_frame_name)
        R_root_wrt_base = R_base_wrt_root.T

        # compute tip p, R, Jv, Jw wrt base frame
        p_base_to_tip_wrt_root = p_tip_wrt_root - p_base_wrt_root
        p_tip_wrt_base = R_root_wrt_base @ p_base_to_tip_wrt_root

        R_tip_wrt_base = R_root_wrt_base @ R_tip_wrt_root

        Jv_base_to_tip_wrt_root = Jv_tip_wrt_root - Jv_base_wrt_root
        Jv_tip_wrt_base = R_root_wrt_base @ (Jv_base_to_tip_wrt_root + crossmat(p_base_to_tip_wrt_root) @ Jw_base_wrt_root)

        Jw_tip_wrt_base = R_root_wrt_base @ (Jw_tip_wrt_root - Jw_base_wrt_root)

        return p_tip_wrt_base, R_tip_wrt_base, Jv_tip_wrt_base, Jw_tip_wrt_base

    def fkin_overall_COM_base(self, base_frame_name):
        """Must call update_fkin_variables once every loop before using this method.
        At the joint position q, gives the position of the COM of the whole robot wrt the provided baseframe, and
        gives the translational velocity Jacobian matrix (3 rows) which encodes how the COM of the whole
        robot moves (wrt base) with joint velocity.
        """
        p_overall_COM, Jv_overall_COM = self.fkin_overall_COM_root()

        #make up arbitrary R and Jw, as they don't apply to COM
        R = np.eye(3)
        Jw = np.zeros((3, self.dofs))

        #change to base frame
        p_tip_wrt_base, _, Jv_tip_wrt_base, _ = self.change_of_base_frame(p_overall_COM, R, Jv_overall_COM, Jw, base_frame_name)
        return p_tip_wrt_base, Jv_tip_wrt_base

    def fkin_tip_COM_base(self, tip_link, base_frame):
        """Must call update_fkin_variables once every loop before using this method.
        At the joint position q, gives the position of the COM of the tip wrt the provided baseframe, and
        gives the translational velocity Jacobian matrix (3 rows) which encodes how the tip moves (wrt base) 
        with joint velocity.
        """

        p_tip_COM, R_tip_COM, Jv_tip_COM, Jw_tip_COM = self.fkin_single_link_COM_root(tip_link)
        #make up arbitrary R and Jw, as they don't apply to COM
        # R = np.eye(3)
        # Jw = np.zeros((3, self.dofs))

        #change to baseframe
        (p_tip_COM_wrt_base, 
         R_tip_COM_wrt_base, 
         Jv_tip_COM_wrt_base,
         Jw_tip_COM_wrt_base) = self.change_of_base_frame(p_tip_COM, R_tip_COM, Jv_tip_COM, Jw_tip_COM, base_frame)
        return p_tip_COM_wrt_base, R_tip_COM_wrt_base, Jv_tip_COM_wrt_base, Jw_tip_COM_wrt_base

