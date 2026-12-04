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



######################################################################
############################  MAIN CODE  #############################
######################################################################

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

        #change to baseframe
        (p_tip_COM_wrt_base, 
         R_tip_COM_wrt_base, 
         Jv_tip_COM_wrt_base,
         Jw_tip_COM_wrt_base) = self.change_of_base_frame(p_tip_COM, R_tip_COM, Jv_tip_COM, Jw_tip_COM, base_frame)
        return p_tip_COM_wrt_base, R_tip_COM_wrt_base, Jv_tip_COM_wrt_base, Jw_tip_COM_wrt_base

    def link_repulsion_joint_torques(self, k):
        """Returns the torque that would be felt at each joint if the center of mass of each link repelled each other
        with a k/r force. 
        """
        
        # Loop through links and save position and Jacobian
        # I acknowledge this is a second loop through fkin_single_link_COM_root (it's already done once in fkin_overall_COM_root),
        # But I did this to not have to mess with storing the data or passing the data back and forth
        link_COM_fkin_data = {}
        for name, link in self.links.items():
            p_COM, _, Jv_COM, _ = self.fkin_single_link_COM_root(name)
            link_COM_fkin_data[name] = {"p": p_COM, "J": Jv_COM}

        # Loop through links and calculate the repulsion force due to all other links, then add to total joint torque
        total_joint_torque = np.zeros(self.dofs)
        for name1, fkin_data1 in link_COM_fkin_data.items():
            force_at_link = np.zeros(3)
            for name2, fkin_data2 in link_COM_fkin_data.items():
                if name2 != name1:
                    v = fkin_data1["p"] - fkin_data2["p"]
                    vmag = np.linalg.norm(v)
                    if vmag > 1e-3:
                        vnorm = v / vmag
                        force_at_link += k * vnorm / vmag
            joint_torque_contribution = fkin_data1["J"].T @ force_at_link # Nov 18 lecture on dynamics
            total_joint_torque += joint_torque_contribution

        return joint_torque_contribution

