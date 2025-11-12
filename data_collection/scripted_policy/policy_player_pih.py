import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

import robosuite as suite
import robosuite.macros as macros
macros.IMAGE_CONVENTION = "opencv"

from .policy_player import PolicyPlayer

import copy
from utils.transform_utils import SE3_log_map, SE3_exp_map

class PolicyPlayerPIH(PolicyPlayer):
    def __init__ (self, env, mode="random", grid_num=None, render=True):
        super().__init__(env, render)
        '''
        Playing of scripted policy for the two-arm peg-in-hole environment
        env: TwoArmPegInHole environment
        mode: str, the mode of the policy player, can be "random" or "grid"
        render: bool, whether to render the environment

        NOTE: The waypoints are hardcoded in the setup_waypoints function
        NOTE: Observations are modified to be the "local"
        For example, obs['robot0_eef_pos'] is the position of the robot0 end-effector in the robot0 base frame
        obs['robot0_eef_quat_site'] is the orientation of the robot0 end-effector in the robot0 base frame

        NOTE outputs only rollout, composed of 
        rollout["observations"] = [obs0, obs1, obs2, ...]
        obs0: dictionary with observation keys
        rollout["actions"] = [action0, action1, action2, ...] 
        action0: numpy array of shape (14,) with the action for robot0 and robot1

        Now the preprocessing on the observation is not needed.
        '''

        #TODO(JS) Update the Policy player so that the actions are in the P-control action towards the waypoints
        
        if mode not in ["random", "grid"]:
            raise ValueError("Mode must be either 'random' or 'grid'")
        self.mode = mode
        if self.mode == "grid":
            self.grid_num = grid_num # the whole grid will be self.grid_num x self.grid_num

        # Rotation matrix of robots for the home position, both in their own base frame
        self.R_be_home = np.array([[0, 1, 0],
                                  [1, 0, 0],
                                  [0, 0, -1]])
        
        self.R_hole_default = np.array([[0, 0, 1],
                                        [0, -1, 0],
                                        [1, 0, 0]])
        
        self.R_hole_world = R.from_euler('xyz', [np.pi/2, -np.pi/2, 0]).as_matrix() # the rotation matrix of the hole in the world frame
        self.p_hole_world = np.array([0, -0.1, 1.07]) # the position of the hole in the world frame

        ## Define the transformation from the end-effector to the target
        self.hole_pose_robot1_eef = np.eye(4)
        self.hole_pose_robot1_eef[:3, 3] = np.array([0, 0, 0.17])

        peg_length = self.env.peg_length

        self.peg_pose_robot0_eef = np.eye(4)
        self.peg_pose_robot0_eef[:3, 3] = np.array([0, 0, 2*peg_length])

        obs = self.reset(grid_point=[0, 0], seed=0) # reset the environment to get the initial observation (dummy grid point and seed)

        robot0_init_rotm_world = R.from_quat(obs['robot0_eef_quat_site'], scalar_first = False).as_matrix()
        robot1_init_rotm_world = R.from_quat(obs['robot1_eef_quat_site'], scalar_first = False).as_matrix()

        self.max_step_move = int(15 * self.control_freq) # 15 seconds
        self.max_step_grip = int(2 * self.control_freq)

    def convert_target_to_eef_base(self, target_pos_world, target_rotm_world, robot_index):
        if robot_index == 0 or robot_index == "robot0" or robot_index == "0":
            target_pose_world = np.eye(4)
            target_pose_world[:3, 3] = target_pos_world
            target_pose_world[:3,:3] = target_rotm_world

            robot_base_pose_world = np.eye(4)
            robot_base_pose_world[:3, 3] = self.robot0_base_pos
            robot_base_pose_world[:3, :3] = self.robot0_base_ori_rotm

            eef_base_pose = np.linalg.inv(robot_base_pose_world) @ target_pose_world @ np.linalg.inv(self.peg_pose_robot0_eef)
            return eef_base_pose[:3, 3], eef_base_pose[:3, :3]
        
        elif robot_index == 1 or robot_index == "robot1" or robot_index == "1":
            target_pose_world = np.eye(4)
            target_pose_world[:3, 3] = target_pos_world
            target_pose_world[:3,:3] = target_rotm_world

            robot_base_pose_world = np.eye(4)
            robot_base_pose_world[:3, 3] = self.robot1_base_pos
            robot_base_pose_world[:3, :3] = self.robot1_base_ori_rotm

            eef_base_pose = np.linalg.inv(robot_base_pose_world) @ target_pose_world @ np.linalg.inv(self.hole_pose_robot1_eef)
            return eef_base_pose[:3, 3], eef_base_pose[:3, :3]


    def reset(self, grid_point, seed = 0):
        """
        Resetting environment. Re-initializing the waypoints too.
        """
        np.random.seed(seed)
        obs = self.env.reset()

        self.rollout = {}
        self.rollout["observations"] = []
        self.rollout["actions"] = []

        # jnt_id_0 = self.env.sim.model.joint_name2id("gripper0_right_finger_joint") #gripper0_right_finger_joint, gripper0_right_right_outer_knuckle_joint
        # self.qpos_index_0 = self.env.sim.model.jnt_qposadr[jnt_id_0]
        # jnt_id_1 = self.env.sim.model.joint_name2id("gripper1_right_finger_joint") #gripper0_right_finger_joint, gripper0_right_right_outer_knuckle_joint
        # self.qpos_index_1 = self.env.sim.model.jnt_qposadr[jnt_id_1]

        # self.gripper_action = [] # contains {"robot0_gripper": action0[-1], "robot0_gripper": action1[-1]}
        self.setup_waypoints(grid_point)

        return obs

    def setup_waypoints(self, grid_point):
        self.waypoints = []

        ## robot0 is the one who has the peg (left arm in the default configuration)
        ## robot1 is the one who has the hole (right arm in the default configuration)

        #NOTE(JS) we could randomize the hole position and orientation
        p_noise = np.random.uniform(-1, 1, size=3) * 0.01 # 1cm
        theta_noise = np.random.uniform(-1, 1, size=3) * 10 / 180 * np.pi # 10 degrees

        self.p_hole_world += p_noise
        self.R_hole_world = self.R_hole_world @ R.from_euler('xyz', theta_noise).as_matrix()

        # hole_pos_robot0 = self.robot0_base_ori_rotm.T @ (self.p_hole_world - self.robot0_base_pos)
        # hole_rotm_robot0 = self.robot0_base_ori_rotm.T @ self.R_hole_world

        # hole_pos_robot1 = self.robot1_base_ori_rotm.T @ (self.p_hole_world - self.robot1_base_pos)
        # hole_rotm_robot1 = self.robot1_base_ori_rotm.T @ self.R_hole_world


        # move robot0 and robot1 to the ready-pose
        waypoint = {}
        waypoint["property"] = "move"
        waypoint["robot0"] = {
            "goal_pos" : np.array([0.4, 0, 0.5]),
            "goal_rotm" : self.R_be_home,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.1,
        }
        waypoint["robot1"] = {
            "goal_pos" : np.array([0.4, 0, 0.3]),
            "goal_rotm" : self.R_be_home @ R.from_euler('xyz', [0, 0, np.pi/2]).as_matrix(),
            "gripper" : None, # gripper is not used,
            "threshold" : 0.1,
        }
        self.waypoints.append(waypoint)

        # robot0 stays the same, robot1 moves to the hole pose
        hole_pos_robot1, hole_rotm_robot1 = self.convert_target_to_eef_base(self.p_hole_world, self.R_hole_world, 1)
        waypoint = {}
        waypoint["property"] = "move"
        waypoint["robot0"] = {
            "goal_pos" : np.array([0.4, 0, 0.5]),
            "goal_rotm" : self.R_be_home,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.05,
        }
        waypoint["robot1"] = {
            "goal_pos" : hole_pos_robot1,
            "goal_rotm" : hole_rotm_robot1,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.05,
        }
        self.waypoints.append(waypoint)

        # robot0 moves to the align pose, robot1 stays the same
        p_peg_world = self.p_hole_world + self.R_hole_world @ np.array([0.16, 0, 0])
        R_peg_world = self.R_hole_world @ R.from_euler('zyx', [0, -np.pi/2, -np.pi/2]). as_matrix()

        # print(f"p_peg_world: {p_peg_world}, R_peg_world: {R_peg_world}")
        peg_pos_robot0, peg_rotm_robot0 = self.convert_target_to_eef_base(p_peg_world, R_peg_world, 0)

        # print(f"p_peg_robot0: {peg_pos_robot0}, R_peg_robot0: {peg_rotm_robot0}")
        waypoint = {}
        waypoint["property"] = "move"
        waypoint["robot0"] = {
            "goal_pos" : peg_pos_robot0,
            "goal_rotm" : peg_rotm_robot0,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.01,
        }
        waypoint["robot1"] = {
            "goal_pos" : hole_pos_robot1,
            "goal_rotm" : hole_rotm_robot1,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.01,
        }
        self.waypoints.append(waypoint)

        # robot0 inserts the peg into the hole, robot1 stays the same
        p_peg_world = self.p_hole_world + self.R_hole_world @ np.array([-0.15, 0, 0])

        peg_pos_robot0, peg_rotm_robot0 = self.convert_target_to_eef_base(p_peg_world, R_peg_world, 0)

        waypoint = {}
        waypoint["property"] = "move"
        waypoint["robot0"] = {
            "goal_pos" : peg_pos_robot0,
            "goal_rotm" : peg_rotm_robot0,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.01,
        }
        waypoint["robot1"] = {
            "goal_pos" : hole_pos_robot1,
            "goal_rotm" : hole_rotm_robot1,
            "gripper" : None, # gripper is not used,
            "threshold" : 0.01,
        }
        self.waypoints.append(waypoint)
    
    def get_demo(self, seed, grid_point=None):
        """
        Main file to get the demonstration data
        """

        if self.mode == "grid" and grid_point is None:
            raise ValueError("Grid point must be specified in grid mode")
        last_obs = self.reset(grid_point, seed)

        for waypoint in self.waypoints:
            obs = self.execute_waypoints(waypoint, last_obs)
            # print("waypoint finished, sleeping for 1 second")
            # time.sleep(2)
            last_obs = obs

        # time.sleep(2)

        action = self.rollout["actions"][-1]

        # for i in range(1000):
        #     obs, reward, done, info = self.env.step(action)
        #     # self.rollout["observations"].append(self.process_obs(obs))
        #     # self.rollout["actions"].append(np.zeros(self.n_action))
        
        return self.rollout

    
            