import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

import robosuite as suite
import robosuite.macros as macros
macros.IMAGE_CONVENTION = "opencv"

import copy
from utils.transform_utils import SE3_log_map, SE3_exp_map

class PolicyPlayer:
    def __init__ (self, env, render=False):
        '''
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
        
        self.env = env
        self.render = render

        self.control_freq = env.control_freq
        self.dt = 1.0 / self.control_freq
        self.max_time = 10
        self.max_steps = int(self.max_time / self.dt)

        # Extract the base position and orientation (quaternion) from the simulation data
        robot0_base_body_id = self.env.sim.model.body_name2id("robot0_base") # possible: 'robot0_base', 'robot0_fixed_base_link', 'robot0_shoulder_link'
        self.robot0_base_pos = self.env.sim.data.body_xpos[robot0_base_body_id]
        self.robot0_base_ori_rotm = self.env.sim.data.body_xmat[robot0_base_body_id].reshape((3,3))

        robot1_base_body_id = self.env.sim.model.body_name2id("robot1_base")
        self.robot1_base_pos = self.env.sim.data.body_xpos[robot1_base_body_id]
        self.robot1_base_ori_rotm = self.env.sim.data.body_xmat[robot1_base_body_id].reshape((3,3))

        # Rotation matrix of robots for the home position, both in their own base frame
        self.R_be_home = np.array([[0, 1, 0],
                                  [1, 0, 0],
                                  [0, 0, -1]])

        self.n_action = self.env.action_spec[0].shape[0]

        self.rollout = {}
        self.rollout["observations"] = []
        self.rollout["actions"] = [] 

    def reset(self, ):
        raise NotImplementedError("Reset method should be implemented in the subclass")

    def setup_waypoints(self,):
        raise NotImplementedError("Setup waypoints method should be implemented in the subclass")
        
    #alpha = 0.75 was working
    def convert_action_robot(self, robot_pos, robot_rotm, robot_goal_pos, robot_goal_rotm, robot_gripper, alpha = 0.5):
        action = np.zeros(int(self.n_action/2))

        g = np.eye(4)
        g[0:3, 0:3] = robot_rotm
        g[0:3, 3] = robot_pos

        gd = np.eye(4)
        gd[0:3, 0:3] = robot_goal_rotm
        gd[0:3, 3] = robot_goal_pos

        xi = SE3_log_map(np.linalg.inv(g) @ gd)

        gd_modified = g @ SE3_exp_map(alpha * xi)

        action[0:3] = gd_modified[:3,3]
        action[3:6] = R.from_matrix(gd_modified[:3,:3]).as_rotvec()

        if robot_gripper is not None:
            action[6] = robot_gripper

        return action
    
    
    def get_poses(self, obs):
        robot0_pos_world = obs['robot0_eef_pos']
        robot0_rotm_world = R.from_quat(obs['robot0_eef_quat_site']).as_matrix()

        robot1_pos_world = obs['robot1_eef_pos']
        robot1_rotm_world = R.from_quat(obs['robot1_eef_quat_site']).as_matrix()

        robot0_pos = self.robot0_base_ori_rotm.T @ (robot0_pos_world - self.robot0_base_pos)
        robot0_rotm = self.robot0_base_ori_rotm.T @ robot0_rotm_world

        robot1_pos = self.robot1_base_ori_rotm.T @ (robot1_pos_world - self.robot1_base_pos)
        robot1_rotm = self.robot1_base_ori_rotm.T @ robot1_rotm_world
        
        return robot0_pos, robot0_rotm, robot1_pos, robot1_rotm
    
    def check_arrived(self, pos1, rotm1, pos2, rotm2, threshold = 0.05):
        pos_diff = pos1 - pos2
        rotm_diff = rotm2.T @ rotm1

        distance = np.sqrt(0.5 * np.linalg.norm(pos_diff)**2 + np.trace(np.eye(3) - rotm_diff))

        if distance < threshold:
            return True
        else:
            return False
        
    def execute_waypoints(self, waypoint, last_obs):
        obs = last_obs
        robot0_arrived = False
        robot1_arrived = False

        if waypoint['property'] == "move":
            max_step = self.max_step_move
        elif waypoint['property'] == "grasp":
            max_step = self.max_step_grip
        
        for step in range(max_step):
            robot0_pos, robot0_rotm, robot1_pos, robot1_rotm = self.get_poses(obs)

            goal_pos0 = waypoint['robot0']["goal_pos"]
            goal_rotm0 = waypoint['robot0']["goal_rotm"]
            action0 = self.convert_action_robot(robot0_pos, robot0_rotm, goal_pos0, goal_rotm0, waypoint['robot0']["gripper"])

            goal_pos1 = waypoint['robot1']["goal_pos"]
            goal_rotm1 = waypoint['robot1']["goal_rotm"]
            action1 = self.convert_action_robot(robot1_pos, robot1_rotm, goal_pos1, goal_rotm1, waypoint['robot1']["gripper"])

            action = np.hstack([action0, action1])

            next_obs, reward, done, info = self.env.step(action)

            self.rollout["observations"].append(self.process_obs(obs))
            self.rollout["actions"].append(action)

            obs = next_obs

            if self.render:
                self.env.render()

            if waypoint['property'] == "move":
                if self.check_arrived(robot0_pos, robot0_rotm, goal_pos0, goal_rotm0) and self.check_arrived(robot1_pos, robot1_rotm, goal_pos1, goal_rotm1):
                    break
            else:
                pass

        last_obs = obs

        return last_obs

    
    def get_demo(self):
        raise NotImplementedError("Get demo method should be implemented in the subclass")

    def process_obs(self, obs):

        processed_obs = copy.deepcopy(obs)
        robot0_pos, robot0_rotm, robot1_pos, robot1_rotm = self.get_poses(obs)

        processed_obs['robot0_eef_pos'] = robot0_pos
        processed_obs['robot0_eef_quat_site'] = R.from_matrix(robot0_rotm).as_quat()

        processed_obs['robot1_eef_pos'] = robot1_pos
        processed_obs['robot1_eef_quat_site'] = R.from_matrix(robot1_rotm).as_quat()

        # if self does not have qpos_index_0 and qpos_index_1, then we pass them
        if not hasattr(self, 'qpos_index_0') or not hasattr(self, 'qpos_index_1'):
            return processed_obs

        processed_obs['robot0_gripper_pos'] = self.env.sim.data.qpos[self.qpos_index_0]
        processed_obs['robot1_gripper_pos'] = self.env.sim.data.qpos[self.qpos_index_1]

        return processed_obs
            