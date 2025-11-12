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

class PolicyPlayerHandOver(PolicyPlayer):
    def __init__ (self, env, mode="random", grid_size=(5, 10), render= True, leader_robot="robot1", 
                  handover_height=(0.2, 0.4), handover_width=(-0.2, 0.2)):
        super().__init__(env, render)
        '''
        Playing of scripted policy for the two-arm handover role environment
        env: TwoArmHandoverRole environment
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

        NOTE: Adding Leader robot
        If leader robot is robot0, then robot0 will lead the handover process
        If leader robot is robot1, then robot1 will lead the handover process
        If leader robot is None, then both robots will follow the same waypoints

        Now the preprocessing on the observation is not needed.
        '''

        #TODO(JS) Update the Policy player so that the actions are in the P-control action towards the waypoints

        self.leader_robot = leader_robot
        assert self.leader_robot in ['robot0', 'robot1', None], "leader_robot must be either 'robot0', 'robot1' or None"
        
        if mode not in ["random", "grid"]:
            raise ValueError("Mode must be either 'random' or 'grid'")
        self.mode = mode
        if self.mode == "grid":
            self.grid_size = grid_size # the whole grid will be height x width = (self.grid_size[0] x self.grid_size[1])
            self.handover_height = handover_height
            self.handover_width = handover_width
            print(f"Handover height: {self.handover_height}, handover width: {self.handover_width}")

        obs = self.reset(grid_point=[0, 0], seed=0) # reset the environment to get the initial observation (dummy grid point and seed)

        robot0_init_rotm_world = R.from_quat(obs['robot0_eef_quat_site'], scalar_first = False).as_matrix()
        robot1_init_rotm_world = R.from_quat(obs['robot1_eef_quat_site'], scalar_first = False).as_matrix()

        self.max_step_move = int(15 * self.control_freq) # 15 seconds
        self.max_step_grip = int(2 * self.control_freq)



    def reset(self, grid_point, seed = 0):
        """
        Resetting environment. Re-initializing the waypoints too.
        """
        np.random.seed(seed)
        obs = self.env.reset()

        self.handle_length = self.env.hammer.handle_length
        if self.handle_length < 0.12 or self.handle_length > 0.18:
            raise ValueError("Hammer handle length must be between 0.12 and 0.18")
        self.hammer_headsize = 2*self.env.hammer.head_halfsize

        jnt_id_0 = self.env.sim.model.joint_name2id("gripper0_right_finger_joint") #gripper0_right_finger_joint, gripper0_right_right_outer_knuckle_joint
        self.qpos_index_0 = self.env.sim.model.jnt_qposadr[jnt_id_0]
        jnt_id_1 = self.env.sim.model.joint_name2id("gripper1_right_finger_joint") #gripper0_right_finger_joint, gripper0_right_right_outer_knuckle_joint
        self.qpos_index_1 = self.env.sim.model.jnt_qposadr[jnt_id_1]

        # self.gripper_action = [] # contains {"robot0_gripper": action0[-1], "robot0_gripper": action1[-1]}
        self.setup_waypoints(grid_point)

        self.rollout = {}
        self.rollout['observations'] = []
        self.rollout['actions'] = []
        self.rollout['camera_obs0'] = []
        self.rollout['camera_obs1'] = []

        return obs

    def setup_waypoints(self, grid_point):
        self.waypoints = []

        # Set handover position
        handover_xd = 0.5
        if self.mode == "random":
            handover_yd = np.random.uniform(*self.handover_width)
            handover_zd = np.random.uniform(*self.handover_height)
        elif self.mode == "grid": # y depends on unit place of seed, z depends on tens place of seed
            handover_yd = grid_point[1] * (self.handover_width[1] - self.handover_width[0]) / (self.grid_size[1] - 1) + self.handover_width[0]
            handover_zd = grid_point[0] * (self.handover_height[1] - self.handover_height[0]) / (self.grid_size[0] - 1) + self.handover_height[0]

        print(f"handover position: ({handover_xd}, {handover_yd}, {handover_zd})")
        
        """
        Robot 0 (from frontview, on the right) Waypoints - in robot0 base frame
        """
        robot0_pos_xd = handover_xd + 0.5 * self.handle_length

        """
        Robot 1 (from frontview, on the left) Waypoints - in robot1 base frame
        """
        robot1_pos_xd = 1.45 - handover_xd - self.handle_length + np.random.uniform(-0.005, 0.01)
        print(f"robot1_pos_xd: {robot1_pos_xd - 1.45 + handover_xd + self.handle_length}")
        
        ## wp0 move to the ready-pose 1
        waypoint = {}
        waypoint['property'] = 'move'
        waypoint['robot0'] = {"goal_pos": np.array([0.4, 0, 0.4]),
                              "goal_rotm": self.R_be_home,
                              "gripper": 1,
                              "threshold": 0.1}

        waypoint['robot1'] = {"goal_pos": np.array([0.5, 0, 0.35]),
                              "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix(),
                              "gripper": -1,
                              "threshold": 0.1}

        self.waypoints.append(waypoint)

        ## wp1 move to the ready-pose 2
        ## robot0
        waypoint = {}
        waypoint['property'] = 'move'
        if self.leader_robot == "robot1":
            waypoint['robot0'] = {"goal_pos": np.array([0.4, 0, 0.4]),
                                "goal_rotm": self.R_be_home,
                                "gripper": 1,
                                "threhsold": 0.05}
            waypoint['robot1'] = {"goal_pos": np.array([0.60, -handover_yd, handover_zd]),
                                "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix(),
                                "gripper": -1,
                                "threshold": 0.02}
        elif self.leader_robot == "robot0":
            waypoint['robot0'] = {"goal_pos": np.array([0.40, handover_yd, handover_zd]),
                                "goal_rotm": self.R_be_home,
                                "gripper": 1,
                                "threshold": 0.02}
            waypoint['robot1'] = {"goal_pos": np.array([0.5 + 0.05, 0, 0.25]),
                                "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix(),
                                "gripper": -1,
                                "threshold": 0.05}
        elif self.leader_robot is None:
            waypoint['robot0'] = {"goal_pos": np.array([0.4, handover_yd, handover_zd]),
                                  "goal_rotm": self.R_be_home,
                                  "gripper": 1,
                                  "threshold": 0.02}
            waypoint['robot1'] = {"goal_pos": np.array([0.60, -handover_yd, handover_zd]),
                                  "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix(),
                                  "gripper": -1,
                                  "threshold": 0.02}
        self.waypoints.append(waypoint)

       
        ## wp2 move to the handover position
        waypoint = {}
        waypoint['property'] = 'move'
        waypoint['robot0'] = {"goal_pos": np.array([robot0_pos_xd, handover_yd, handover_zd]),
                              "goal_rotm": self.R_be_home,
                              "gripper": 1,
                              "threshold": 0.05}

        waypoint['robot1'] = {"goal_pos": np.array([robot1_pos_xd, -handover_yd, handover_zd]),
                              "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix() @ R.from_euler('z', np.pi/2).as_matrix(),
                              "gripper": -1,
                              "threshold": 0.05}
        self.waypoints.append(waypoint)
        
        #wp3 robot0 stay in the handover position, robot1 grasp the hammer
        waypoint = {}
        waypoint['property'] = 'grasp'
        waypoint['robot0'] = {"goal_pos": np.array([robot0_pos_xd, handover_yd, handover_zd]),
                              "goal_rotm": self.R_be_home,
                              "gripper": 1,
                              "threshold": 0.05}
        waypoint['robot1'] = {"goal_pos": np.array([robot1_pos_xd, -handover_yd, handover_zd]),
                              "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix() @ R.from_euler('z', np.pi/2).as_matrix(),
                              "gripper": 1,
                              "threshold": 0.05}
        self.waypoints.append(waypoint)

        #wp4 robot0 release gripper, robot1 stay in the handover position
        waypoint = {}
        waypoint['property'] = 'grasp'
        waypoint['robot0'] = {"goal_pos": np.array([robot0_pos_xd, handover_yd, handover_zd]),
                    "goal_rotm": self.R_be_home,
                    "gripper": -1,
                    "threshold": 0.05}

        waypoint['robot1'] = {"goal_pos": np.array([robot1_pos_xd, -handover_yd, handover_zd]),
                    "goal_rotm": self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix() @ R.from_euler('z', np.pi/2).as_matrix(),
                    "gripper": 1,
                    "threshold": 0.05}
        self.waypoints.append(waypoint)

        #wp5
        ## robot0 and robot1 move to the after handover position
        waypoint = {}
        waypoint['property'] = 'move'
        waypoint['robot0'] = {"goal_pos": np.array([0.4, 0, handover_zd]),
                              "goal_rotm": self.R_be_home,
                              "gripper": -1,
                              "threshold": 0.1}

        waypoint['robot1'] = {"goal_pos": np.array([0.4, 0, 0.2]),
                              "goal_rotm": self.R_be_home,
                              "gripper": 1}
        self.waypoints.append(waypoint)
    
    def execute_waypoints(self, waypoint, last_obs):
        """
        Override to also save camera observations
        """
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
            
            if "robot0_eye_in_hand_image" in obs:
                self.rollout["camera_obs0"].append(obs["robot0_eye_in_hand_image"])
            if "robot1_eye_in_hand_image" in obs:
                self.rollout["camera_obs1"].append(obs["robot1_eye_in_hand_image"])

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
    
    def get_demo(self, seed, grid_point=None):
        """
        Main file to get the demonstration data
        """
        if self.mode == "grid" and grid_point is None:
            raise ValueError("Grid point must be specified in grid mode")
        last_obs = self.reset(grid_point, seed)

        for waypoint in self.waypoints:
            obs = self.execute_waypoints(waypoint, last_obs)
            last_obs = obs
        
        return self.rollout

    def test(self):
        """
        Testing the environment during the development of the scripted policy
        """
        goal_pos0 = np.array([0.6, 0, 0.2])
        goal_pos1 = np.array([0.6, 0, 0.2])
        goal_rotm0 = self.R_be_home
        goal_rotm1 = self.R_be_home @ R.from_euler('x', -np.pi/2).as_matrix() @ R.from_euler('z', np.pi/2).as_matrix()

        print("hammer length:", self.env.hammer.handle_length)
        print("hammer headsize:", 2*self.env.hammer.head_halfsize)


        for i in range(self.max_steps):
            action0 = self.convert_action_robot0(goal_pos0, goal_rotm0, 1) #(7,)
            action1 = self.convert_action_robot1(goal_pos1, goal_rotm1, 1) #(7,)
            action = np.hstack([action0, action1]) #(14,)

            obs, reward, done, info = self.env.step(action)
            if self.render:
                self.env.render()

            print(obs['robot1_gripper_qpos'])
            