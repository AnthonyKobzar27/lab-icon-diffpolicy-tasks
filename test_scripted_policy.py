import argparse
import yaml

import robosuite.macros as macros
macros.IMAGE_CONVENTION = "opencv"
from robosuite.controllers import load_composite_controller_config

from custom_env.two_arm_handover_role import TwoArmHandoverRole
from custom_env.two_arm_peg_in_hole import TwoArmPegInHole
from data_collection.scripted_policy.policy_player_handover import PolicyPlayerHandOver
from data_collection.scripted_policy.policy_player_pih import PolicyPlayerPIH

def main(args):
    # Get config
    with open(args['config_file'], 'r') as f:
        config = yaml.safe_load(f)
    env_config = config['env_parameters']
    task_config = config['train_parameters']
    max_timesteps = task_config['episode_len']


    print("Testing Handover Scripted Policy")

    # setup the environment
    controller_config = load_composite_controller_config(robot=env_config['robots'][0], controller=env_config['controller'])
    env = TwoArmHandoverRole(
        robots=env_config['robots'],
        gripper_types="default",
        controller_configs=controller_config,
        has_renderer=True,
        render_camera=None,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        prehensile=env_config['prehensile'],
        camera_names=env_config['camera_names'],
        camera_heights=env_config['camera_heights'],
        camera_widths=env_config['camera_widths'],
        camera_depths=env_config['camera_depths'],
        camera_segmentations=env_config['camera_segmentations'],
        control_freq=env_config['control_freq'],
    )

    # setup the scripted policy
    player = PolicyPlayerHandOver(env, mode="grid", grid_size = (2, 5),
                                  leader_robot="robot0")
    
    for i in range(1):
        print(i//5, i%5)
        player.get_demo(seed = 70+i, grid_point=(i//5, i%5))

    env.close()



    print("Testing PIH Scripted Policy")

    # setup the environment
    controller_config = load_composite_controller_config(robot=env_config['robots'][0], controller=env_config['controller'])
    env = TwoArmPegInHole(
        robots=env_config['robots'],
        gripper_types=None,
        controller_configs=controller_config,
        has_renderer=True,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        render_camera=None, #"robot0_eye_in_hand",
        camera_names=env_config['camera_names'],
        camera_heights=env_config['camera_heights'],
        camera_widths=env_config['camera_widths'],
        camera_depths=env_config['camera_depths'],
        camera_segmentations=env_config['camera_segmentations'],
        control_freq=env_config['control_freq'],
        peg_radius=(0.03, 0.04),
        peg_length=0.10
    )


    # setup the scripted policy
    player = PolicyPlayerPIH(env)

    for i in range(10):
        player.get_demo(seed = 70+i)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=str, default="config/controller/kinova3_absolute_pose.json")
    parser.add_argument("--config_file", type=str, default="config/decentralized.yaml")

    args = parser.parse_args()

    main(vars(args))
