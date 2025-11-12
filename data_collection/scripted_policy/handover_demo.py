import robosuite.macros as macros
macros.IMAGE_CONVENTION = "opencv"
import pickle as pkl
from robosuite.controllers import load_composite_controller_config
from custom_env.two_arm_handover_role import TwoArmHandoverRole
from data_collection.scripted_policy.policy_player_handover import PolicyPlayerHandOver

if __name__ == "__main__":
    controller_config = load_composite_controller_config(robot="Kinova3", controller="kinova.json")

    env = TwoArmHandoverRole(
    robots=["Kinova3", "Kinova3"],
    gripper_types="default",
    controller_configs=controller_config,
    has_renderer=False,
    render_camera=None,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_names=["robot0_eye_in_hand", "robot1_eye_in_hand"],
    camera_heights=128,
    camera_widths=128
    )

    player = PolicyPlayerHandOver(env, render = False)

    for i in range(100):   
        print("Iteration: " + str(i))
        rollout = player.get_demo(seed = i*10)
        with open("rollouts/handover/rollout_seed%s.pkl" % (i*10), "wb") as f:
            pkl.dump(rollout, f)
