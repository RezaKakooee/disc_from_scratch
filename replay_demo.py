import argparse
import h5py
import time
from run_env import MujocoArmEnv, has_display


def step_action(env, action):
    delta_pos = action[:3]
    gripper = action[3]
    env.step({"eef_delta_pos": delta_pos, "gripper": gripper})


def replay_demo(path):
    print(f"Replaying {path}...")
    with h5py.File(path, 'r') as f:
        # We can extract actions and step them, or just set states
        # For simplicity, we just step the actions and use the viewer
        actions = f["actions"][:]
        
        with MujocoArmEnv("scene.xml") as env:
            env.reset() # This sets initial state
            
            # Override initial state with the first frame of the demo if needed
            # But stepping from reset is more faithful
            
            if not has_display():
                for action in actions:
                    step_action(env, action)
                print(f"No display detected; replayed {len(actions)} actions headlessly.")
                return

            import mujoco.viewer

            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                for action in actions:
                    if not viewer.is_running():
                        break

                    step_action(env, action)
                    viewer.sync()
                    time.sleep(env.model.opt.timestep)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo_path", type=str, required=True)
    args = parser.parse_args()
    
    replay_demo(args.demo_path)
