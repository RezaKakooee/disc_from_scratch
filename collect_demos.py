import os
import argparse
import h5py
import numpy as np
from run_env import MujocoArmEnv

def move_to(env, target_pos, steps=100, gripper=0):
    for _ in range(steps):
        # Calculate vector to target
        current_pos = env.data.mocap_pos[env.mocap_id]
        delta = target_pos - current_pos
        # Clamp step size
        step_size = 0.005
        norm = np.linalg.norm(delta)
        if norm > step_size:
            delta = delta / norm * step_size
            
        action = {"eef_delta_pos": delta, "gripper": gripper}
        obs = env.step(action)
        yield obs, action

def scripted_policy(env):
    obs_list, action_list = [], []
    
    def execute_and_record(generator):
        for obs, action in generator:
            obs_list.append(obs)
            action_list.append(action)
            
    # Initial pause
    current_pos = env.data.mocap_pos[env.mocap_id].copy()
    execute_and_record(move_to(env, current_pos, steps=20, gripper=0))
    
    # Move above object
    obj_pos = env.data.qpos[env.object_qpos_adr:env.object_qpos_adr+3].copy()
    target = np.array([obj_pos[0], obj_pos[1], 0.5])
    execute_and_record(move_to(env, target, steps=100, gripper=0))
    
    # Move down
    target[2] = 0.46 # Grasp height
    execute_and_record(move_to(env, target, steps=50, gripper=0))
    
    # Close gripper (Panda gripper positive to close, or 255 depending on the actuator)
    # Let's use 255 to be sure it tries to close
    execute_and_record(move_to(env, target, steps=30, gripper=255))
    
    # Lift object
    target[2] = 0.6
    execute_and_record(move_to(env, target, steps=50, gripper=255))
    
    # Move to side
    target[1] -= 0.2
    execute_and_record(move_to(env, target, steps=50, gripper=255))
    
    # Move down
    target[2] = 0.46
    execute_and_record(move_to(env, target, steps=50, gripper=255))
    
    # Open gripper
    execute_and_record(move_to(env, target, steps=30, gripper=0))
    
    # Lift again
    target[2] = 0.6
    execute_and_record(move_to(env, target, steps=50, gripper=0))
    
    return obs_list, action_list

def save_demo(path, obs_list, action_list):
    with h5py.File(path, 'w') as f:
        # Save images
        images = np.array([o["rgb"] for o in obs_list])
        f.create_dataset("images", data=images, compression="gzip")
        
        # Save states
        f.create_dataset("joint_pos", data=np.array([o["joint_pos"] for o in obs_list]))
        f.create_dataset("joint_vel", data=np.array([o["joint_vel"] for o in obs_list]))
        f.create_dataset("eef_pose", data=np.array([o["eef_pose"] for o in obs_list]))
        f.create_dataset("object_pose", data=np.array([o["object_pose"] for o in obs_list]))
        
        # Save actions (delta pos + gripper)
        actions = np.array([np.concatenate([a["eef_delta_pos"], [a["gripper"]]]) for a in action_list])
        f.create_dataset("actions", data=actions)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_demos", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="demos")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    with MujocoArmEnv("scene.xml") as env:
        for i in range(args.num_demos):
            print(f"Collecting demo {i+1}/{args.num_demos}...")
            env.reset()
            
            # Add some noise to object position
            obj_qpos_adr = env.object_qpos_adr
            env.data.qpos[obj_qpos_adr] += np.random.uniform(-0.05, 0.05)
            env.data.qpos[obj_qpos_adr+1] += np.random.uniform(-0.05, 0.05)
            import mujoco
            mujoco.mj_forward(env.model, env.data)
            
            obs_list, action_list = scripted_policy(env)
            
            path = os.path.join(args.output_dir, f"demo_{i:03d}.hdf5")
            save_demo(path, obs_list, action_list)
            print(f"Saved {len(obs_list)} steps to {path}")
