import os

# MuJoCo defaults to GLFW when no backend is configured. On cluster/headless
# runs that fails with "could not initialize GLFW", so pick EGL before import.
if "MUJOCO_GL" not in os.environ and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np


def has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class MujocoArmEnv:
    def __init__(self, xml_path="scene.xml", render_height=480, render_width=640):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        # Mocap body for IK control
        self.mocap_id = self.model.body('mocap').mocapid[0]
        self.hand_id = self.model.body('hand').id
        self.object_joint_id = self.model.joint('object_joint').id
        self.object_qpos_adr = self.model.jnt_qposadr[self.object_joint_id]
        
        # Step once to initialize
        mujoco.mj_forward(self.model, self.data)
        
        # Initialize renderer
        try:
            self.renderer = mujoco.Renderer(self.model, render_height, render_width)
        except Exception as exc:
            backend = os.environ.get("MUJOCO_GL", "<unset>")
            raise RuntimeError(
                "Failed to initialize the MuJoCo renderer with "
                f"MUJOCO_GL={backend!r}. On a headless node, use the EGL "
                "backend by running `export MUJOCO_GL=egl` before Python starts."
            ) from exc

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        
        # Move arm to initial position (approximate home)
        # Panda has 7 joints + 2 finger joints
        home_qpos = [0, 0, 0, -1.57079, 0, 1.57079, -0.7853]
        self.data.qpos[:7] = home_qpos
        
        # Reset object position
        self.data.qpos[self.object_qpos_adr:self.object_qpos_adr+7] = [0.5, 0.0, 0.45, 1, 0, 0, 0]
        
        mujoco.mj_forward(self.model, self.data)
        
        # Snap mocap to current hand pose to avoid violent jumps
        self.data.mocap_pos[self.mocap_id] = self.data.xpos[self.hand_id]
        self.data.mocap_quat[self.mocap_id] = self.data.xquat[self.hand_id]
        
        return self._get_obs()

    def step(self, action):
        # action["eef_delta_pos"]: [dx, dy, dz]
        # action["gripper"]: scalar (e.g. 0 to 255)
        
        dx, dy, dz = action.get("eef_delta_pos", [0, 0, 0])
        self.data.mocap_pos[self.mocap_id][0] += dx
        self.data.mocap_pos[self.mocap_id][1] += dy
        self.data.mocap_pos[self.mocap_id][2] += dz
        
        # For Panda gripper: single actuator (actuator8) controls both fingers
        # We will map a scalar action to the fingers
        gripper_val = action.get("gripper", 0.0)
        self.data.ctrl[-1] = gripper_val
        
        # Step physics
        mujoco.mj_step(self.model, self.data)
        
        return self._get_obs()

    def _get_obs(self):
        self.renderer.update_scene(self.data, camera="main_cam")
        rgb = self.renderer.render()
        
        return {
            "rgb": rgb,
            "joint_pos": self.data.qpos[:7].copy(),
            "joint_vel": self.data.qvel[:7].copy(),
            "eef_pose": np.concatenate([
                self.data.xpos[self.hand_id],
                self.data.xquat[self.hand_id]
            ]),
            "object_pose": self.data.qpos[self.object_qpos_adr:self.object_qpos_adr+7].copy()
        }

    def close(self):
        renderer = getattr(self, "renderer", None)
        if renderer is None:
            return

        self.renderer = None
        renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

if __name__ == "__main__":
    env = MujocoArmEnv("scene.xml")
    try:
        obs = env.reset()
        print("Environment loaded successfully. Obs shape:", obs["rgb"].shape)

        if not has_display():
            print("No display detected; offscreen rendering is working, skipping viewer.")
        else:
            import time
            import mujoco.viewer

            # Launch viewer for manual testing
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                while viewer.is_running():
                    env.step({"eef_delta_pos": [0, 0, 0], "gripper": 0})
                    viewer.sync()
                    time.sleep(env.model.opt.timestep)
    finally:
        env.close()
