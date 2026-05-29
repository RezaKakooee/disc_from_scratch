# Day 1 — MuJoCo Core Implementation Brief

## Goal

Implement the first working vertical slice of a DISCOVERSE-style simulator using **MuJoCo only**.

The focus is not 3DGS, Real2Sim, ROS2, or learning yet.  
The goal is to get a clean robot manipulation environment running.

Core loop:

```text
MuJoCo state → RGB observation → scripted controller → robot action → next MuJoCo state
```

---

## Required Features

Build one simple manipulation environment with:

- one robot arm with gripper;
- one table;
- one simple object, such as a cube;
- one fixed camera;
- MuJoCo RGB rendering;
- reset function;
- step function;
- basic joint / end-effector state observation;
- simple action interface;
- scripted pick-and-place style controller;
- demo saving.

---

## Environment API

Implement an environment class similar to:

```python
class MujocoArmEnv:
    def reset(self):
        ...

    def step(self, action):
        ...

    def render(self):
        ...
```

Observation should include:

```python
obs = {
    "rgb": image,
    "joint_pos": joint_positions,
    "joint_vel": joint_velocities,
    "eef_pose": end_effector_pose,
    "object_pose": object_pose,
}
```

Action can be simple:

```python
action = {
    "eef_delta_pos": [dx, dy, dz],
    "gripper": open_or_close,
}
```

---

## Scripted Demo Policy

Implement a simple hardcoded controller:

```text
move above object
move down
close gripper
lift object
move to target
open gripper
```

This does not need to be perfect. It only needs to generate usable demonstrations.

---

## Demo Saving

Save demonstrations to HDF5 or NPZ with:

```python
{
    "images": ...,
    "joint_pos": ...,
    "eef_pose": ...,
    "object_pose": ...,
    "actions": ...
}
```

---

## Expected Commands

By the end of Day 1, these should work:

```bash
python run_env.py
```

Runs or visualizes the MuJoCo environment.

```bash
python collect_demos.py --num_demos 10
```

Collects scripted demonstrations and saves them.

```bash
python replay_demo.py --demo_path path/to/demo_file
```

Replays a saved demonstration.

---

## Do Not Implement on Day 1

Skip these for now:

- 3D Gaussian Splatting;
- Real2Sim reconstruction;
- ROS2;
- tactile sensors;
- LiDAR;
- ACT;
- Diffusion Policy;
- real robot control;
- complex benchmarks.

---

## Day 1 Success Definition

Day 1 is successful if we have:

```text
one robot + one object + one camera + scripted pick/place demo + saved trajectory dataset
```

This becomes the base for imitation learning and later DISCOVERSE-style rendering.
