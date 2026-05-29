import argparse
import os
import time
import numpy as np

# Pick a GL backend before importing mujoco. EGL works on headless boxes.
if not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco


# ---------- geometry helpers ----------

def fibonacci_sphere(n):
    """Evenly distributed unit vectors on the sphere."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


# ---------- the path the ball must follow ----------

PATH_LENGTH = 6.0
PATH_AMPLITUDE = 0.9
PATH_WAVES = 1.5  # number of full sinusoid waves over PATH_LENGTH


def path_xy(s):
    """Smooth sinusoid in the xy plane parameterized by x = s."""
    f = 2 * np.pi * PATH_WAVES / PATH_LENGTH
    return np.array([s, PATH_AMPLITUDE * np.sin(f * s)])


def sample_path(n=240):
    s = np.linspace(0, PATH_LENGTH, n)
    pts = np.stack([path_xy(si) for si in s], axis=0)
    return s, pts


# ---------- model construction ----------

def build_xml(n_bars=60,
              sphere_radius=0.15,
              sleeve_radius=0.010,
              inner_radius=0.008,
              bar_length=0.10,
              max_extend=0.12,
              kp=900,
              kv=22,
              draw_path=True):
    dirs = fibonacci_sphere(n_bars)

    bars_xml = []
    actuators_xml = []
    for k, (ux, uy, uz) in enumerate(dirs):
        u = np.array([ux, uy, uz])
        # Sleeve hidden inside the sphere — visual only, no contacts.
        sleeve_from = (sphere_radius * 0.20) * u
        sleeve_to = (sphere_radius * 0.95) * u
        # Telescoping bar: in body frame, tip sits at the surface when joint=0.
        inner_to = sphere_radius * u
        inner_from = (sphere_radius - bar_length) * u

        bars_xml.append(f"""
            <geom name="sleeve_{k}" type="capsule"
                  fromto="{sleeve_from[0]:.5f} {sleeve_from[1]:.5f} {sleeve_from[2]:.5f}
                          {sleeve_to[0]:.5f}   {sleeve_to[1]:.5f}   {sleeve_to[2]:.5f}"
                  size="{sleeve_radius}" rgba="0.35 0.40 0.50 1" mass="0.005"
                  contype="0" conaffinity="0"/>
            <body name="inner_{k}" pos="0 0 0">
                <joint name="slide_{k}" type="slide"
                       axis="{ux:.5f} {uy:.5f} {uz:.5f}"
                       range="0 {max_extend}" armature="0.02"/>
                <geom name="inner_geom_{k}" type="capsule"
                      fromto="{inner_from[0]:.5f} {inner_from[1]:.5f} {inner_from[2]:.5f}
                              {inner_to[0]:.5f}   {inner_to[1]:.5f}   {inner_to[2]:.5f}"
                      size="{inner_radius}" rgba="0.1 0.4 1.0 1" mass="0.01"
                      friction="4.0 0.05 0.002" condim="4"/>
            </body>
        """)
        # Servo motor on each bar: ctrl = commanded extension (in meters).
        # The motor produces force = kp*(ctrl - qpos) - kv*qvel internally.
        # The joint itself is passive (no spring, no damping) — only the
        # motor moves the bar.
        actuators_xml.append(
            f'<position name="motor_{k}" joint="slide_{k}" '
            f'kp="{kp}" kv="{kv}" ctrlrange="0 {max_extend}" forcerange="-80 80"/>'
        )

    markers_xml = []
    if draw_path:
        _, pts = sample_path(160)
        z_line = 0.006
        line_radius = 0.018
        line_color = "1.0 0.2 0.2 1"
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            markers_xml.append(
                f'<geom type="capsule" '
                f'fromto="{x0:.4f} {y0:.4f} {z_line}  {x1:.4f} {y1:.4f} {z_line}" '
                f'size="{line_radius}" rgba="{line_color}" '
                f'contype="0" conaffinity="0"/>'
            )

    spawn_x, spawn_y = path_xy(0.0)
    # Spawn already in contact with the floor through the bottom bars at base
    # extension — no falling, no settling impulse.
    base_ext = 0.15 * max_extend
    spawn_z = sphere_radius + base_ext + 0.005

    xml = f"""
<mujoco model="radial_sphere_loco">
    <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

    <visual>
        <headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3" specular="0 0 0"/>
        <rgba haze="0.15 0.25 0.35 1"/>
        <global azimuth="120" elevation="-30" offwidth="1920" offheight="1080"/>
        <quality numslices="64" numstacks="32" numquads="8"
                 offsamples="8" shadowsize="4096"/>
        <map shadowclip="3" shadowscale="0.7"/>
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
                 width="2048" height="2048"/>
        <texture name="texplane" type="2d" builtin="checker"
                 rgb1=".22 .32 .42" rgb2=".12 .18 .24" width="2048" height="2048"
                 mark="cross" markrgb=".7 .7 .7"/>
        <material name="matplane" reflectance="0.2" texture="texplane"
                  texrepeat="2 2" texuniform="true"/>
    </asset>

    <worldbody>
        <light directional="true" diffuse=".8 .8 .8" specular=".2 .2 .2"
               pos="0 0 6" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="0 0 0.05" material="matplane"
              friction="4.0 0.05 0.002" condim="4"/>
        {''.join(markers_xml)}

        <body name="core" pos="{spawn_x:.3f} {spawn_y:.3f} {spawn_z:.3f}">
            <freejoint name="core_free"/>
            <geom name="core_geom" type="sphere" size="{sphere_radius}"
                  rgba="1.0 0.85 0.1 1" mass="0.5"/>
            {''.join(bars_xml)}
            <camera name="chase" pos="0 -5.5 3.0"
                    xyaxes="1 0 0  0 0.48 0.88" mode="trackcom"/>
            <camera name="topdown" pos="0 0 4"
                    xyaxes="1 0 0  0 1 0" mode="trackcom"/>
        </body>

        <camera name="orbit" pos="3.0 -3.0 2.0" xyaxes="0.707 0.707 0 -0.3 0.3 0.9"/>
    </worldbody>

    <actuator>
        {''.join(actuators_xml)}
    </actuator>
</mujoco>
"""
    return xml, dirs


# ---------- locomotion controller ----------

def desired_direction(ball_xy, path_pts, lookahead=0.9, goal_eps=0.45):
    """Pick a lookahead point on the path; return unit xy direction.
    Returns (d_hat, target, closest_idx, drive). drive=0 when within
    goal_eps of the path's last point — bars relax instead of pushing past."""
    dists = np.linalg.norm(path_pts - ball_xy[None, :], axis=1)
    closest = int(np.argmin(dists))
    end_dist = float(np.linalg.norm(path_pts[-1] - ball_xy))
    if end_dist < goal_eps:
        return np.array([1.0, 0.0]), path_pts[-1], closest, 0.0

    target_idx = len(path_pts) - 1
    accum = 0.0
    for j in range(closest, len(path_pts) - 1):
        accum += np.linalg.norm(path_pts[j + 1] - path_pts[j])
        if accum >= lookahead:
            target_idx = j + 1
            break
    target = path_pts[target_idx]
    d = target - ball_xy
    n = np.linalg.norm(d)
    if n < 1e-6:
        return np.array([1.0, 0.0]), target, closest, 0.0
    return d / n, target, closest, 1.0


def bar_targets(data, core_id, dirs_body, max_extend, d_hat, drive=1.0,
                back_gain=0.9, down_gain=0.4, base=0.15):
    """Compute per-bar extension targets:
       back-pointing bars (-d_hat) extend; front-pointing bars retract;
       a small downward bias keeps the ball "standing" on its lower spines.
       When drive=0 (goal reached), all bars relax to the resting base."""
    R = data.xmat[core_id].reshape(3, 3)
    dirs_world = dirs_body @ R.T               # (N, 3) in world frame
    align = dirs_world[:, 0] * d_hat[0] + dirs_world[:, 1] * d_hat[1]   # (N,)
    downward = np.clip(-dirs_world[:, 2], 0.0, 1.0)
    score = -back_gain * align + down_gain * downward
    frac = np.clip(base + 0.5 * drive * (1.0 + score), 0.0, 1.0)
    return frac * max_extend


# ---------- pre-settle and helpers ----------

def slide_qpos_addr(model):
    """Return qpos address of slide_0 (slide_k follows at +k)."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slide_0")
    return int(model.jnt_qposadr[jid])


def pre_settle(model, data, n_bars, max_extend, n_steps=600):
    """Hold motors at base extension while the ball comes to rest, then
    zero all velocities so the recording starts from a perfectly static state."""
    base_ext = 0.15 * max_extend
    data.ctrl[:] = base_ext
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def control_step(model, data, dirs, max_extend, path_pts, core_id,
                 n_bars, qpos0, hold_state):
    """Compute and write motor commands for one step. Returns (drive, ball_xy).
    When the goal is reached the motors are frozen at their actual joint
    positions — no commanded change → bars don't move → ball doesn't move."""
    ball_xy = data.xpos[core_id, :2].copy()
    d_hat, _, _, drive = desired_direction(ball_xy, path_pts)
    if drive > 0.0:
        hold_state["ctrl"] = None
        data.ctrl[:] = bar_targets(data, core_id, dirs, max_extend, d_hat, drive)
    else:
        if hold_state["ctrl"] is None:
            hold_state["ctrl"] = data.qpos[qpos0:qpos0 + n_bars].copy()
        data.ctrl[:] = hold_state["ctrl"]
    return drive, ball_xy


# ---------- run loops ----------

def run_headless(model, data, dirs, path_pts, max_extend,
                 out_path="radial_sphere.gif", duration=10.0,
                 fps=30, width=1280, height=720, camera="topdown"):
    import imageio
    steps_per_frame = max(1, int(round(1.0 / (fps * model.opt.timestep))))
    n_frames = int(duration * fps)
    frames = []
    renderer = mujoco.Renderer(model, height, width)
    core_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "core")

    n_bars = model.nu
    qpos0 = slide_qpos_addr(model)
    hold_state = {"ctrl": None}
    pre_settle(model, data, n_bars, max_extend)
    print(f"Rendering {n_frames} frames -> {out_path} (camera={camera})")
    for i in range(n_frames):
        for _ in range(steps_per_frame):
            _, _ = control_step(model, data, dirs, max_extend, path_pts,
                                core_id, n_bars, qpos0, hold_state)
            mujoco.mj_step(model, data)
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render())
        if (i + 1) % 15 == 0:
            ball_xy = data.xpos[core_id, :2]
            print(f"  frame {i+1}/{n_frames}  ball=({ball_xy[0]:+.2f},{ball_xy[1]:+.2f})")
    imageio.mimsave(out_path, frames, fps=fps, loop=0)
    print(f"Saved {out_path}")


def run_viewer(model, data, dirs, path_pts, max_extend):
    import mujoco.viewer
    core_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "core")
    n_bars = model.nu
    qpos0 = slide_qpos_addr(model)
    hold_state = {"ctrl": None}
    pre_settle(model, data, n_bars, max_extend)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            control_step(model, data, dirs, max_extend, path_pts,
                         core_id, n_bars, qpos0, hold_state)
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - 0.0005))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="radial_sphere.gif")
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--n-bars", type=int, default=60)
    p.add_argument("--max-extend", type=float, default=0.12)
    p.add_argument("--camera", default="chase",
                   choices=["chase", "topdown", "orbit"])
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    xml, dirs = build_xml(n_bars=args.n_bars, max_extend=args.max_extend)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    _, path_pts = sample_path(240)

    headless = not os.environ.get("DISPLAY")
    if headless:
        run_headless(model, data, dirs, path_pts, args.max_extend,
                     out_path=args.out, duration=args.duration,
                     camera=args.camera, fps=args.fps,
                     width=args.width, height=args.height)
    else:
        run_viewer(model, data, dirs, path_pts, args.max_extend)


if __name__ == "__main__":
    main()
