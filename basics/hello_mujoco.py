"""
Hello MuJoCo — Understanding Physics Simulation

CONCEPTS TO KNOW:
- What is MuJoCo?: Multi-Joint dynamics with Contact
- The simulation loop: model --> data --> step --> render
- MuJoCo's architecture: Model (static) vs Data (dynamic state)
- Coordinate systems and basic object interaction

WHY MUJOCO?
- Extremely fast: can run 10-50x faster than real-time on CPU
- Best contact physics of any simulator (crucial for manipulation)
- Free and open-source since 2022 (acquired by DeepMind)
- Clean Python API, pip-installable
- Deterministic: same inputs always produce same outputs
- Built for control: provides derivatives (Jacobians) analytically
"""
import mujoco
import mujoco.viewer
import time
import numpy

# Model vs. Data
# MuJoCo separates STATIC information from DYNAMIC state:
#
# MODEL (MjModel): Everything that doesn't change during simulation
#   - Body shapes, masses, joint types, joint limits
#   - Actuator parameters, friction coefficients
#   - Loaded once from XML (MJCF Scene description and URDF can be loaded), never modified at runtime
#
# DATA (MjData): Everything that changes at each timestep - all scenarios and tests need to be from here
#   - Joint positions (qpos), velocities (qvel)
#   - Contact forces, actuator forces
#   - Sensor readings, positions
#   - Updated by mujoco.mj_step()

# Load the scene we defined in scene.xml
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)


# Inspecting the Model

print("=" * 60)
print("TalkToPick — Inspection")
print("=" * 60)

# --- Bodies ---
print(f"\nBodies ({model.nbody} total):")
for i in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if name:
        mass = model.body_mass[i]
        pos = model.body_pos[i]
        print(f"  [{i:2d}] {name:<20s}  mass={mass:.3f} kg  pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")

# --- Joints ---
print(f"\nJoints ({model.njnt} total):")
joint_type_names = {0: "FREE", 1: "BALL", 2: "SLIDE", 3: "HINGE"}
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    jtype = model.jnt_type[i]
    type_str = joint_type_names.get(jtype, "UNKNOWN")
    if name:
        print(f"  [{i:2d}] {name:<25s}  type={type_str}")

# --- Actuators ---
print(f"\nActuators ({model.nu} total):")
for i in range(model.nu):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    ctrl_range = model.actuator_ctrlrange[i]
    print(f"  [{i:2d}] {name:<20s}  range=[{ctrl_range[0]:.3f}, {ctrl_range[1]:.3f}]")


# Forward Kinematics — Computing Positions
# mj_forward() to compute all derived quantities (link positions, site positions, etc.) from the
# current joint positions.
#
# FORWARD KINEMATICS: Given joint angles --> compute where everything is.

mujoco.mj_forward(model, data)

# Find the grip site
grip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
grip_pos = data.site_xpos[grip_site_id]
print(f"\nGrip site position: ({grip_pos[0]:.3f}, {grip_pos[1]:.3f}, {grip_pos[2]:.3f})")

# Setting Initial Joint Positions
# The robot starts at all-zeros, which is a stretched-out pose.
#
# In MuJoCo, qpos contains ALL position state:
#   - For hinge joints: 1 value (angle in radians)
#   - For slide joints: 1 value (displacement in meters)
#   - For free joints: 7 values (3 position + 4 quaternion orientation)
#
# The order in qpos follows the order joints are defined in the XML.
# Use model.jnt_qposadr[joint_id] to find the index into qpos.

# Find the arm joint indices and set a neutral pose
neutral_positions = {
    "joint1": 0.0,
    "joint2": -0.785,     # -45 degrees
    "joint3": 0.0,
    "joint4": -2.356,     # -135 degrees (elbow bent)
    "joint5": 0.0,
    "joint6": 1.571,      # +90 degrees
    "joint7": 0.785,      # +45 degrees
    "finger_left": 0.04,  # Open
    "finger_right": 0.04, # Open
}

for joint_name, target_pos in neutral_positions.items():
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id >= 0:
        qpos_addr = model.jnt_qposadr[joint_id]
        data.qpos[qpos_addr] = target_pos

# Recompute forward kinematics with new joint positions
mujoco.mj_forward(model, data)

grip_pos = data.site_xpos[grip_site_id]
print(f"After neutral pose — Grip site: ({grip_pos[0]:.3f}, {grip_pos[1]:.3f}, {grip_pos[2]:.3f})")

# The Simulation Loop + Viewer
# MuJoCo's viewer handles rendering. The simulation loop:
#   1. Set control signals (data.ctrl)
#   2. Step physics (mujoco.mj_step)
#   3. Viewer renders the new state
#
# The viewer runs in a separate thread and provides:
#   - 3D visualization with shadows and reflections
#   - Mouse interaction (rotate, zoom, pan)
#   - Contact force visualization
#   - Body/joint selection by double-clicking

print("\n" + "=" * 60)
print("LAUNCHING VIEWER")
print("=" * 60)
print("Controls:")
print("  - Left click + drag: rotate")
print("  - Right click + drag: pan")
print("  - Scroll: zoom")
print("  - Double-click a body: select it and see its properties")
print("  - Tab: toggle contact force visualization")
print("  - Ctrl+A: toggle transparency (see inside the robot)")
print("  - Esc or close window: exit")
print("=" * 60)

# Set control signals to hold the neutral pose
# data.ctrl corresponds to the actuators defined in the XML
# Indices 0-6 = arm joints, 7-8 = fingers
ctrl_neutral = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
for i, val in enumerate(ctrl_neutral):
    data.ctrl[i] = val

# Launch the interactive viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Set a initial camera view
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25
    viewer.cam.distance = 2.0
    viewer.cam.lookat[:] = [0.4, 0.0, 0.7]

    start_time = time.time()
    step_count = 0

    while viewer.is_running():
        step_start = time.time()

        # Step physics
        mujoco.mj_step(model, data)
        step_count += 1

        # Sync viewer at ~60 fps
        if step_count % 8 == 0:  # 500 Hz physics / 8 = ~62 fps rendering
            viewer.sync()

        # Print status every 2 seconds
        elapsed = time.time() - start_time
        if step_count % 1000 == 0:
            grip_pos = data.site_xpos[grip_site_id]
            sim_time = data.time
            rtf = sim_time / elapsed if elapsed > 0 else 0
            print(f"\r  Sim time: {sim_time:.1f}s | "
                  f"Real time: {elapsed:.1f}s | "
                  f"RT factor: {rtf:.1f}x | "
                  f"Grip: ({grip_pos[0]:.3f}, {grip_pos[1]:.3f}, {grip_pos[2]:.3f})",
                  end="", flush=True)

        # Real-time sync: wait if simulation is running faster than real-time
        dt = model.opt.timestep
        elapsed_step = time.time() - step_start
        sleep_time = dt - elapsed_step
        if sleep_time > 0:
            time.sleep(sleep_time)

print("\n\nSimulation ended.")

# =============================================================================
# EXERCISES:
#
# 1. EXPLORE THE VIEWER: Use the mouse controls listed above. Double-click
#    on the robot links and objects. Press Tab to see contact forces when
#    objects settle on the table.
# --> Basic controls can be understood by this.
#
# 2. CHANGE GRAVITY: In scene.xml, change gravity to "0 0 -1.62" (Moon).
#    Re-run. Watch objects float more. Change to "0 0 0" (space!).
#
# 3. ADD AN OBJECT: In scene.xml, add a new body (a sphere) above the table:
#      <body name="my_sphere" pos="0.5 0.0 1.5">
#        <freejoint name="my_sphere_joint"/>
#        <geom type="sphere" size="0.03" rgba="1 0.5 0 1" mass="0.2"/>
#      </body>
#    Watch it fall and bounce on the table.
#
# 4. PRINT OBJECT POSITIONS: After the simulation runs for a while, the
#    objects settle. Print their positions using:
#      body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
#      pos = data.xpos[body_id]  # (x, y, z)
#    Verify they're on the table surface.
#
# 5. SPEED TEST: Comment out the time.sleep() line. How fast does the
#    simulation run? This "faster than real-time" capability is why
#    MuJoCo is used for RL training — you can simulate thousands of
#    episodes per second.
#
# 6. READ THE XML: Open scene.xml and trace the kinematic chain from
#    robot_base → link1 → link2 → ... → hand → fingers.
#    Understand how the <body> nesting creates the chain.
# =============================================================================
