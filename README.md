# HRI-Safety

Safety code I wrote for a Hello Robot Stretch 3 that runs a learned policy (π0.5) next to people.

The policy is trained to back off when someone reaches in, and it usually does. I didn't want to rely on "usually",
so there's a separate check between the policy and the motors. It doesn't know what the task is. It looks at how far
away the person is and limits any command that would get too close.

![guard overriding the arm when a hand reaches the gripper](docs/media/real_robot_guard_retreat.jpg)

Real robot, wrist camera. A hand reaches for the gripper, the person gets segmented (red), the gap reads 4 cm and the
guard overrides the arm.

There are three versions in here because I built it in stages:

- `hri_safety/speed_separation.py` - slow down and stop when a person is close. Simulation only.
- `hri_safety/cbf.py` - control barrier function version, can also move away from the person.
- `hri_safety/depth_guard.py` - the one that runs on the real robot using its cameras.

If you only care about the real robot, skip to the depth guard.

## Speed and separation

First attempt. Each control step it checks the robot-person gap and decides what to do with a step that moves closer:

| Gap | Step toward the person |
|---|---|
| > 30 cm | allowed |
| 10-30 cm | scaled down linearly |
| < 10 cm | dropped, robot holds |

Steps that move away always pass. If the person is the one approaching, the thresholds grow by their closing speed
times 0.25 s (so a hand at 1 m/s stops the robot 25 cm earlier). It only shortens motions, it never moves the robot.

Tested in Isaac Sim with a controller that has no idea the person exists:

| Scenario | Layer | Contact | Closest | Outcome |
|---|---|---|---|---|
| Franka, hand blocks the goal for 7 s | off | yes (182 steps) | 0 cm | pushes through the hand |
| Franka, hand blocks the goal for 7 s | on | no | 8.4 cm | waits, then reaches the goal |
| Franka shuttling, hand dips in every 6 s | off | yes (50 steps) | 0 cm | 7 goals |
| Franka shuttling, hand dips in every 6 s | on | no | 7.5 cm | 6 goals |
| Stretch picking an apple, hand in the way | off | yes (176 steps) | touching | picked at 11.8 s |
| Stretch picking an apple, hand in the way | on | no | 10.4 cm | picked at 13.9 s |

One run each, scripted scenes, so this shows it works as designed and not much more. Adds about 5 ms per step.

Problems: it can't back away, so a person can still walk into a stopped robot. It can also get stuck forever next to
someone who doesn't move.

## CBF

`cbf.py` fixes the "can't back away" problem. Take `h` as the margin between robot and person. The constraint is

```
dh/dt >= -k * h
```

so the allowed approach speed drops to zero as the margin does, and once `h` is negative the only valid commands move
away. A small QP finds the command closest to the nominal one that satisfies it.

It's a sampled, linearised filter. Not certified, and it tells you when no safe command exists.

`compare_mobile.py` runs the same thing on a toy differential-drive base with moving people and compares it to MPC and
MPC + CBF.

## Depth guard (real robot)

In simulation I could read the person's position directly. On the robot it comes from the head (D435i) and wrist
(D405) cameras.

![depth guard pipeline](docs/media/depth_guard_architecture.png)

Rough pipeline:

1. `guard_perception.py` runs in its own process, opens both RealSense cameras and runs YOLOv8-seg for people. (It has
   to be its own process. In the same process as `stretch_body` the detector gets starved.)
2. Person pixels + depth -> 3D points in the robot frame, using the URDF for camera and arm poses. Points on the robot
   itself are filtered out.
3. `depth_guard.py` gets the distance from those points to the base, arm and gripper and solves a coupled CBF-QP over
   forward, turn, lift and extension. Wrist, head and gripper commands aren't touched.

Behaviour:

| Sees | Does |
|---|---|
| Person ahead of the base (any obstacle, in the policy client) | slow from 0.90 m, stop at 0.35 m, back/turn away if retreat is on |
| Hand/arm/body near the gripper or arm | slow lift and extension from 0.35 m, stop at 0.12 m, pull back if retreat is on |
| Depth older than 0.6 s or the lens is covered | no motion toward the front or the gripper |
| Path ahead not visible to the head camera | forward capped at 5 cm/s |

### Running it

Copy `hri_safety/` to the robot. Put your calibration file and `yolov8n-seg.pt` in the same folder.

```bash
# log only, doesn't change commands
python3 stretch_policy_client.py --calibration realsense_calibration.json --server ws://127.0.0.1:8766 --live --safety monitor

# active
python3 stretch_policy_client.py --calibration realsense_calibration.json --server ws://127.0.0.1:8766 --live --safety on --safety-retreat

# no policy needed: arm moves in and out, stick your hand in the way
python3 guard_arm_demo.py --calibration realsense_calibration.json --live --retreat
```

Use `monitor` first. Every log row gets the guard's mode, reasons and gaps.

Needs Python 3.10, `stretch_body`, `numpy`, `scipy`, `opencv-python`, `pyrealsense2`, `ultralytics` 8.2.
For calibration, copy `realsense_calibration.example.json` to `realsense_calibration.json` and fill in your serials
and intrinsics (`rs-enumerate-devices -c`).

### What's been tested

With a hand at the gripper on the real robot it reads a 3-4 cm gap, flags `person_near_gripper`, and turns a +0.06 m/s
extension command into a retreat of up to -0.09 m/s (the picture at the top).

Not measured yet: detection rate over a lot of trials, more than one person, worst-case reaction time. Also the area
right under the arm is a blind spot for both cameras, so a hand from below gets picked up late.

The same guard is wired into my VR teleop: [Stretch-Teleop](https://github.com/zhul49/Stretch-Teleop)

## sim/

Isaac Sim scripts for the table above (`run_scenario.py`, `stretch_apple.py`), a separate contact check
(`evaluate.py`) and the depth guard on simulated cameras (`sim_guard.py`).

These need MagicSim (scenes, avatars, robot models) and won't run from this repo. They're here for reference. To run
them, copy `hri_safety/*.py` and `sim/*` into `scripts/safety/` of a MagicSim checkout.

## Data

Demonstrations from the same project, LeRobot v2.1, 10 Hz:

- [Huggingzhu1/stretch_real_teleop_v3](https://huggingface.co/datasets/Huggingzhu1/stretch_real_teleop_v3) - real
  robot, VR teleop: pick up, put in box, cup into cup
- [Huggingzhu1/stretch_pickup_nav_detour_v5](https://huggingface.co/datasets/Huggingzhu1/stretch_pickup_nav_detour_v5) -
  2,337 simulated episodes, some with a person crossing the robot's path

## Tests

```bash
pip install numpy scipy pytest
python -m pytest tests
```

58 tests, no robot or simulator needed. The speed-and-separation ones include the failure cases above on purpose.
