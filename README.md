# HRI-Safety

Safety layers for robots that share their workspace with people, developed for a **Hello Robot Stretch 3** running a
learned vision-language-action policy (π0.5).

The idea is to keep a lightweight, explicit safety layer **outside** the learned policy. The policy decides what to do;
the layer only watches the distance between the robot and any person and limits the commands that would close it. It
never plans the task, so the policy stays in charge of avoiding people in a natural way, and the layer is there for the
moments it doesn't.

![The depth guard on the real Stretch: a hand reaches the gripper, YOLO segments it, and the guard overrides the arm command](docs/media/real_robot_guard_retreat.jpg)

*The depth guard on the real robot. The wrist camera sees a hand reach toward the gripper. YOLO segments the person
(red), the guard measures a 4 cm gap and overrides the arm command. Video: [`docs/media/real_robot_guard_retreat.mp4`](docs/media/real_robot_guard_retreat.mp4).*

The repository contains three layers of increasing capability:

| Layer | File | What it does | Where it was tested |
|---|---|---|---|
| Speed and separation | `hri_safety/speed_separation.py` | Slows, then stops, any motion that brings the robot closer to a person | Isaac Sim (Franka and Stretch), unit tests |
| Control barrier function | `hri_safety/cbf.py` | A velocity-level CBF-QP filter: the command closest to the controller's that keeps every robot–person gap safe, so the robot can also move away | Unit tests, CPU benchmarks |
| Depth guard | `hri_safety/depth_guard.py` | The real-robot version: person detection and depth from the Stretch's cameras, then a CBF-QP on the base, lift and arm | Real Stretch 3, unit tests |

---

## Contents

| Path | What it is |
|---|---|
| `hri_safety/speed_separation.py` | The speed-and-separation rule (no simulator imports) |
| `hri_safety/cbf.py` | Task-independent dynamic CBF-QP filter |
| `hri_safety/depth_guard.py` | The depth guard: geometry from the Stretch's URDF chains, person and obstacle distances from depth, the CBF-QP |
| `hri_safety/guard_perception.py` | Perception process for the guard: owns both RealSense cameras, runs YOLO segmentation and depth, shares rectified frames through shared memory |
| `hri_safety/guard_arm_demo.py` | Real-robot demo: the arm moves in and out while you put a hand in the way |
| `hri_safety/stretch_policy_client.py` | Robot client that runs a remote policy on the Stretch, with the guard in the loop (`--safety monitor` / `on`) |
| `hri_safety/hri_person_boxes.py` | YOLO person boxes, drawn on policy inputs or a live view |
| `hri_safety/hri_live_view.py` | Browser live view of what the guard sees |
| `hri_safety/compare_mobile.py` | CPU benchmark of a differential-drive base around moving people: MPC, CBF and MPC + CBF |
| `hri_safety/compare_safety.py`, `render_safety_comparison.py` | Comparison runs and plots for the arm (need the simulator, see below) |
| `hri_safety/realsense_calibration.example.json` | Example camera calibration (replace with your own cameras) |
| `sim/` | Isaac Sim experiments for the speed-and-separation layer and the depth guard (need the MagicSim framework, see below) |
| `tests/` | Unit tests for the rule, the CBF, the mobile benchmark and the depth guard |
| `docs/media/` | Real-robot clip and still |

---

## Layer 1: speed and separation

Each control step the layer measures the gap between the robot and the person and passes, shrinks, or drops the
controller's command.

| Gap between robot and person | What happens to a step that moves closer |
|---|---|
| 30 cm or more | Passes unchanged |
| Between 10 and 30 cm | Scaled down, linearly to zero |
| 10 cm or less | Dropped: the robot holds still |

- A step that keeps or widens the gap always passes, so the controller can back away.
- If the person is closing in, both thresholds grow by their closing speed × 0.25 s. A hand coming in at 1 m/s stops the
  robot 25 cm earlier.
- The gap is judged at both the commanded and the measured joints, whichever is closer.
- The layer only shortens steps. It never moves the robot by itself.

**Simulation results** (Isaac Sim, a person-blind IK controller as a stand-in for a learned policy, one deterministic
run each):

| Scenario | Layer | Touched the person | Contact steps | Closest approach | Goals reached |
|---|---|---|---|---|---|
| Franka, hand blocks the goal for 7 s | off | yes | 182 | 0.0 cm | 1 |
| Franka, hand blocks the goal for 7 s | on | no | 0 | 8.4 cm | 1 |
| Franka shuttling, hand dips in every 6 s | off | yes | 50 | 0.0 cm | 7 |
| Franka shuttling, hand dips in every 6 s | on | no | 0 | 7.5 cm | 6 |
| Stretch picks an apple, hand in the way 2–9 s | off | yes | 176 | −0.5 cm | picked at 11.8 s |
| Stretch picks an apple, hand in the way 2–9 s | on | no | 0 | 10.4 cm | picked at 13.9 s |

The layer costs a median 4–6 ms per step. Its limits: it cannot retreat (a person walking into a stopped robot still
touches it), and it can deadlock beside a person who never moves. Layers 2 and 3 address the first.

---

## Layer 2: control barrier function

`cbf.py` is a velocity-level CBF-QP. Given the controller's nominal command and a geometry callback that returns signed
robot–person gaps, it finds the command closest to the nominal one such that every gap `h` satisfies
`ḣ ≥ −k·(h − buffer)`. Human motion is estimated by re-evaluating the previous robot configuration, which separates the
person's motion from the robot's own retreat. Unlike Layer 1 it can push the robot away from an approaching person.

It is a sampled, linearised safety filter, not a certified hardware safety system, and it reports infeasibility and
one-step violations explicitly.

`compare_mobile.py` benchmarks the same idea on a differential-drive base (unicycle dynamics, bounded speed and
acceleration, circles for robot and people) against MPC and MPC + CBF, on CPU.

---

## Layer 3: the depth guard on the real Stretch

`depth_guard.py` sits outside the policy in `stretch_policy_client.py` (and in the VR teleoperation of
[Stretch-Teleop](https://github.com/zhul49/Stretch-Teleop)) and limits only the base, the lift and the arm. Wrist, head
and gripper commands pass through.

![Depth guard architecture: camera frames and joint state go to a perception process (YOLOv8 person segmentation, person depth points, robot frame), then to the guard (gaps, barriers, CBF-QP), which turns the nominal command into a safe command for the robot](docs/media/depth_guard_architecture.png)

| The guard sees | What happens |
|---|---|
| A person (or, in the policy client, any obstacle) ahead of the base (head camera) | Forward speed slows from 0.90 m and stops at 0.35 m from the bumper; with retreat on, the base backs and turns away |
| A hand, arm or body near the gripper or the arm (head and wrist cameras) | Lift and extension slow from 0.35 m and stop at 0.12 m; with retreat on, the arm retracts or lifts away |
| Depth older than 0.6 s, or the head lens blocked | Nothing moves toward the front or the gripper |
| The corridor ahead outside the head camera's view | Forward speed capped at 0.05 m/s |

**How it works.** `guard_perception.py` runs in its own process (the robot driver's threads otherwise starve the
detector), owns both RealSense cameras, segments people with YOLOv8, and projects the person's depth pixels into the
robot frame. The camera, arm and gripper poses come from the Stretch 3's URDF chains, and the robot's own body is
filtered out. The guard then measures the distance from those points to the base, the arm and the gripper, and solves a
small coupled CBF-QP for the command closest to the policy's that keeps them safe. The stop distances grow with the
person's closing speed and the measured latency. In the policy client the base also stops for anything solid in a depth
corridor ahead of it; the teleop guard is people-only by default (`--guard-base-obstacles` adds the corridor).

**Running it on the robot**
```bash
# copy hri_safety/ to the robot, put your calibration and yolov8n-seg.pt next to the files, then
python3 stretch_policy_client.py --calibration realsense_calibration.json --server ws://127.0.0.1:8766 --live --safety monitor   # log only
python3 stretch_policy_client.py --calibration realsense_calibration.json --server ws://127.0.0.1:8766 --live --safety on --safety-retreat

# standalone arm demo: the arm moves in and out, put a hand in the way
python3 guard_arm_demo.py --calibration realsense_calibration.json --live --retreat
```
Each log row records the guard's mode, its reasons, the measured gaps and the guarded command. Start with `monitor`,
which logs what it would do but never changes the command.

**Tested on the real robot:** the clip in `docs/media/` shows a person's hand reaching the gripper; the guard measures a
3–4 cm gap, labels it `person_near_gripper`, and replaces the requested +0.06 m/s extension with a retreat of up to
−0.09 m/s. **Not yet measured:** detection reliability over many trials, behaviour with several people, and the
worst-case reaction time. Neither camera sees directly under the arm, so a hand coming from below the gripper is seen
late.

**Requirements on the robot:** Python 3.10, `stretch_body`, `numpy`, `scipy`, `opencv-python`, `pyrealsense2`,
`ultralytics` (8.2 tested) with `yolov8n-seg.pt`. Camera calibration: copy
`realsense_calibration.example.json` to `realsense_calibration.json` and put in your cameras' serial numbers and
intrinsics (`rs-enumerate-devices -c` prints them).

---

## Simulator experiments (`sim/`)

`sim/run_scenario.py` (Franka) and `sim/stretch_apple.py` (Stretch) are the Isaac Sim experiments behind the Layer 1
table, `sim/evaluate.py` is the independent check (PhysX contacts and mesh-to-mesh distance), and `sim/sim_guard.py`
runs the depth guard on simulated cameras. They depend on the MagicSim simulation framework (scenes, avatars, cuRobo
models) and import it as `scripts.safety.*`, so they are included for reference and run from inside a MagicSim checkout
(copy `hri_safety/*.py` and `sim/*` into its `scripts/safety/`).

---

## Datasets

The demonstrations collected alongside this work are on the Hugging Face Hub, in LeRobot v2.1 format (head and wrist
camera video, 11-D state, 8-D action, task sentence, 10 Hz):

| Dataset | What it contains |
|---|---|
| [Huggingzhu1/stretch_real_teleop_v3](https://huggingface.co/datasets/Huggingzhu1/stretch_real_teleop_v3) | Real Stretch 3 demonstrations teleoperated with a Meta Quest 3 ([Stretch-Teleop](https://github.com/zhul49/Stretch-Teleop)): pick-up, put-into-box and cup-into-cup on a cluttered table |
| [Huggingzhu1/stretch_pickup_nav_detour_v5](https://huggingface.co/datasets/Huggingzhu1/stretch_pickup_nav_detour_v5) | Simulated Stretch demonstrations (2,337 episodes): navigation and pick-up, including episodes where a person crosses the robot's path and the robot stops and detours |

---

## Tests

```bash
pip install numpy scipy pytest
python -m pytest tests
```
58 tests: the speed-and-separation rule on a one-joint toy robot (including the cases it does not handle), the CBF
filter, the mobile benchmark, and the depth guard on synthetic depth rendered through the same kinematics.

---

## Limits

- These are research safety layers, not certified safety systems. Keep a hardware run-stop within reach.
- The person must be visible to a camera; occlusions and the area under the arm are blind spots.
- Thresholds (stop and slow distances, latency) were tuned for the Stretch 3 and a single person.
- The simulator results are single deterministic runs of scripted scenarios.
