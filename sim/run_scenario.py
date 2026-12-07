"""A person-blind arm controller, with and without the safety layer.

The scene is the one from ``scripts/manipulation/avatar_arm_avoidance.py``: a
Franka on a table moves its hand between two points while a person beside the
table waves a hand into its path. Here the controller never sees the person
(cuRobo IK against the table only), which stands in for a policy that ignores
people. With ``--layer on`` every command it proposes goes through
``SpeedSeparationLayer``, which reads the person's body-part poses straight
from the simulator.

Run through the launcher beside this file::

    scripts/safety/run.sh --scenario blocked --layer on
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "manipulation"))

# Scene layout, the person's wave and the robot's task come from the repo demo.
import avatar_arm_avoidance as demo  # noqa: E402

from scripts.safety.speed_separation import LayerConfig, SpeedSeparationLayer  # noqa: E402

# The gap is measured out to here; it must reach past the slow gap plus the
# room added for a closing person.
GAP_HORIZON_M = 0.6


def main():
    defaults = LayerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("shuttle", "blocked"), default="blocked")
    parser.add_argument("--layer", choices=("on", "off"), default="on")
    parser.add_argument("--stop-gap", type=float, default=defaults.stop_gap_m)
    parser.add_argument("--slow-gap", type=float, default=defaults.slow_gap_m)
    parser.add_argument("--reaction-s", type=float, default=defaults.reaction_s)
    parser.add_argument("--character", choices=demo.CHARACTERS, default="PartyMale")
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--walltime-s", type=float, default=3000)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    parser.add_argument("--tag", default=None, help="run folder name")
    args, launcher = parser.parse_known_args()
    sys.argv = [sys.argv[0], *launcher]
    os.environ.setdefault("HEADLESS", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/magicsim-safety-layer-mpl")
    if args.duration_s is None:
        args.duration_s = 30.0 if args.scenario == "shuttle" else 16.0
    layer_config = LayerConfig(
        stop_gap_m=args.stop_gap, slow_gap_m=args.slow_gap, reaction_s=args.reaction_s
    )
    output = args.output / (args.tag or f"{args.scenario}_layer-{args.layer}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = demo.configuration(args)
    from omegaconf import OmegaConf

    OmegaConf.save(cfg, output / "config.yaml")
    control_dt = float(cfg.sim.dt) * int(cfg.sim.decimation)
    result = {
        "success": False,
        "scenario": args.scenario,
        "layer": args.layer == "on",
        "layer_config": asdict(layer_config),
        "controller": "ik, person not in its world",
        "character": args.character,
        "control_dt_s": control_dt,
        "goals_base": {"A": demo.GOAL_A, "B": demo.GOAL_B},
        "events": [],
        "schema_version": 1,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    env = writer = None
    rows = []
    part_poses = []
    link_poses = []
    started = time.monotonic()
    try:
        import numpy as np
        import torch
        from PIL import Image, ImageDraw
        from loguru import logger as log

        from magicsim.Env.Environment.SyncRobotEnv import SyncRobotEnv
        from magicsim.Env.Utils.file import Logger

        # Kit is launched by the environment import above.
        import carb
        import omni.physx
        from pxr import PhysicsSchemaTools, PhysxSchema

        import magicsim
        from magicsim.Env.Planner.AvatarCuroboWorld import AvatarCuroboObstacles
        from magicsim.Env.Planner.CuroboReactive import (
            ReactiveIK,
            RobotSceneClearance,
            build_scene,
        )
        from curobo.scene import Cuboid

        result["magicsim_source"] = str(Path(magicsim.__file__).resolve())
        if not result["magicsim_source"].startswith(str(ROOT.resolve())):
            raise RuntimeError(
                f"magicsim imported from {result['magicsim_source']}; use run.sh"
            )
        torch.set_num_threads(4)
        env = SyncRobotEnv(cfg, None, Logger("SafetyLayer", log))
        result["contact_processing"] = not carb.settings.get_settings().get(
            "/physics/disableContactProcessing"
        )
        env.reset()
        name = next(iter(env.robot_manager.robots))
        art = env.robot_manager.robots[name]
        manager = env.planner_manager
        arm_slice = manager.planner_slice_dict[name]["arm"]
        eef_slice = manager.planner_slice_dict[name]["eef"]
        origin = env.sim.scene.env_origins[0].cpu().numpy().astype(float)
        person = env.avatar_manager.get_avatar(0, "Person", 1)
        robot_prefix = str(art.cfg.prim_path).replace("env_.*", "env_0")

        joint_ids = [art.joint_names.index(j) for j in demo.ARM_JOINTS]
        link_ids = [art.body_names.index(b) for b in demo.ROBOT_LINKS]
        hand_id = art.body_names.index("panda_hand")
        action = torch.zeros(1, manager.total_action_dim)
        # Gripper open (0.04 m per finger), the state the sphere model assumes.
        action[0, eef_slice[0] : eef_slice[1]] = 0.0
        finger_ids = [art.joint_names.index(j) for j in demo.FINGER_JOINTS]

        def measured_joints():
            return art.data.joint_pos[0, joint_ids].detach().cpu().clone().float()

        def command(q):
            action[0, arm_slice[0] : arm_slice[1]] = torch.as_tensor(q).cpu().float()
            return env.step(action)

        for _ in range(60):
            command(measured_joints())
        if person.character is None:
            raise RuntimeError("avatar character did not bind")
        fingers = art.data.joint_pos[0, finger_ids].detach().cpu().numpy()
        if np.abs(fingers - demo.PLANNER_FINGER_OPENING).max() > 0.004:
            raise RuntimeError(f"gripper at {fingers.tolist()} m, expected open")

        collision = person.body_collision
        if collision is None or not collision.bone_rigid:
            raise RuntimeError("the person's configured body collision is missing")
        part_prims = [part["mesh"].GetPrim().GetParent() for part in collision.parts]
        for prim in part_prims:
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        part_paths = {str(prim.GetPath()): i for i, prim in enumerate(part_prims)}
        contacts_this_step = []

        def on_contacts(headers, data):
            for header in headers:
                a = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
                b = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
                if a in part_paths and b.startswith(robot_prefix):
                    part, link = part_paths[a], b
                elif b in part_paths and a.startswith(robot_prefix):
                    part, link = part_paths[b], a
                else:
                    continue
                impulse = 0.0
                for k in range(
                    header.contact_data_offset,
                    header.contact_data_offset + header.num_contact_data,
                ):
                    impulse = max(impulse, float(np.linalg.norm(data[k].impulse)))
                contacts_this_step.append(
                    {"part": part, "link": link.rsplit("/", 1)[-1], "impulse": impulse}
                )

        subscription = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
                on_contacts
            )
        )
        person.set_mode("ik")
        for _ in range(10):
            command(measured_joints())

        # Person geometry: facing and arm reach decide the wave poses.
        def joint(name):
            return np.asarray(person.get_joint_world_pose(name, False)[0]) - origin

        shoulder = joint("R_Upperarm")
        right = shoulder - joint("L_Upperarm")
        right[2] = 0.0
        right /= np.linalg.norm(right)
        forward = np.cross([0.0, 0.0, 1.0], right)
        if forward @ np.array([0.0, -1.0, 0.0]) < 0.9:
            raise RuntimeError(f"person does not face the table: {forward.tolist()}")
        reach = float(
            np.linalg.norm(joint("R_Forearm") - shoulder)
            + np.linalg.norm(joint("R_Hand") - joint("R_Forearm"))
        )

        def reachable(point):
            offset = np.asarray(point, dtype=float) - shoulder
            distance = float(np.linalg.norm(offset))
            return shoulder + offset * min(1.0, 0.93 * reach / distance)

        rest = reachable(
            shoulder
            + demo.WRIST_REST_OFFSET[0] * right
            + demo.WRIST_REST_OFFSET[1] * forward
            + np.array([0.0, 0.0, demo.WRIST_REST_OFFSET[2]])
        )
        wave = demo.WaveProgram(args.scenario, rest, reachable(demo.WRIST_DIP), right)
        for _ in range(30):
            person.set_wrist_target("R", rest.tolist())
            command(measured_joints())
        if getattr(collision, "kinematic_backend", "usd") != "tensor":
            raise RuntimeError(
                "avatar collision parts are not driven by PhysX kinematic targets"
            )
        result["person"] = {
            "collision_parts": len(collision.parts),
            "kinematic_backend": collision.kinematic_backend,
        }

        root = art.data.root_link_state_w[0, :7].detach().cpu().numpy().astype(float)
        base_p, base_q = root[:3], root[3:7]
        table = Cuboid(
            name="table",
            pose=[
                demo.TABLE_CENTER[0] - demo.BASE[0],
                demo.TABLE_CENTER[1] - demo.BASE[1],
                demo.TABLE_CENTER[2] - demo.BASE[2],
                1.0,
                0.0,
                0.0,
                0.0,
            ],
            dims=demo.TABLE_DIMS,
        )
        # The controller's world holds the table and nothing else.
        controller = ReactiveIK(
            demo.ROBOT_YAML,
            build_scene(static_cuboids=[table]),
            control_dt=control_dt,
            num_seeds=4,
        )
        # What the layer knows about the person: the simulated collision parts
        # (as convex hulls) at their current poses, against the robot's spheres.
        bridge = AvatarCuroboObstacles(
            collision, prefix="person", representation="hull"
        )
        clearance = RobotSceneClearance(
            demo.ROBOT_YAML,
            build_scene(avatar_obstacles=bridge.obstacles(base_p, base_q)),
            [bridge],
            horizon=GAP_HORIZON_M,
        )
        np.savez_compressed(
            output / "avatar_parts.npz",
            **{f"vertices_{i:03d}": v for i, v in enumerate(bridge.vertices)},
            **{f"faces_{i:03d}": f for i, f in enumerate(bridge.faces)},
            joints=np.asarray(bridge.joints),
        )

        def gap(q):
            return clearance.clearance(torch.as_tensor(q, dtype=torch.float32))[0]

        guard = (
            SpeedSeparationLayer(layer_config, control_dt) if result["layer"] else None
        )

        def hand_position():
            state = art.data.body_link_state_w[0, hand_id, :3]
            return state.detach().cpu().numpy().astype(float) - base_p

        device = torch.device("cuda:0")
        down = torch.tensor(demo.DOWN, device=device)
        q_cmd = measured_joints()

        def advance(target):
            """One control step toward ``target``: propose, filter, command."""
            nonlocal q_cmd
            measured = measured_joints()
            pushed = float((q_cmd - measured).abs().max()) > demo.REANCHOR_TOLERANCE
            if pushed:
                # The arm did not follow its command: continue from where it is.
                q_cmd = measured
            q_nom, solve = controller.step(
                q_cmd.to(device),
                torch.tensor(target, device=device, dtype=torch.float32),
                down,
            )
            q_nom = q_nom.cpu()
            verdict, filter_started = None, time.perf_counter()
            if guard is not None:
                q_safe, verdict = guard.filter(
                    q_cmd.numpy(), q_nom.numpy(), gap, q_meas=measured.numpy()
                )
                q_cmd = torch.as_tensor(q_safe, dtype=torch.float32)
            else:
                q_cmd = q_nom
            filter_s = time.perf_counter() - filter_started
            contacts_this_step.clear()
            command(q_cmd)
            return q_nom, solve, verdict, pushed, filter_s

        # Bring the hand to A while the person rests with the hand raised.
        carrot = demo.Carrot([demo.GOAL_A])
        for _ in range(int(6.0 / control_dt)):
            person.set_wrist_target("R", rest.tolist())
            target, arrived = carrot.step(hand_position(), control_dt)
            advance(target)
            if arrived:
                break
        hand = hand_position()
        result["start_hand_error_m"] = float(np.linalg.norm(hand - demo.GOAL_A))
        if result["start_hand_error_m"] > 0.03:
            raise RuntimeError(f"robot could not reach the start pose A: {hand}")

        goals = [demo.GOAL_B]
        if args.scenario == "shuttle":
            goals.append(demo.GOAL_A)
        carrot = demo.Carrot(goals)
        carrot.begin(hand)
        if guard is not None:
            guard.reset()
        steps = int(round(args.duration_s / control_dt))
        arrivals = []
        modes = Counter()
        captured = 0
        dipped = leaving = False

        def event(label, step, **extra):
            record = {
                "event": label,
                "step": step,
                "time_s": step * control_dt,
                **extra,
            }
            result["events"].append(record)
            print("LAYER_EVENT " + json.dumps(record), flush=True)

        for step in range(steps):
            if time.monotonic() - started > args.walltime_s:
                raise TimeoutError("run exceeded its wall-clock limit")
            t = step * control_dt
            wrist_target, blend = wave.target(t)
            if blend > 0.95 and not dipped:
                dipped, leaving = True, False
                event("hand_in_workspace", step)
            elif blend < 0.95 and dipped and not leaving:
                leaving = True
                event("hand_leaving", step)
            elif blend < 0.05 and dipped:
                dipped = False
                event("hand_withdrawn", step)
            person.set_wrist_target("R", wrist_target)
            goal_before = carrot.index
            target, arrived = carrot.step(hand_position(), control_dt)
            if arrived:
                label = "A" if list(goals[goal_before]) == list(demo.GOAL_A) else "B"
                arrivals.append({"goal": label, "step": step, "time_s": t})
                event("goal_reached", step, goal=label)
            q_nom, solve, verdict, pushed, filter_s = advance(target)
            mode = verdict["mode"] if verdict else "off"
            modes[mode] += 1
            # Gap after the step, at the measured joints, layer on or off.
            gap_m, _, nearest_part = clearance.clearance(measured_joints())
            links = art.data.body_link_state_w[0, link_ids, :7]
            links = links.detach().cpu().numpy().astype(float)
            links[:, :3] -= origin
            link_poses.append(links)
            part_poses.append(
                np.concatenate(
                    (collision.part_positions - origin, collision.part_quaternions),
                    axis=1,
                )
            )
            rows.append(
                {
                    "time_s": t,
                    "joint_pos": measured_joints().tolist(),
                    "joint_cmd": q_cmd.tolist(),
                    "joint_nominal": q_nom.tolist(),
                    "hand": hand_position().tolist(),
                    "target": [float(v) for v in target],
                    "goal": carrot.goal().tolist(),
                    "wave_blend": blend,
                    "gap_m": gap_m,
                    "nearest_part": nearest_part,
                    "layer": verdict,
                    "filter_s": filter_s,
                    "solve_s": solve["solve_s"],
                    "pushed": pushed,
                    "contacts": list(contacts_this_step),
                }
            )
            if contacts_this_step:
                result["contact_steps"] = result.get("contact_steps", 0) + 1
                if result["contact_steps"] == 1:
                    event("contact", step, pairs=contacts_this_step[:4])
            result.update(
                steps=step + 1,
                arrivals=arrivals,
                modes=dict(modes),
                minimum_gap_m=min(result.get("minimum_gap_m", math.inf), gap_m),
            )
            if not args.no_video and step % 5 == 0:
                pixels = env.capture_manager.step()[0]["rgb"][0]
                if isinstance(pixels, dict):
                    pixels = pixels["data"]
                frame = Image.fromarray(np.asarray(pixels)[..., :3].copy())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, 640, 42), fill=(20, 20, 20))
                draw.text(
                    (8, 5),
                    f"{args.scenario} / safety layer {args.layer} / {mode.upper()}   t={t:.1f}s",
                    fill="white",
                )
                draw.text(
                    (8, 23),
                    f"gap {gap_m:.3f} m   contacts {result.get('contact_steps', 0)}   goals reached {len(arrivals)}",
                    fill="white",
                )
                if writer is None:
                    writer = subprocess.Popen(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-y",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "rgb24",
                            "-s",
                            f"{frame.width}x{frame.height}",
                            "-r",
                            "10",
                            "-i",
                            "-",
                            "-c:v",
                            "libx264",
                            "-pix_fmt",
                            "yuv420p",
                            "-crf",
                            "22",
                            str(output / "demo.mp4"),
                        ],
                        stdin=subprocess.PIPE,
                    )
                writer.stdin.write(np.asarray(frame).tobytes())
                captured += 1
            if step % 100 == 0:
                print(
                    f"LAYER_PROGRESS step={step} t={t:.1f} blend={blend:.2f} mode={mode} "
                    f"gap={gap_m:.3f} contacts={result.get('contact_steps', 0)} "
                    f"arrivals={len(arrivals)} filter_ms={1000 * filter_s:.1f}",
                    flush=True,
                )
        subscription = None  # noqa: F841 - release the contact subscription
        result["video_frames"] = captured
        result["success"] = True
    except BaseException as exc:
        result["success"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if writer is not None:
            writer.stdin.close()
            if writer.wait(timeout=60):
                result.update(success=False, video_error="ffmpeg failed")
        result["elapsed_s"] = round(time.monotonic() - started, 3)
        (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        (output / "trajectory.json").write_text(json.dumps(rows))
        if part_poses:
            import numpy as np

            np.savez_compressed(
                output / "poses.npz",
                parts=np.asarray(part_poses),
                links=np.asarray(link_poses),
                link_names=np.asarray(demo.ROBOT_LINKS),
            )
        summary = {k: v for k, v in result.items() if k != "events"}
        print("LAYER_RESULT " + json.dumps(summary), flush=True)
        if env is not None:
            from magicsim.Monitor.exit_watchdog import arm_exit_watchdog

            code = 0 if result["success"] else 1
            arm_exit_watchdog(grace_s=30, exit_code=code)
            if code:
                env.app.app.post_uncancellable_quit(code)
            env.close()
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
