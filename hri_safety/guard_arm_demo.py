#!/usr/bin/env python3
"""Depth-guard demo on the real Stretch 3: the arm slides in and out, a hand stops it.

No policy server: the arm extends and retracts between --ext-min and --ext-max
at --speed, forever (until --duration), with the base locked. Every command
goes through the same depth guard as stretch_policy_client.py --safety on, so
a hand (or arm, or body) in front of the gripper or on the arm slows and stops
it; --retreat also backs the arm away. Runs ON THE ROBOT next to
stretch_policy_client.py and depth_guard.py:

    python3 guard_arm_demo.py --calibration realsense_calibration.json            # dry run: prints, no motion
    python3 guard_arm_demo.py --calibration realsense_calibration.json --live     # moves the arm

--record out.mp4 saves what the guard sees (head and wrist cameras, YOLO person
mask shaded red with a green box per person, gap and decision written on top);
--view-port 8781 streams the same picture to a browser (guard_perception.py and
hri_live_view.py next to this file): from a laptop, `ssh -N -L 8781:<robot ip>:8781 <you>@<gateway>`
then open http://127.0.0.1:8781/.

Pose: lift at --lift, head turned to the arm (pan -1.57, tilt -0.6), wrist
straight (yaw 0, pitch 0) so the wrist D405 looks along the arm's travel.
Keep a hand on the runstop button.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stretch_policy_client import HEAD_TILT_RAD, StretchBody  # noqa: E402
from guard_perception import PerceptionProcess  # noqa: E402  (cameras + YOLO + guard view in a child process)

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "inference")]
from depth_guard import joints_from_state  # noqa: E402

HEAD_PAN_ARM = -1.57  # head looks along the arm (base -y)


def base_pose(robot):
    b = robot.base.status
    return np.array([float(b["x"]), float(b["y"]), float(b["theta"])])


def return_to(start, pose, speed, turn):
    """(forward, yaw) that steer a differential base back to `start` (odometry x, y, theta)."""
    dx, dy = start[0] - pose[0], start[1] - pose[1]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    ex, ey = c * dx + s * dy, -s * dx + c * dy      # the start, seen from the robot
    heading = np.arctan2(np.sin(start[2] - pose[2]), np.cos(start[2] - pose[2]))
    if np.hypot(ex, ey) < 0.02 and abs(heading) < 0.03:
        return 0.0, 0.0
    v = float(np.clip(1.0 * ex, -speed, speed))
    w = float(np.clip(1.5 * heading + 2.0 * ey * (1.0 if ex >= 0 else -1.0), -turn, turn))
    return v, w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibration", required=True)
    p.add_argument("--live", action="store_true", help="actually move the arm (default: dry run)")
    p.add_argument("--guard", choices=("on", "monitor"), default="on", help="'monitor' logs but never limits")
    p.add_argument("--retreat", action="store_true", help="let the guard back the arm away from a person")
    p.add_argument("--move-base", action="store_true",
                   help="let the guard also back up / turn the base (slowly: 5 cm/s, 0.3 rad/s) when someone is too close")
    p.add_argument("--lift", type=float, default=0.85, help="lift height for the demo (m)")
    p.add_argument("--ext-min", type=float, default=0.05)
    p.add_argument("--ext-max", type=float, default=0.35)
    p.add_argument("--speed", type=float, default=0.06, help="arm speed (m/s)")
    p.add_argument("--return-speed", type=float, default=0.04,
                   help="lift speed back to --lift after a retreat, once nobody is near for --clear-s (m/s)")
    p.add_argument("--clear-s", type=float, default=1.0, help="seconds nobody is within person-slow before the lift returns")
    p.add_argument("--base-return-speed", type=float, default=0.05, help="--move-base: m/s back to the start spot")
    p.add_argument("--base-return-turn", type=float, default=0.2, help="--move-base: rad/s turning back")
    p.add_argument("--duration", type=float, default=90.0)
    p.add_argument("--persons", default="yolov8n-seg.pt", help="YOLO segmentation weights for the person mask (the robot has ultralytics 8.2, no YOLO11); 'off' disables")
    p.add_argument("--hands", choices=("mediapipe", "off"), default="off")
    p.add_argument("--person-conf", type=float, default=0.6,
                   help="YOLO confidence a person needs (higher = fewer false people, may miss a lone hand)")
    p.add_argument("--person-stop", type=float, default=0.12)
    p.add_argument("--person-slow", type=float, default=0.35)
    p.add_argument("--log", default=f"logs/guard_arm_demo_{int(time.time())}.jsonl")
    p.add_argument("--record", default=None, metavar="MP4", help="save the guard's view with the YOLO overlay to this video")
    p.add_argument("--view-port", type=int, default=None, help="serve the same view live to a browser on this port")
    args = p.parse_args()

    # Cameras first, in their own process (wrist D405 at 15 fps: on USB 2 it stalls at 30 with stretch_body running).
    eyes = PerceptionProcess(args.calibration, dict(person_stop_m=args.person_stop, person_slow_m=args.person_slow,
                                                    retreat=args.retreat, base_locked=not args.move_base),
                             hands=args.hands == "mediapipe", persons=None if args.persons == "off" else args.persons,
                             person_conf=args.person_conf, wrist_fps=15, record=args.record, view_port=args.view_port)
    guard = eyes.guard
    if args.view_port:
        print(f"live view: laptop `ssh -N -L {args.view_port}:<robot ip>:{args.view_port} <you>@<gateway>`, "
              f"then http://127.0.0.1:{args.view_port}/", flush=True)
    body = StretchBody(0.0, 190.0, lock_base=not args.move_base)
    r = body.robot
    if args.live:
        if r.pimu.status.get("runstop_event"):
            raise SystemExit("Runstop is engaged: release it and rerun.")
        if not r.is_homed():
            raise SystemExit("Robot is not homed: run stretch_robot_home.py first.")
        input(f"Moving to the demo pose: lift {args.lift} m, arm {args.ext_min} m, head to the arm. "
              "Clear the space around the arm and press Enter...")
        r.lift.move_to(args.lift)
        r.push_command()
        r.lift.wait_until_at_setpoint(timeout=15.0)
        r.arm.move_to(args.ext_min)
        r.head.move_to("head_pan", HEAD_PAN_ARM)
        r.head.move_to("head_tilt", HEAD_TILT_RAD)
        r.end_of_arm.move_to("wrist_yaw", 0.0)
        r.end_of_arm.move_to("wrist_pitch", 0.0)
        r.end_of_arm.move_to("wrist_roll", 0.0)
        r.push_command()
        r.arm.wait_until_at_setpoint(timeout=15.0)
        time.sleep(1.0)
        print("LIVE: the arm will slide in and out. Put a hand in front of the gripper. Ctrl-C or runstop to stop.",
              flush=True)
    else:
        print("DRY RUN: nothing moves; the guard's decisions are printed.", flush=True)
    print(f"guard {args.guard} (coupled CBF-QP), retreat {args.retreat}, base {'may move' if args.move_base else 'locked'}, person mask {args.persons} (conf {args.person_conf}), "
          f"hands {args.hands}", flush=True)

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log = open(args.log, "a")
    lines = None
    direction = 1.0
    t0 = time.monotonic()
    last_near = -1e9  # last time someone was within --person-slow of the arm
    home = base_pose(r)  # where the base started (wheel odometry): it drives back here when clear
    try:
        while time.monotonic() - t0 < args.duration:
            tick = time.monotonic()
            state = body.state()[0]
            joints = dict(joints_from_state(state), forward_m_s=float(state[9]))
            eyes.send(joints, lines)
            ext = float(state[1])
            if ext >= args.ext_max:
                direction = -1.0
            elif ext <= args.ext_min:
                direction = 1.0
            # Back to the demo height after a retreat, once the area has been clear for --clear-s.
            # The guard still filters this, so it never rises toward someone it sees.
            now = time.monotonic()
            d_prev = getattr(guard, "_obs", None) and guard._obs.get("person_d")
            if d_prev is not None and d_prev < args.person_slow:
                last_near = now
            lift_v = 0.0
            if now - last_near > args.clear_s and abs(args.lift - float(state[0])) > 0.01:
                lift_v = float(np.clip(2.0 * (args.lift - float(state[0])), -args.return_speed, args.return_speed))
            base_v, base_w = 0.0, 0.0
            if args.move_base and now - last_near > args.clear_s:
                base_v, base_w = return_to(home, base_pose(r), args.base_return_speed, args.base_return_turn)
            # forward, yaw, lift, extension, wrist yaw, head pan, gripper (open), wrist pitch
            a = np.array([base_v, base_w, lift_v, direction * args.speed, 0.0, HEAD_PAN_ARM, 0.0, 0.0])
            safe, info = guard.limit(a, time.monotonic(), joints)
            sent = safe if args.guard == "on" else a
            body.apply(sent, args.live)
            row = {"t": round(tick - t0, 3), "ext": round(ext, 4), "lift": round(float(state[0]), 4),
                   "wanted": [round(float(x), 3) for x in a[:4]],
                   "sent": [round(float(x), 3) for x in sent[:4]],
                   "mode": info["mode"], "reasons": info["reasons"], "person_d": info.get("person_d"),
                   "person_cameras": info.get("person_cameras"), "monitor_ms": eyes.monitor_ms,
                   "age_s": info.get("age_s")}
            log.write(json.dumps(row) + "\n")
            if args.record or args.view_port:
                d = info.get("person_d")
                color = {"pass": (0, 255, 0), "slow": (255, 200, 0), "retreat": (0, 200, 255)}.get(info["mode"], (255, 60, 60))
                lines = [(f"t {row['t']:5.1f}s  arm {ext:.3f} m  wanted {a[3]:+.3f}  sent {sent[3]:+.3f} m/s"
                          + (f"  lift {sent[2]:+.3f}" if sent[2] else "")
                          + (f"  base {sent[0]:+.3f} m/s {sent[1]:+.2f} rad/s" if sent[0] or sent[1] else ""),
                          (255, 255, 255)),
                         (f"person gap {'-' if d is None else f'{d:.2f} m'}  {info['mode'].upper()}  "
                          + " ".join(info["reasons"]), color)]  # drawn by the perception process
            d = info.get("person_d")
            print(f"t={row['t']:5.1f} ext={ext:.3f} want={a[3]:+.3f} sent={sent[3]:+.3f} lift={state[0]:.3f} lift_v={sent[2]:+.3f} "
                  f"base={sent[0]:+.3f},{sent[1]:+.2f} "
                  f"person={'-' if d is None else f'{d:.2f}m'} {info['mode']:7s} {','.join(info['reasons'])}",
                  flush=True)
            time.sleep(max(0.0, 0.1 - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        body.close()
        eyes.close()
        if args.record:
            print("video:", args.record, flush=True)
        log.close()
        print("stopped; log:", args.log, flush=True)


if __name__ == "__main__":
    main()
