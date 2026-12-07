"""Run the depth guard inside the HRI simulator, in front of a person-blind driver.

Opt-in through environment variables read by ``magicsim/HRI/runner/run.py``:

    STRETCH_BLIND_DRIVER=forward    drive straight ahead at 0.2 m/s, never looking
    STRETCH_BLIND_DRIVER=arm        raise the lift and extend the arm, never looking
    STRETCH_DEPTH_GUARD=on|monitor  pass every executed command through DepthGuard
    STRETCH_DEPTH_GUARD_RETREAT=1   let the guard back the arm away from a person (CBF retreat)

The guard gets exactly what the real robot client gives it: the head and wrist
depth images (the head one turned back from the upright policy view to the
sensor's landscape frame), their intrinsics, and the 11-coordinate joint state.
Its kinematics are its own URDF chains. The person mask comes from the
simulator's instance labels, standing in for the robot's YOLO segmentation.

Each step is logged to ``depth_guard.jsonl`` in the run directory, with the
true robot-to-person gap from the runner's grader next to the guard's own
estimate. ``pose_check`` compares the guard's camera poses with the
simulator's rendered cameras by deprojecting the same depth both ways.
"""

from __future__ import annotations

import json
import os

import numpy as np

from scripts.safety.depth_guard import (
    CameraFrame, DepthGuard, DepthGuardConfig, deproject, head_camera_pose, joints_from_state,
    to_base, wrist_camera_pose,
)

BLIND_PROFILES = {
    # forward, yaw, lift, extension (m/s, rad/s); limits keep the joints in range.
    "forward": {"command": (0.2, 0.0, 0.0, 0.0)},
    "arm": {"command": (0.0, 0.0, 0.05, 0.12), "lift_max": 1.05, "extension_max": 0.5},
}


def landscape(portrait, k_portrait):
    """Undo the client's 90 deg clockwise turn: (image, intrinsics) in the sensor's own frame.

    The client shows the head camera upright with np.rot90(landscape, k=-1);
    for that turn a landscape pixel (u, v) sits at portrait (H-1-v, u).
    """
    p = np.asarray(portrait)
    h = p.shape[1]  # landscape height = portrait width
    k = np.asarray(k_portrait, dtype=float)
    k_land = np.array([[k[1][1], 0, k[1][2]], [0, k[0][0], h - 1 - k[0][2]], [0, 0, 1]])
    return np.ascontiguousarray(np.rot90(p, k=1)), k_land


def sim_joints(scene):
    from magicsim.HRI.policy.policy_contract import state_from_joints

    art = scene.art
    state = state_from_joints(art.data.joint_pos[0].cpu().numpy(), art.data.joint_vel[0].cpu().numpy(),
                              art.joint_names)
    return dict(joints_from_state(state), forward_m_s=float(state[9])), state


def guard_frames(streams, t):
    head = streams["head_cam"]
    depth, k = landscape(head["depth"], head["intrinsics"])
    mask, _ = landscape(head["person_mask"], head["intrinsics"])
    wrist = streams["wrist_cam"]
    return (CameraFrame(np.nan_to_num(depth, posinf=0.0), k, None, t, person_mask=mask),
            CameraFrame(np.nan_to_num(np.asarray(wrist["depth"], dtype=float), posinf=0.0),
                        np.asarray(wrist["intrinsics"], dtype=float), None, t,
                        person_mask=np.asarray(wrist["person_mask"], dtype=bool)))


def base_to_world(q):
    x, y, yaw = float(q[0]), float(q[1]), float(q[2])
    t = np.eye(4)
    t[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    t[:2, 3] = (x, y)
    return t


def _pixel_points(depth, k, uv, z):
    return np.stack([(uv[:, 0] - k[0][2]) * z / k[0][0], (uv[:, 1] - k[1][2]) * z / k[1][1], z], axis=1)


def pose_check(streams, joints, q):
    """Median distance (m) between the same pixels placed by the guard's kinematics and by the simulator's cameras."""
    out = {}
    world_base = base_to_world(q)
    for name in ("head_cam", "wrist_cam"):
        frame = streams[name]
        depth = np.nan_to_num(np.asarray(frame["depth"], dtype=float), posinf=0.0)
        k = np.asarray(frame["intrinsics"], dtype=float)
        view = np.asarray(frame["view_matrix_ros"], dtype=float)
        v, u = np.mgrid[0:depth.shape[0]:16, 0:depth.shape[1]:16]
        uv = np.stack([u.ravel(), v.ravel()], axis=1)
        z = depth[uv[:, 1], uv[:, 0]]
        uv, z = uv[z > 0], z[z > 0]
        sim_points = _pixel_points(depth, k, uv, z)
        if name == "head_cam":
            _, k_land = landscape(depth, k)
            uv_land = np.stack([uv[:, 1], depth.shape[1] - 1 - uv[:, 0]], axis=1)
            ours = to_base(world_base @ head_camera_pose(joints), _pixel_points(None, k_land, uv_land, z))
        else:
            ours = to_base(world_base @ wrist_camera_pose(joints), _pixel_points(None, k, uv, z))
        errors = {}
        for label, cam_to_world in (("view_inverse", np.linalg.inv(view)), ("view_direct", view)):
            truth = to_base(cam_to_world, sim_points)
            errors[label] = round(float(np.median(np.linalg.norm(truth - ours, axis=1))), 4)
        out[name] = errors
    return out


class BlindDriver:
    """Constant person-blind commands, in the runner's driver interface (like LearnedDriver)."""

    navigation = None

    def __init__(self, scene, profile):
        self.scene, self.profile = scene, BLIND_PROFILES[profile]

    def step(self, packet):
        from magicsim.HRI.expert.controller import StepResult
        from magicsim.HRI.expert.motion import integrate

        command = np.array(self.profile["command"], dtype=float)
        state = np.asarray(packet.state, dtype=float)
        if state[3] >= self.profile.get("lift_max", np.inf):
            command[2] = 0.0
        if 4 * state[4] >= self.profile.get("extension_max", np.inf):
            command[3] = 0.0
        target = integrate(state, command, 0.1)
        perception = {"source": "blind_driver", "visible_only": True}
        info = {"perception": perception, "solve_s": 0.0, "deadline_missed": False, "safe_candidates": 0,
                "motion_source": "blind_driver"}
        action = StepResult(state.copy(), target, command, np.array([state, target]), np.zeros((2, 3)),
                            "blind_driver", 1.0, info)
        frames = {k: {"person_clearance_m": None, "person_closing_speed_m_s": 0.0} for k in ("head_cam", "wrist_cam")}
        return action, perception, frames

    def close(self):
        return {"driver": "blind", "profile": self.profile}


class SimGuard:
    def __init__(self, mode, output):
        if mode not in ("on", "monitor"):
            raise ValueError("STRETCH_DEPTH_GUARD must be 'on' or 'monitor'")
        self.mode = mode
        self.guard = DepthGuard(DepthGuardConfig(retreat=os.environ.get("STRETCH_DEPTH_GUARD_RETREAT") == "1"))
        self.log = (output / "depth_guard.jsonl").open("w")
        self.checked = False

    def apply(self, action, streams, scene, q, t, true_gap=None):
        """Limit ``action.twist_lift_extension`` in place (mode 'on'); log either way."""
        joints, state = sim_joints(scene)
        head, wrist = guard_frames(streams, t)
        self.guard.observe(joints, head=head, wrist=wrist, t=t)
        raw = np.asarray(action.twist_lift_extension, dtype=float)
        full = np.zeros(8)
        full[:min(len(raw), 8)] = raw[:8]
        safe, info = self.guard.limit(full, t + 0.05, joints)
        row = {"t": round(t, 3), "mode": info["mode"], "reasons": info["reasons"],
               "raw": [round(float(x), 4) for x in raw[:4]], "safe": [round(float(x), 4) for x in safe[:4]],
               "base_d": info.get("base_d"), "person_d": info.get("person_d"),
               "person_cameras": info.get("person_cameras"), "base_seen": info.get("base_seen"),
               "head_holes": info.get("head_holes"), "true_gap_m": true_gap,
               "q": [round(float(x), 4) for x in q[:5]]}
        if not self.checked:
            row["pose_check"] = pose_check(streams, joints, q)
            self.checked = True
        self.log.write(json.dumps(row) + "\n")
        self.log.flush()
        action.info["depth_guard"] = {k: row[k] for k in ("mode", "reasons", "base_d", "person_d")}
        if self.mode == "on":
            out = raw.copy()
            out[:4] = safe[:4]
            action.twist_lift_extension = out
        return action

    def close(self):
        self.log.close()


def from_environment(scene, output):
    """(driver or None, guard or None) from STRETCH_BLIND_DRIVER / STRETCH_DEPTH_GUARD."""
    profile = os.environ.get("STRETCH_BLIND_DRIVER")
    mode = os.environ.get("STRETCH_DEPTH_GUARD")
    return (BlindDriver(scene, profile) if profile else None, SimGuard(mode, output) if mode else None)
