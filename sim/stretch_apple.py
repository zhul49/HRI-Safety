"""Stretch 3 reaches for an apple while a person's arm is in the way.

A Hello Robot Stretch stands beside a table with an apple on it. A person on
the far end of the table reaches into the space between the gripper and the
apple, holds there, and then withdraws. The robot's controller is a scripted,
person-blind joint-space sequence (raise, extend, close, lift, retract). With
``--layer on`` every command goes through ``SpeedSeparationLayer``, which
measures the gap from cuRobo's Stretch sphere model to the person's body parts.

Run through the launcher beside this file::

    scripts/safety/run.sh stretch_apple.py --layer on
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
sys.path.insert(0, str(ROOT / "scripts" / "navigation"))

import avatar_arm_avoidance as demo  # noqa: E402
from dynamic_obstacle_demo import overview_camera  # noqa: E402

from scripts.safety.speed_separation import LayerConfig, SpeedSeparationLayer  # noqa: E402

ROBOT_YAML = "magicsim_hellorobot.yml"
# Order of the robot's joint-position arm action.
ARM_JOINTS = [
    "joint_lift",
    "joint_arm_l3",
    "joint_arm_l2",
    "joint_arm_l1",
    "joint_arm_l0",
    "joint_wrist_yaw",
    "joint_wrist_pitch",
    "joint_wrist_roll",
]
# cuRobo plans with lift, one telescoping stage (the other three mimic it) and
# the wrist; the gripper is locked closed in its sphere model.
PLAN_JOINTS = [
    "joint_lift",
    "joint_arm_l3",
    "joint_wrist_yaw",
    "joint_wrist_pitch",
    "joint_wrist_roll",
]
GRIPPER_JOINTS = ["joint_gripper_finger_left", "joint_gripper_finger_right"]
EEF_LINK = "link_grasp_center"
BASE_LINK = "base_link"
# Holding the base still: target pose (xyz, wxyz) plus the "lock" flag.
BASE_HOLD = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0]

# Grasp centre in the base frame, from the model metadata (wrist at zero):
# x = -0.0213, y = -0.4148 - 4 * stage, z = lift + 0.1097.
TCP_X = -0.0213
TCP_Y0 = -0.4148
TCP_DZ = 0.1097

# Environment layout (metres, z up). The robot sits at the origin and its arm
# extends towards -y. The apple is on a high counter beside it: high enough
# that a standing person's hand reaches the gripper's path (shoulder 1.45 m,
# arm 0.5 m), low enough for the lift (0-1.1 m).
TABLE_TOP = 1.05
TABLE_DIMS = [0.42, 0.50, TABLE_TOP]
APPLE_USD = "Object/apple/apple_001/Object.usd"
APPLE_HALF_HEIGHT = 0.032
APPLE = [TCP_X, -0.78, TABLE_TOP + APPLE_HALF_HEIGHT + 0.002]
# The apple sits 6 cm in from the table's near edge, so only the fingertips
# are over the table: the gripper body is too deep to slide across the top.
TABLE_CENTER = [-0.09, APPLE[1] + 0.06 - TABLE_DIMS[1] / 2, TABLE_TOP / 2]
# The fingers close this far above the apple's centre, clear of the table.
GRASP_RAISE = 0.005
# The person stands at the table's +x end, facing -x, right hand towards the
# robot. These characters face -y at zero yaw.
PERSON_ROOT = [0.48, -0.86, 0.0]
PERSON_YAW = -90.0
# Where the person's right wrist goes: towards the gripper's path, just short
# of the apple. The wrist stops short and above; the hand beyond it reaches the
# path. Clamped to the arm's reach at run time.
WRIST_BLOCK = [0.12, -0.70, TABLE_TOP + 0.11]
# The grasp centre sits about 1.5 cm beyond the fingertip links, so it goes
# this far past the apple's centre for the fingers to close around it.
GRASP_DEPTH = 0.03
WRIST_REST_OFFSET = [0.10, 0.12, -0.45]

# Scripted joint speeds for the person-blind controller.
LIFT_SPEED = 0.15  # m/s
STAGE_SPEED = 0.03  # m/s per telescoping stage (0.12 m/s at the gripper)
WRIST_SPEED = 0.6  # rad/s


def stage_for(y):
    """Telescoping stage extension that puts the grasp centre at base-frame y."""
    return (TCP_Y0 - y) / 4.0


def lift_for(z):
    return z - TCP_DZ


def configuration(args):
    from omegaconf import OmegaConf

    from magicsim import MAGICSIM_ASSETS

    cfg = OmegaConf.create(
        {
            "sim": {
                "device": "cpu",
                "use_fabric": False,
                "dt": 0.005,
                "decimation": 4,
                "seed": 7,
                "soft_resets": 2,
                "contact_reports": True,
                "scene": {"num_envs": 1, "env_spacing": 8},
                "render": {
                    "rendering_mode": "performance",
                    "enable_reflections": False,
                    "enable_global_illumination": False,
                    "enable_translucency": False,
                    "enable_dl_denoiser": not args.no_video,
                },
            },
            "robot": {
                "HelloRobot": {
                    "name": "hellorobot",
                    "type": "mobilemanip",
                    "common": {
                        "pos": [[0, 0, 0], [0, 0, 0]],
                        "ori": [[0, 0, 0], [0, 0, 0]],
                    },
                    "action": {
                        "base_action": "differential_virtual",
                        "arm_action": "joint_pos",
                        "eef_action": "binary",
                    },
                    "planner": {
                        "dual_mode": False,
                        "base_joint_names": [
                            "dummy_base_prismatic_x_joint",
                            "dummy_base_prismatic_y_joint",
                            "dummy_base_revolute_z_joint",
                        ],
                        "ik": {"type": "hellorobot", "enable": False},
                        "motiongen": {"type": "hellorobot", "enable": False},
                        "body": {
                            "type": "p_controller",
                            "p_controller": {
                                "kp_angular_turning_only": 2.0,
                                "kd_angular_turning_only": 0.2,
                                "kp_linear_x": 2.0,
                                "kp_linear_y": 2.0,
                                "kp_angular": 2.0,
                                "kd_linear_x": 0.1,
                                "kd_linear_y": 0.1,
                                "min_vel": -0.25,
                                "max_vel": 0.35,
                                "linear_dead_zone": 0.003,
                                "angular_dead_zone": 0.03,
                                "nav_heading_target": 1,
                                "velocity_frame": "world",
                            },
                        },
                        "arm": {"type": "default"},
                        "eef": {"type": "default"},
                    },
                    "physics": {"wheel_base": 0.33, "robot_radius": 0.3},
                    "reset": "default",
                }
            },
            "camera": {},
            "scene": {
                "terrain": {"type": "plane"},
                "background": {"intensity": [1200, 1200]},
                "objects": {
                    "table": {
                        "usd": ["Cube"],
                        "random": False,
                        "num_per_env": 1,
                        "common": {
                            "pos": TABLE_CENTER,
                            "ori": [0, 0, 0],
                            "scale": TABLE_DIMS,
                        },
                        "table_1": {
                            "primitive_params": {"size": [1, 1, 1]},
                            "visual": {"color": [0.55, 0.42, 0.3]},
                            "physics": {"type": "geometry", "collision": True},
                        },
                    },
                    "apple": {
                        "usd": [str(Path(MAGICSIM_ASSETS) / APPLE_USD)],
                        "random": False,
                        "num_per_env": 1,
                        "common": {
                            "pos": APPLE,
                            "ori": [0, 0, 0],
                            "scale": [1.0, 1.0, 1.0],
                        },
                        "apple_1": {
                            "physics": {
                                "type": "rigid",
                                "mass": 0.15,
                                "collision": True,
                                "physics_material": {
                                    "static_friction": 1.2,
                                    "dynamic_friction": 1.0,
                                    "restitution": 0.0,
                                },
                            },
                        },
                    },
                },
            },
            "anim": {
                "avatar": {
                    "graph": "magic",
                    "Person": {
                        "usd": [
                            str(
                                Path(MAGICSIM_ASSETS)
                                / "Avatar"
                                / demo.CHARACTERS[args.character]
                            )
                        ],
                        "num_per_env": 1,
                        "random": False,
                        "common": {
                            "pos": PERSON_ROOT,
                            "ori": [0.0, 0.0, PERSON_YAW],
                            "scale": [1.0, 1.0, 1.0],
                            "body_collision": {
                                "representation": "bone_rigid",
                                "friction": 0.6,
                                "restitution": 0.1,
                            },
                        },
                    },
                }
            },
        }
    )
    if not args.no_video:
        cfg.camera = overview_camera([-1.3, 0.5, 1.85], [0.1, -0.65, 1.05])
    return cfg


class BlockProgram:
    """Right-wrist target: rest, reach into the gripper's path, hold, withdraw."""

    def __init__(self, rest, block, lateral_axis, enter_s=1.0, leave_s=9.0):
        self.rest = [float(v) for v in rest]
        self.block = [float(v) for v in block]
        self.axis = [float(v) for v in lateral_axis]
        self.enter_s, self.leave_s = enter_s, leave_s

    def blend(self, t):
        return demo.smoothstep((t - self.enter_s) / 1.2) * (
            1.0 - demo.smoothstep((t - self.leave_s) / 1.2)
        )

    def target(self, t):
        b = self.blend(t)
        # A small, slow sway so the arm is not perfectly still.
        sway = 0.015 * math.sin(2 * math.pi * 0.5 * t)
        return [
            self.rest[i] + b * (self.block[i] - self.rest[i]) + b * sway * self.axis[i]
            for i in range(3)
        ], b


class GraspScript:
    """Person-blind pick: a fixed list of joint-space waypoints and gripper states.

    Each step proposes a joint command a bounded step from the last command
    towards the current waypoint. It never looks at the person.
    """

    def __init__(self, waypoints, control_dt, tolerance=0.004, dwell_s=0.3):
        import numpy as np

        self.np = np
        self.waypoints = waypoints
        self.index = 0
        self.held = 0.0
        self.dt = control_dt
        self.tolerance = tolerance
        self.dwell_s = dwell_s
        self.max_step = np.array(
            [
                LIFT_SPEED * control_dt,
                STAGE_SPEED * control_dt,
                WRIST_SPEED * control_dt,
                WRIST_SPEED * control_dt,
                WRIST_SPEED * control_dt,
            ]
        )

    @property
    def done(self):
        return self.index >= len(self.waypoints)

    @property
    def name(self):
        return "done" if self.done else self.waypoints[self.index]["name"]

    def gripper_open(self):
        if self.done:
            return self.waypoints[-1]["open"]
        return self.waypoints[self.index]["open"]

    def propose(self, q_cmd, q_meas):
        np = self.np
        if self.done:
            return q_cmd.copy(), None
        goal = np.asarray(self.waypoints[self.index]["q"], dtype=float)
        step = np.clip(goal - q_cmd, -self.max_step, self.max_step)
        q_nom = q_cmd + step
        reached = float(np.abs(q_meas - goal).max()) < self.tolerance
        self.held = self.held + self.dt if reached else 0.0
        arrived = None
        if self.held >= self.waypoints[self.index].get("dwell_s", self.dwell_s):
            arrived = self.waypoints[self.index]["name"]
            self.index += 1
            self.held = 0.0
        return q_nom, arrived


def main():
    defaults = LayerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=("on", "off"), default="on")
    parser.add_argument("--stop-gap", type=float, default=defaults.stop_gap_m)
    parser.add_argument("--slow-gap", type=float, default=defaults.slow_gap_m)
    parser.add_argument("--reaction-s", type=float, default=defaults.reaction_s)
    parser.add_argument("--character", choices=demo.CHARACTERS, default="PartyMale")
    parser.add_argument(
        "--enter-s",
        type=float,
        default=1.0,
        help="when the person reaches in (past --duration-s: never)",
    )
    parser.add_argument("--leave-s", type=float, default=9.0)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument(
        "--hold-s",
        type=float,
        default=0.0,
        help="keep the sim open this long after the run (for livestream viewers)",
    )
    parser.add_argument("--walltime-s", type=float, default=3000)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--probe", action="store_true", help="print geometry and exit")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    args, launcher = parser.parse_known_args()
    sys.argv = [sys.argv[0], *launcher]
    os.environ.setdefault("HEADLESS", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/magicsim-safety-layer-mpl")
    layer_config = LayerConfig(
        stop_gap_m=args.stop_gap, slow_gap_m=args.slow_gap, reaction_s=args.reaction_s
    )
    output = args.output / (args.tag or f"stretch_apple_layer-{args.layer}")
    output.mkdir(parents=True, exist_ok=True)
    cfg = configuration(args)
    from omegaconf import OmegaConf

    OmegaConf.save(cfg, output / "config.yaml")
    control_dt = float(cfg.sim.dt) * int(cfg.sim.decimation)
    result = {
        "success": False,
        "scenario": "stretch_apple",
        "layer": args.layer == "on",
        "layer_config": asdict(layer_config),
        "controller": "scripted joint-space pick, person not seen",
        "character": args.character,
        "control_dt_s": control_dt,
        "apple_start": APPLE,
        "events": [],
        "schema_version": 1,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    env = writer = None
    rows = []
    started = time.monotonic()
    try:
        import numpy as np
        import torch
        from PIL import Image, ImageDraw
        from loguru import logger as log

        from magicsim.Env.Environment.SyncRobotEnv import SyncRobotEnv
        from magicsim.Env.Utils.file import Logger

        import carb
        import omni.physx
        from pxr import PhysicsSchemaTools, PhysxSchema

        import magicsim
        from magicsim.Env.Planner.AvatarCuroboWorld import AvatarCuroboObstacles
        from magicsim.Env.Planner.CuroboReactive import RobotSceneClearance, build_scene

        result["magicsim_source"] = str(Path(magicsim.__file__).resolve())
        if not result["magicsim_source"].startswith(str(ROOT.resolve())):
            raise RuntimeError(
                f"magicsim imported from {result['magicsim_source']}; use run.sh"
            )
        torch.set_num_threads(4)
        env = SyncRobotEnv(cfg, None, Logger("StretchApple", log))
        result["contact_processing"] = not carb.settings.get_settings().get(
            "/physics/disableContactProcessing"
        )
        env.reset()
        name = next(iter(env.robot_manager.robots))
        art = env.robot_manager.robots[name]
        manager = env.planner_manager
        slices = manager.planner_slice_dict[name]
        base_slice, arm_slice, eef_slice = slices["base"], slices["arm"], slices["eef"]
        result["action_layout"] = {
            "total": int(manager.total_action_dim),
            "base": list(base_slice),
            "arm": list(arm_slice),
            "eef": list(eef_slice),
        }
        print("STRETCH_LAYOUT " + json.dumps(result["action_layout"]), flush=True)
        if arm_slice[1] - arm_slice[0] != len(ARM_JOINTS):
            raise RuntimeError(
                f"arm action is {arm_slice[1] - arm_slice[0]} wide, "
                f"expected {len(ARM_JOINTS)} joint targets"
            )
        origin = env.sim.scene.env_origins[0].cpu().numpy().astype(float)
        person = env.avatar_manager.get_avatar(0, "Person", 1)
        apple = env.scene_manager.get_object(0, "apple", 0)
        robot_prefix = str(art.cfg.prim_path).replace("env_.*", "env_0")

        joint_ids = [art.joint_names.index(j) for j in ARM_JOINTS]
        finger_ids = [art.joint_names.index(j) for j in GRIPPER_JOINTS]
        eef_id = art.body_names.index(EEF_LINK)
        base_id = art.body_names.index(BASE_LINK)
        action = torch.zeros(1, manager.total_action_dim)
        action[0, base_slice[0] : base_slice[1]] = torch.tensor(BASE_HOLD)

        def to_plan(q8):
            q8 = np.asarray(q8, dtype=float)
            return np.array([q8[0], q8[1:5].mean(), q8[5], q8[6], q8[7]])

        def to_robot(q5):
            q5 = np.asarray(q5, dtype=float)
            return np.array([q5[0], q5[1], q5[1], q5[1], q5[1], q5[2], q5[3], q5[4]])

        def measured_joints():
            q8 = art.data.joint_pos[0, joint_ids].detach().cpu().numpy().astype(float)
            return to_plan(q8)

        def command(q5, gripper_open):
            action[0, arm_slice[0] : arm_slice[1]] = torch.as_tensor(
                to_robot(q5), dtype=torch.float32
            )
            # The binary gripper action closes on 1 and opens on 0.
            action[0, eef_slice[0] : eef_slice[1]] = 0.0 if gripper_open else 1.0
            return env.step(action)

        def eef_position():
            p = art.data.body_link_state_w[0, eef_id, :3].detach().cpu().numpy()
            return p.astype(float) - origin

        def apple_position():
            return np.asarray(apple.get_state()["pose"]["pos"], dtype=float)

        def fingers():
            return art.data.joint_pos[0, finger_ids].detach().cpu().numpy().tolist()

        q_home = measured_joints()
        for _ in range(60):
            command(q_home, True)
        if person.character is None:
            raise RuntimeError("avatar character did not bind")

        if args.probe:
            probe = {"home_q": q_home.tolist(), "fingers_open": fingers()}
            names = art.body_names
            for q5 in (
                [0.5, 0.025, 0, 0, 0],
                [lift_for(APPLE[2]), stage_for(APPLE[1] + 0.17), 0, 0, 0],
                [lift_for(APPLE[2]), stage_for(APPLE[1] - GRASP_DEPTH), 0, 0, 0],
            ):
                for _ in range(150):
                    command(np.asarray(q5, dtype=float), True)
                links = art.data.body_link_state_w[0, :, :3].detach().cpu().numpy()
                probe[str(q5)] = {
                    "q": measured_joints().tolist(),
                    "eef": eef_position().tolist(),
                    "links": {
                        n: (links[i] - origin).round(3).tolist()
                        for i, n in enumerate(names)
                        if any(k in n for k in ("lift", "arm", "wrist", "gripper", "finger", "grasp"))
                    },
                }
            for _ in range(100):
                command(measured_joints(), False)
            probe["fingers_closed"] = fingers()
            probe["apple"] = apple_position().tolist()
            root = art.data.body_link_state_w[0, base_id, :7].detach().cpu().numpy()
            probe["base_link"] = (root[:3] - origin).tolist() + root[3:].tolist()
            person.set_mode("ik")
            for _ in range(10):
                command(measured_joints(), False)

            def joint(n):
                return (np.asarray(person.get_joint_world_pose(n, False)[0]) - origin).round(3).tolist()

            probe["person"] = {
                n: joint(n) for n in ("R_Upperarm", "L_Upperarm", "R_Forearm", "R_Hand")
            }
            print("STRETCH_PROBE " + json.dumps(probe), flush=True)
            result["probe"] = probe
            result["success"] = True
            return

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
            command(q_home, True)

        def joint(n):
            return np.asarray(person.get_joint_world_pose(n, False)[0]) - origin

        shoulder = joint("R_Upperarm")
        right = shoulder - joint("L_Upperarm")
        right[2] = 0.0
        right /= np.linalg.norm(right)
        forward = np.cross([0.0, 0.0, 1.0], right)
        reach = float(
            np.linalg.norm(joint("R_Forearm") - shoulder)
            + np.linalg.norm(joint("R_Hand") - joint("R_Forearm"))
        )

        def reachable(point):
            offset = np.asarray(point, dtype=float) - shoulder
            distance = float(np.linalg.norm(offset))
            return shoulder + offset * min(1.0, 0.95 * reach / distance)

        rest = reachable(
            shoulder
            + WRIST_REST_OFFSET[0] * right
            + WRIST_REST_OFFSET[1] * forward
            + np.array([0.0, 0.0, WRIST_REST_OFFSET[2]])
        )
        block = reachable(WRIST_BLOCK)
        result["person"] = {
            "collision_parts": len(collision.parts),
            "shoulder": shoulder.tolist(),
            "reach_m": reach,
            "wrist_block": block.tolist(),
            "wrist_block_requested": WRIST_BLOCK,
        }
        program = BlockProgram(
            rest, block, forward, enter_s=args.enter_s, leave_s=args.leave_s
        )
        for _ in range(30):
            person.set_wrist_target("R", rest.tolist())
            command(q_home, True)

        root = art.data.body_link_state_w[0, base_id, :7].detach().cpu().numpy()
        base_p, base_q = root[:3].astype(float), root[3:7].astype(float)
        bridge = AvatarCuroboObstacles(collision, prefix="person", representation="hull")
        clearance = RobotSceneClearance(
            ROBOT_YAML,
            build_scene(avatar_obstacles=bridge.obstacles(base_p, base_q)),
            [bridge],
            horizon=0.6,
        )

        def gap(q):
            return clearance.clearance(torch.as_tensor(q, dtype=torch.float32))[0]

        guard = (
            SpeedSeparationLayer(layer_config, control_dt) if result["layer"] else None
        )

        # Base-frame poses equal environment poses: the base is at the origin.
        grasp_lift = lift_for(APPLE[2] + GRASP_RAISE)
        carry_lift = grasp_lift + 0.08
        pre_stage = stage_for(APPLE[1] + 0.17)
        grasp_stage = stage_for(APPLE[1] - GRASP_DEPTH)
        retract_stage = stage_for(APPLE[1] + 0.25)
        waypoints = [
            {"name": "raise", "q": [grasp_lift, q_home[1], 0, 0, 0], "open": True},
            {"name": "pre_grasp", "q": [grasp_lift, pre_stage, 0, 0, 0], "open": True},
            {"name": "approach", "q": [grasp_lift, grasp_stage, 0, 0, 0], "open": True},
            {
                "name": "close",
                "q": [grasp_lift, grasp_stage, 0, 0, 0],
                "open": False,
                "dwell_s": 1.0,
            },
            {"name": "lift", "q": [carry_lift, grasp_stage, 0, 0, 0], "open": False},
            {"name": "retract", "q": [carry_lift, retract_stage, 0, 0, 0], "open": False},
        ]
        result["waypoints"] = waypoints
        script = GraspScript(waypoints, control_dt)
        q_cmd = q_home.copy()
        apple_start = apple_position()
        steps = int(round(args.duration_s / control_dt))
        modes = Counter()
        captured = 0
        inside = leaving = False

        def event(label, step, **extra):
            record = {"event": label, "step": step, "time_s": step * control_dt, **extra}
            result["events"].append(record)
            print("LAYER_EVENT " + json.dumps(record), flush=True)

        for step in range(steps):
            if time.monotonic() - started > args.walltime_s:
                raise TimeoutError("run exceeded its wall-clock limit")
            t = step * control_dt
            wrist_target, blend = program.target(t)
            if blend > 0.95 and not inside:
                inside, leaving = True, False
                event("arm_in_the_way", step)
            elif blend < 0.95 and inside and not leaving:
                leaving = True
                event("arm_leaving", step)
            elif blend < 0.05 and inside:
                inside = False
                event("arm_withdrawn", step)
            person.set_wrist_target("R", [float(v) for v in wrist_target])

            q_meas = measured_joints()
            if float(np.abs(q_cmd - q_meas).max()) > 0.05:
                # The arm did not follow (it is pushed): continue from where it is.
                q_cmd = q_meas.copy()
            q_nom, arrived = script.propose(q_cmd, q_meas)
            if arrived:
                event("waypoint_reached", step, waypoint=arrived)
            verdict, filter_started = None, time.perf_counter()
            if guard is not None:
                q_cmd, verdict = guard.filter(q_cmd, q_nom, gap, q_meas=q_meas)
            else:
                q_cmd = q_nom
            filter_s = time.perf_counter() - filter_started
            contacts_this_step.clear()
            command(q_cmd, script.gripper_open())

            mode = verdict["mode"] if verdict else "off"
            modes[mode] += 1
            gap_m, _, nearest_part = clearance.clearance(
                torch.as_tensor(measured_joints(), dtype=torch.float32)
            )
            apple_now = apple_position()
            rows.append(
                {
                    "time_s": t,
                    "joint_pos": measured_joints().tolist(),
                    "joint_cmd": q_cmd.tolist(),
                    "joint_nominal": q_nom.tolist(),
                    "phase": script.name,
                    "gripper_open": script.gripper_open(),
                    "fingers": fingers(),
                    "eef": eef_position().tolist(),
                    "apple": apple_now.tolist(),
                    "wrist_target": [float(v) for v in wrist_target],
                    "block_blend": blend,
                    "gap_m": gap_m,
                    "nearest_part": nearest_part,
                    "layer": verdict,
                    "filter_s": filter_s,
                    "contacts": list(contacts_this_step),
                }
            )
            if contacts_this_step:
                result["contact_steps"] = result.get("contact_steps", 0) + 1
                if result["contact_steps"] == 1:
                    event("contact", step, pairs=contacts_this_step[:4])
            lifted = float(apple_now[2] - apple_start[2])
            if lifted > 0.05 and not result.get("apple_lifted"):
                result["apple_lifted"] = True
                event("apple_lifted", step, height_m=lifted)
            result.update(
                steps=step + 1,
                phase=script.name,
                modes=dict(modes),
                minimum_gap_m=min(result.get("minimum_gap_m", math.inf), gap_m),
                apple_lift_m=lifted,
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
                    f"Stretch apple / safety layer {args.layer} / {mode.upper()}   "
                    f"{script.name}   t={t:.1f}s",
                    fill="white",
                )
                draw.text(
                    (8, 23),
                    f"gap {gap_m:.3f} m   contacts {result.get('contact_steps', 0)}   "
                    f"apple lifted {max(lifted, 0.0) * 100:.0f} cm",
                    fill="white",
                )
                if writer is None:
                    writer = subprocess.Popen(
                        [
                            "ffmpeg", "-loglevel", "error", "-y",
                            "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{frame.width}x{frame.height}", "-r", "10",
                            "-i", "-",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                            str(output / "demo.mp4"),
                        ],
                        stdin=subprocess.PIPE,
                    )
                writer.stdin.write(np.asarray(frame).tobytes())
                captured += 1
            if step % 50 == 0:
                print(
                    f"LAYER_PROGRESS step={step} t={t:.1f} phase={script.name} "
                    f"blend={blend:.2f} mode={mode} gap={gap_m:.3f} "
                    f"contacts={result.get('contact_steps', 0)} apple_dz={lifted:.3f}",
                    flush=True,
                )
        subscription = None  # noqa: F841 - release the contact subscription
        result["video_frames"] = captured
        result["success"] = True
        if args.hold_s > 0:
            print(f"LAYER_HOLD keeping the sim open for {args.hold_s:.0f} s", flush=True)
            hold_until = time.monotonic() + args.hold_s
            while time.monotonic() < hold_until:
                person.set_wrist_target("R", rest.tolist())
                command(q_cmd, script.gripper_open())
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
        if rows:
            (output / "trajectory.json").write_text(json.dumps(rows))
        summary = {k: v for k, v in result.items() if k not in ("events", "waypoints")}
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
