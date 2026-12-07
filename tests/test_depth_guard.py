"""The depth guard on synthetic depth images rendered from the Stretch 3 cameras.

A scene is a few boxes in base_link; ``render`` ray-casts them into a depth
image for a camera pose from the guard's own kinematics, so the tests go
through the same deprojection and transforms the robot uses.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hri_safety.depth_guard import (  # noqa: E402
    A_EXTENSION, A_FORWARD, A_LIFT, GRIPPER_RADIUS_M, CameraFrame, DepthGuard, DepthGuardConfig, arm_segments, extension_direction,
    gripper_segment, head_camera_pose, wrist_camera_pose,
)

# Head D435i colour at 640x360 and wrist D405 at 640x480 (scaled-down intrinsics keep the tests fast).
K_HEAD = np.array([[455.0, 0, 320.0], [0, 455.0, 180.0], [0, 0, 1]])
K_WRIST = np.array([[385.0, 0, 320.0], [0, 385.0, 240.0], [0, 0, 1]])
JOINTS = dict(lift=0.72, extension=0.12, head_pan=0.0, head_tilt=-0.6, wrist_yaw=0.0, wrist_pitch=0.0,
              wrist_roll=0.0)
# forward, yaw, lift, extension, wrist yaw, head pan, gripper, wrist pitch
DRIVE = np.array([0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1])
EXTEND = np.array([0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0, -0.1])


def render(pose, k, shape, boxes):
    """Depth (m) of axis-aligned boxes [(lo xyz, hi xyz)] in base_link; 0 where a ray hits nothing."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    rays = np.stack([(u - k[0][2]) / k[0][0], (v - k[1][2]) / k[1][1], np.ones_like(u, dtype=float)], -1)
    dirs = rays.reshape(-1, 3) @ pose[:3, :3].T
    origin = pose[:3, 3]
    depth = np.full(len(dirs), np.inf)
    for lo, hi in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (np.asarray(lo) - origin) / dirs
            t2 = (np.asarray(hi) - origin) / dirs
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tmax >= tmin) & (tmax > 0)
        depth = np.where(hit, np.minimum(depth, np.maximum(tmin, 0)), depth)  # optical z = ray scale t
    depth[~np.isfinite(depth)] = 0.0
    return depth.reshape(h, w)


def wall_at(gap, cfg=DepthGuardConfig()):
    """A person-sized slab `gap` metres in front of the bumper."""
    x = cfg.base_front_x_m + gap
    return (x, -0.3, 0.0), (x + 0.3, 0.3, 1.8)


FLOOR = ((-5.0, -5.0, -0.1), (5.0, 5.0, 0.0))  # a real room always shows the floor; without it the image is all holes


def head_frame(boxes, joints=JOINTS, t=0.0, hands=None):
    depth = render(head_camera_pose(joints), K_HEAD, (360, 640), [FLOOR] + list(boxes))
    return CameraFrame(depth, K_HEAD, hands, t)


def observe(boxes, joints=JOINTS, **kw):
    guard = DepthGuard(kw.pop("config", DepthGuardConfig()))
    guard.observe(joints, head=head_frame(boxes, joints), t=0.0)
    return guard


def test_the_head_camera_looks_forward_and_down_from_the_mast_top():
    pose = head_camera_pose(JOINTS)
    assert pose[2, 3] == pytest.approx(1.30, abs=0.02)
    assert pose[:3, 2] == pytest.approx([np.cos(0.6), 0.0, -np.sin(0.6)], abs=0.01)


def test_the_arm_extends_to_the_right_of_the_base():
    assert extension_direction(JOINTS) == pytest.approx([0, -1, 0], abs=1e-3)
    wrist, grasp = gripper_segment(JOINTS)
    assert grasp[1] < wrist[1] < 0


@pytest.mark.parametrize("gap, expect", [(0.2, "stop"), (0.6, "slow"), (1.5, "pass")])
def test_a_wall_ahead_stops_slows_or_passes_the_base(gap, expect):
    guard = observe([wall_at(gap)])
    a, info = guard.limit(DRIVE, 0.05, JOINTS)
    assert info["base_d"] == pytest.approx(gap, abs=0.03)
    if expect == "stop":
        assert a[A_FORWARD] <= 0.0  # no approach (the coupled QP may back off a hair to keep turning)
    elif expect == "slow":
        assert 0.0 < a[A_FORWARD] < DRIVE[A_FORWARD]
    else:
        assert a[A_FORWARD] == pytest.approx(DRIVE[A_FORWARD])
        assert a[1] == DRIVE[1]  # turning only changes when it swings a corner toward the wall
    assert a[7] == DRIVE[7]  # wrist untouched


def test_reversing_is_never_limited():
    guard = observe([wall_at(0.1)])
    back = DRIVE.copy()
    back[A_FORWARD] = -0.1
    a, _ = guard.limit(back, 0.05, JOINTS)
    assert a[A_FORWARD] == pytest.approx(-0.1)


def test_a_wall_beside_the_corridor_does_not_stop_the_base():
    guard = observe([((0.3, 0.5, 0.0), (0.6, 0.8, 1.8))])
    a, _ = guard.limit(DRIVE, 0.05, JOINTS)
    assert a[A_FORWARD] == pytest.approx(DRIVE[A_FORWARD])


def test_a_head_image_full_of_holes_counts_as_blocked():
    guard = DepthGuard()
    holes = CameraFrame(np.zeros((360, 640)), K_HEAD, None, 0.0)
    guard.observe(JOINTS, head=holes)
    a, info = guard.limit(DRIVE, 0.05, JOINTS)
    assert a[A_FORWARD] == 0.0 and "head_camera_covered" in info["reasons"]


def test_a_corridor_out_of_view_caps_the_forward_speed():
    turned = dict(JOINTS, head_pan=-1.57)  # looking at the arm, not ahead
    guard = observe([], joints=turned)
    a, info = guard.limit(DRIVE, 0.05, turned)
    assert a[A_FORWARD] == pytest.approx(DepthGuardConfig().blind_forward_m_s)
    assert "corridor_not_in_view" in info["reasons"]


def test_stale_depth_stops_forward_lift_and_extension_but_not_retreat():
    guard = observe([])
    cmd = np.array([0.2, 0.1, 0.05, 0.15, 0, 0, 0, 0])
    a, info = guard.limit(cmd, 5.0, JOINTS)
    assert info["reasons"] == ["stale_depth"]
    assert a[A_FORWARD] == 0.0 and a[A_LIFT] == 0.0 and a[A_EXTENSION] == 0.0
    cmd[A_EXTENSION] = -0.1
    a, _ = guard.limit(cmd, 5.0, JOINTS)
    assert a[A_EXTENSION] == pytest.approx(-0.1)


def test_nothing_observed_yet_stops():
    a, info = DepthGuard().limit(DRIVE, 0.0, JOINTS)
    assert a[A_FORWARD] == 0.0 and info["mode"] == "stop"


def test_the_robots_own_gripper_turned_forward_is_not_an_obstacle():
    forward = dict(JOINTS, wrist_yaw=1.57)
    wrist, grasp = gripper_segment(forward)
    gripper_box = (np.minimum(wrist, grasp) - 0.03, np.maximum(wrist, grasp) + 0.03)
    guard = observe([gripper_box], joints=forward)
    a, _ = guard.limit(DRIVE, 0.05, forward)
    assert a[A_FORWARD] == pytest.approx(DRIVE[A_FORWARD])


def wrist_scene(boxes, hand_box=None, joints=JOINTS):
    """Wrist D405 view; hand pixels = the pixels of `hand_box` (what a hand detector would return)."""
    pose = wrist_camera_pose(joints)
    depth = render(pose, K_WRIST, (480, 640), [FLOOR] + boxes + ([hand_box] if hand_box else []))
    hands = None
    if hand_box is not None:
        only = render(pose, K_WRIST, (480, 640), [hand_box])
        v, u = np.nonzero((only > 0) & (np.abs(only - depth) < 1e-6))
        hands = np.stack([u, v], 1)[::40]
    return CameraFrame(depth, K_WRIST, hands, 0.0)


def guard_with_wrist(frame, joints=JOINTS):
    guard = DepthGuard()
    head = head_frame([], joints)
    guard.observe(joints, head=head, wrist=frame, t=0.0)
    return guard


def box_around(center, half=0.04):
    c = np.asarray(center)
    return tuple(c - half), tuple(c + half)


def ahead_of_gripper(gap, joints=JOINTS):
    _, grasp = gripper_segment(joints)
    return grasp + extension_direction(joints) * (gap + 0.04)  # box centre: near face `gap` from the grasp point


def test_an_apple_close_to_the_gripper_does_not_block_extension():
    apple = box_around(ahead_of_gripper(0.08))
    guard = guard_with_wrist(wrist_scene([apple]))
    a, info = guard.limit(EXTEND, 0.05, JOINTS)
    assert a[A_EXTENSION] == pytest.approx(EXTEND[A_EXTENSION])
    assert info["person_d"] is None


@pytest.mark.parametrize("gap, expect", [(0.08, "stop"), (0.25, "slow"), (0.6, "pass")])
def test_a_hand_in_front_of_the_gripper_stops_or_slows_extension(gap, expect):
    hand = box_around(ahead_of_gripper(gap))
    guard = guard_with_wrist(wrist_scene([], hand_box=hand))
    a, info = guard.limit(EXTEND, 0.05, JOINTS)
    assert info["person_d"] == pytest.approx(gap - GRIPPER_RADIUS_M, abs=0.03)  # measured to the gripper surface
    if expect == "stop":
        assert a[A_EXTENSION] == 0.0
    elif expect == "slow":
        assert 0.0 < a[A_EXTENSION] < EXTEND[A_EXTENSION]
    else:
        assert a[A_EXTENSION] == pytest.approx(EXTEND[A_EXTENSION])


def test_retracting_away_from_a_hand_always_passes():
    hand = box_around(ahead_of_gripper(0.05))
    guard = guard_with_wrist(wrist_scene([], hand_box=hand))
    retract = EXTEND.copy()
    retract[A_EXTENSION] = -0.15
    a, _ = guard.limit(retract, 0.05, JOINTS)
    assert a[A_EXTENSION] == pytest.approx(-0.15)


def test_a_hand_below_the_gripper_stops_lowering_but_not_raising():
    _, grasp = gripper_segment(JOINTS)
    hand_pts = np.array([grasp + [0, 0, -0.08]])
    guard = DepthGuard()
    guard.observe(JOINTS, head=head_frame([], JOINTS), t=0.0)
    # inject the hand directly, as if the head camera had seen it
    guard._obs["person_points"] = hand_pts
    guard._obs["person_d"] = 0.08
    down = np.array([0, 0, -0.1, 0, 0, 0, 0, 0.0])
    a, _ = guard.limit(down, 0.05, JOINTS)
    assert a[A_LIFT] == 0.0
    a, _ = guard.limit(-down, 0.05, JOINTS)
    assert a[A_LIFT] == pytest.approx(0.1)


def test_a_person_closing_in_is_stopped_earlier():
    cfg = DepthGuardConfig()
    guard = DepthGuard(cfg)
    gap = 0.55  # slow zone for a still person
    for i, d in enumerate([1.15, 0.95, 0.75, gap]):  # walking in at 2 m/s
        guard.observe(JOINTS, head=head_frame([wall_at(d)], t=i * 0.1))
    a, _ = guard.limit(DRIVE, 0.35, JOINTS)
    assert a[A_FORWARD] == 0.0
    still = observe([wall_at(gap)])
    a, _ = still.limit(DRIVE, 0.05, JOINTS)
    assert a[A_FORWARD] > 0.0


def test_an_arm_seen_only_by_the_person_mask_stops_extension():
    """No hand keypoints at all: the person mask alone (forearm, body) is enough."""
    arm = box_around(ahead_of_gripper(0.08), half=0.05)
    frame = wrist_scene([], hand_box=arm)
    pose = wrist_camera_pose(JOINTS)
    only = render(pose, K_WRIST, (480, 640), [arm])
    mask = (only > 0) & (np.abs(only - frame.depth_m) < 1e-6)
    guard = guard_with_wrist(CameraFrame(frame.depth_m, K_WRIST, None, 0.0, person_mask=mask))
    a, info = guard.limit(EXTEND, 0.05, JOINTS)
    assert info["person_d"] == pytest.approx(0.08 - GRIPPER_RADIUS_M, abs=0.03)
    assert a[A_EXTENSION] == 0.0


def test_one_stray_mask_pixel_on_the_apple_does_not_stop_the_arm():
    apple = box_around(ahead_of_gripper(0.05))
    frame = wrist_scene([apple])
    v, u = np.nonzero(frame.depth_m > 0)
    i = np.argmin(frame.depth_m[v, u])
    mask = np.zeros_like(frame.depth_m, dtype=bool)
    mask[v[i], u[i]] = True  # one mislabeled pixel, on the apple
    guard = guard_with_wrist(CameraFrame(frame.depth_m, K_WRIST, None, 0.0, person_mask=mask))
    a, _ = guard.limit(EXTEND, 0.05, JOINTS)
    assert a[A_EXTENSION] == pytest.approx(EXTEND[A_EXTENSION])


def test_a_hand_resting_on_the_arm_tube_stops_raising_the_lift():
    """The sim found this: a hand pressed onto the middle of the arm, nowhere near the gripper."""
    tube_start, tube_end, _ = arm_segments(JOINTS)[0]
    on_tube = (tube_start + tube_end) / 2 + [0, 0, 0.06]
    guard = DepthGuard()
    guard.observe(JOINTS, head=head_frame([], JOINTS), t=0.0)
    guard._obs["person_points"] = np.array([on_tube] * 3)
    guard._obs["person_d"] = 0.06
    up = np.array([0, 0, 0.05, 0, 0, 0, 0, 0.0])
    a, info = guard.limit(up, 0.05, JOINTS)
    assert a[A_LIFT] == 0.0 and "person_near_tube" in info["reasons"]
    # extending slides the tube along under the hand: not toward it
    a, _ = guard.limit(EXTEND, 0.05, JOINTS)
    assert a[A_EXTENSION] == pytest.approx(EXTEND[A_EXTENSION])


def test_with_retreat_the_lift_moves_away_from_a_hand_pressing_down():
    tube_start, tube_end, _ = arm_segments(JOINTS)[0]
    guard = DepthGuard(DepthGuardConfig(retreat=True))
    guard.observe(JOINTS, head=head_frame([], JOINTS), t=0.0)
    guard._obs["person_points"] = np.array([(tube_start + tube_end) / 2 + [0, 0, 0.04]] * 3)
    guard._obs["person_d"] = 0.04
    a, info = guard.limit(np.zeros(8), 0.05, JOINTS)
    assert a[A_LIFT] < 0.0 and info["mode"] == "retreat"
    assert abs(a[A_FORWARD]) < 1e-9  # the arm moves, not the wheels
    low = dict(JOINTS, lift=0.01)  # already at the bottom: no further retreat
    s0, s1, _ = arm_segments(low)[0]
    guard._obs["person_points"] = np.array([(s0 + s1) / 2 + [0, 0, 0.04]] * 3)
    a, info = guard.limit(np.zeros(8), 0.05, low)
    assert a[A_LIFT] == 0.0 and info["mode"] == "pass"


def test_a_hand_at_the_fingertips_makes_the_arm_retract_not_hold():
    """Robot run1: a hand on the fingertips (on the centre line) held the arm instead of retracting it."""
    _, grasp = gripper_segment(JOINTS)
    guard = DepthGuard(DepthGuardConfig(retreat=True))
    guard.observe(JOINTS, head=head_frame([], JOINTS), t=0.0)
    guard._obs["person_points"] = np.array([grasp] * 5)
    guard._obs["person_d"] = -GRIPPER_RADIUS_M
    a, info = guard.limit(EXTEND, 0.05, JOINTS)
    assert a[A_EXTENSION] < 0.0 and info["mode"] == "retreat"


def person_guard(points, retreat=True, **kw):
    guard = DepthGuard(DepthGuardConfig(retreat=retreat, **kw))
    guard.observe(JOINTS, head=head_frame([], JOINTS), t=0.0)
    guard._obs["person_points"] = np.asarray(points, dtype=float)
    guard._obs["person_d"] = 0.0
    return guard


STILL = np.zeros(8)


def test_a_person_too_close_in_front_makes_the_base_back_up_slowly():
    front = DepthGuardConfig().base_front_x_m
    guard = person_guard([(front + 0.15, y, 1.0) for y in (-0.1, 0.0, 0.1)])
    a, info = guard.limit(STILL, 0.05, JOINTS)
    assert -DepthGuardConfig().base_reverse_m_s - 1e-6 <= a[A_FORWARD] < 0.0
    assert info["mode"] == "retreat"


def test_a_locked_base_never_moves_even_to_retreat():
    front = DepthGuardConfig().base_front_x_m
    guard = person_guard([(front + 0.15, 0.0, 1.0)] * 3, base_locked=True)
    a, _ = guard.limit(STILL, 0.05, JOINTS)
    assert a[A_FORWARD] == 0.0 and a[1] == 0.0


def test_a_wall_close_by_is_not_fled_from_only_not_approached():
    guard = DepthGuard(DepthGuardConfig(retreat=True))
    guard.observe(JOINTS, head=head_frame([wall_at(0.2)], JOINTS), t=0.0)
    a, _ = guard.limit(STILL, 0.05, JOINTS)
    assert np.allclose(a[:4], 0.0)


def test_with_retreat_a_hand_at_the_gripper_moves_the_arm_not_the_wheels():
    hand = box_around(ahead_of_gripper(0.02))
    frame = wrist_scene([], hand_box=hand)
    guard = DepthGuard(DepthGuardConfig(retreat=True))
    guard.observe(JOINTS, head=head_frame([], JOINTS), wrist=frame, t=0.0)
    a, info = guard.limit(STILL, 0.05, JOINTS)
    assert a[A_EXTENSION] < 0.0 and info["mode"] == "retreat"
    assert abs(a[A_FORWARD]) <= abs(a[A_EXTENSION])


def test_the_coupled_guard_takes_a_few_milliseconds():
    import time

    hand = box_around(ahead_of_gripper(0.1))
    guard = DepthGuard(DepthGuardConfig(retreat=True))
    guard.observe(JOINTS, head=head_frame([wall_at(0.5)], JOINTS), wrist=wrist_scene([], hand_box=hand), t=0.0)
    t0 = time.perf_counter()
    for _ in range(20):
        guard.limit(np.array([0.2, 0.1, 0.05, 0.15, 0, 0, 0, 0]), 0.05, JOINTS)
    assert (time.perf_counter() - t0) / 20 < 0.03
