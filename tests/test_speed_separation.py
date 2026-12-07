"""The speed-and-separation rule on a one-joint robot facing a movable wall.

The robot is a point at ``q[0]`` on a line and the person is a wall at
``Wall.x``; the gap is the distance between them.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hri_safety.speed_separation import LayerConfig, SpeedSeparationLayer  # noqa: E402

DT = 0.02


class Wall:
    def __init__(self, x):
        self.x = float(x)

    def gap(self, q):
        return self.x - float(np.asarray(q)[0])


def layer(**overrides):
    return SpeedSeparationLayer(LayerConfig(**overrides), DT)


def step(layer_, wall, q, dq):
    q = np.array([q], dtype=float)
    q_safe, info = layer_.filter(q, q + dq, wall.gap)
    return float(q_safe[0]), info


def test_far_from_the_person_the_step_passes_unchanged():
    q_safe, info = step(layer(), Wall(1.0), 0.0, 0.01)
    assert q_safe == pytest.approx(0.01)
    assert info["mode"] == "pass" and info["scale"] == 1.0


def test_an_approach_in_the_slow_zone_is_scaled_by_the_remaining_margin():
    # gap 0.2 is halfway between stop (0.1) and slow (0.3)
    q_safe, info = step(layer(), Wall(0.2), 0.0, 0.01)
    assert info["mode"] == "slow"
    assert info["scale"] == pytest.approx(0.5)
    assert q_safe == pytest.approx(0.005)


def test_an_approach_at_the_stop_gap_is_dropped():
    q_safe, info = step(layer(), Wall(0.1), 0.0, 0.01)
    assert q_safe == 0.0
    assert info["mode"] == "stop" and info["scale"] == 0.0


def test_backing_away_passes_even_inside_the_stop_gap():
    q_safe, info = step(layer(), Wall(0.05), 0.0, -0.01)
    assert q_safe == pytest.approx(-0.01)
    assert info["mode"] == "away" and info["scale"] == 1.0


def test_a_large_step_is_cut_at_the_stop_gap():
    # The ramp alone would allow half of a 2 cm step from a 10.5 cm gap,
    # which would end 0.5 cm inside the stop gap.
    q_safe, info = step(layer(slow_gap_m=0.11), Wall(0.105), 0.0, 0.02)
    assert info["scale"] == pytest.approx(0.25)
    assert Wall(0.105).gap([q_safe]) == pytest.approx(0.10)


def test_a_closing_person_stops_the_robot_earlier():
    guard, wall = layer(), Wall(0.37)
    _, first = step(guard, wall, 0.0, 0.001)
    assert first["mode"] == "pass"
    wall.x -= 1.0 * DT  # the person closes in at 1 m/s
    q_safe, info = step(guard, wall, 0.001, 0.001)
    assert info["closing_speed_mps"] == pytest.approx(1.0)
    assert info["stop_gap_m"] == pytest.approx(0.10 + 1.0 * 0.25)
    assert info["mode"] == "stop" and q_safe == pytest.approx(0.001)


def test_closing_speed_is_held_for_the_window_then_forgotten():
    guard, wall = layer(speed_window_steps=3), Wall(1.0)
    step(guard, wall, 0.0, 0.0)
    wall.x -= 0.5 * DT
    speeds = [step(guard, wall, 0.0, 0.0)[1]["closing_speed_mps"] for _ in range(4)]
    assert speeds == pytest.approx([0.5, 0.5, 0.5, 0.0])


def test_the_robots_own_motion_is_not_counted_as_the_person_closing():
    guard, wall = layer(), Wall(1.0)
    q = 0.0
    for _ in range(5):
        q, info = step(guard, wall, q, 0.01)
        assert info["closing_speed_mps"] == 0.0


def test_reset_forgets_the_closing_speed():
    guard, wall = layer(), Wall(1.0)
    step(guard, wall, 0.0, 0.0)
    wall.x -= 1.0 * DT
    assert step(guard, wall, 0.0, 0.0)[1]["closing_speed_mps"] > 0.0
    guard.reset()
    assert step(guard, wall, 0.0, 0.0)[1]["closing_speed_mps"] == 0.0


def test_the_measured_arm_counts_when_it_is_closer_than_its_command():
    guard, wall = layer(), Wall(0.35)
    _, info = guard.filter(
        np.array([0.0]), np.array([0.01]), wall.gap, q_meas=np.array([0.15])
    )
    assert info["gap_m"] == pytest.approx(0.20)
    assert info["mode"] == "slow"


def test_driving_at_a_still_person_never_passes_the_stop_gap():
    guard, wall = layer(), Wall(0.6)
    q = 0.0
    for _ in range(2000):
        q, _ = step(guard, wall, q, 0.004)
        assert wall.gap([q]) >= 0.10 - 1e-9
    assert wall.gap([q]) == pytest.approx(0.10, abs=1e-3)


def test_a_person_walking_into_a_holding_robot_is_not_avoided():
    # The documented limit: the layer stops the robot, it does not move it away.
    guard, wall = layer(), Wall(0.2)
    q = 0.0
    for _ in range(40):
        wall.x -= 0.25 * DT
        q, info = step(guard, wall, q, 0.004)
    assert info["mode"] == "stop"
    assert wall.gap([q]) < 0.10


@pytest.mark.parametrize(
    "bad",
    [
        {"stop_gap_m": 0.3, "slow_gap_m": 0.3},
        {"stop_gap_m": 0.0},
        {"reaction_s": -0.1},
        {"speed_window_steps": 0},
    ],
)
def test_invalid_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        LayerConfig(**bad)
