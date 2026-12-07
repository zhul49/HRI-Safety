"""Differential-drive safety and integration regressions for the demo adapter."""

import numpy as np

from hri_safety.compare_mobile import DT, MobileCBF, advance, gaps


def test_unicycle_cannot_step_sideways_when_heading_is_zero():
    q = advance(np.zeros(3), np.array([0.3, 0.0]))
    assert q[0] == 0.3 * DT
    assert q[1] == 0


def test_exact_turn_integrates_arc():
    q = advance(np.zeros(3), np.array([0.3, 1.0]), dt=1.0)
    assert np.allclose(q, [0.3 * np.sin(1), 0.3 * (1 - np.cos(1)), 1])


def test_approaching_human_requires_reverse_motion():
    cbf = MobileCBF()
    u, info = cbf.filter(
        np.zeros(3),
        np.zeros(2),
        np.zeros(2),
        np.array([0.8, 0]),
        np.array([-0.5, 0]),
        2.0,
    )
    assert u[0] < 0
    assert info["cbf_feasible"]


def test_static_block_stops_without_sideways_motion():
    cbf = MobileCBF()
    q, prior = np.zeros(3), np.zeros(2)
    person = np.array([1.0, 0])
    for _ in range(200):
        u, info = cbf.filter(q, np.array([0.3, 0]), prior, person, np.zeros(2), 2.0)
        q = advance(q, u)
        prior = u
        assert gaps(q, person, 2.0)[0] > 0
        assert info["cbf_feasible"]
    assert abs(q[1]) < 1e-10
    assert abs(prior[0]) < 0.01


def test_unavoidable_lateral_approach_is_reported():
    cbf = MobileCBF()
    _, info = cbf.filter(
        np.zeros(3),
        np.zeros(2),
        np.zeros(2),
        np.array([0, 0.62]),
        np.array([0, -1.0]),
        2.0,
    )
    assert not info["cbf_feasible"]
