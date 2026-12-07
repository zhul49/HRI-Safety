import numpy as np

from hri_safety.cbf import DynamicCBF


def make(n=1):
    return DynamicCBF([[-2, 2]] * n, [1] * n, [10] * n, 0.02)


def test_free_motion_and_limits():
    f = make()
    q = np.array([0.0])
    for _ in range(50):
        v, info = f.filter(q, [0.5], lambda p: np.array([1.0]))
        q += v * f.dt
        assert info["cbf_feasible"]
        assert abs(v[0]) <= 1
    assert q[0] > 0.3


def test_static_obstacle_stops_and_soft_margin_is_not_hard():
    f = make()
    q = np.array([0.0])
    for _ in range(150):
        v, _info = f.filter(q, [0.5], lambda p: 0.25 - p)
        q += v * f.dt
        assert 0.25 - q[0] >= 0.015
    assert 0.015 < 0.25 - q[0] < 0.081


def test_moving_obstacle_causes_retreat_then_resumes():
    f = make()
    q = np.array([0.0])
    obstacle = 0.12
    f.filter(q, [0], lambda p: obstacle - p)
    obstacle -= 0.01
    v, info = f.filter(q, [0], lambda p: obstacle - p)
    assert v[0] < 0
    assert info["cbf_obstacle_closing"] > 0.4
    q += v * f.dt
    obstacle = 1.0
    for _ in range(30):
        v, info = f.filter(q, [0.3], lambda p: obstacle - p)
        q += v * f.dt
    assert v[0] > 0.2


def test_robot_motion_is_not_misclassified_as_human_motion():
    f = make()
    f.filter(np.array([0.0]), [0.3], lambda p: 0.25 - p)
    _, info = f.filter(np.array([0.01]), [0.3], lambda p: 0.25 - p)
    assert info["cbf_obstacle_closing"] == 0


def test_infeasibility_is_reported():
    f = make()
    _, info = f.filter(np.array([0.0]), [0], lambda p: np.array([-0.1]))
    assert not info["cbf_feasible"]
    assert info["cbf_nonlinear_violation"]


def test_two_directions_with_changing_task():
    f = make(2)
    q = np.zeros(2)
    for nominal in ([0.5, 0], [0, 0.5], [-0.5, -0.5]):
        for _ in range(70):
            v, info = f.filter(q, nominal, lambda p: 0.3 - p)
            q += v * f.dt
            assert np.min(0.3 - q) >= 0.015
            assert info["cbf_feasible"]
    assert np.max(q) < 0.1


def test_empty_world_and_joint_limit_recovery():
    f = make()
    v, info = f.filter(np.array([2.2]), [0.5], lambda p: np.array([]))
    assert v[0] == -1.0
    assert info["cbf_joint_limit_recovery"]
    assert not info["cbf_feasible"]
    assert info["cbf_predicted_min"] is None


def test_acceleration_bound_when_feasible():
    f = make()
    q = np.zeros(1)
    old = np.zeros(1)
    for direction in [1.0, -1.0, 1.0]:
        for _ in range(30):
            v, info = f.filter(q, [direction], lambda p: np.array([1.0]))
            assert np.max(np.abs(v - old)) <= 10 * f.dt + 1e-6
            assert not info["cbf_emergency"]
            q += v * f.dt
            old = v
