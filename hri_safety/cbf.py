"""Task-independent, velocity-level dynamic CBF-QP filter.

Distances must have stable ordering across calls. The geometry callback sees
frozen obstacle poses for the duration of one call and returns signed surface
gaps in metres. Human motion is estimated by re-evaluating the previous robot
configuration, separating obstacle motion from the robot's own retreat.

This is a sampled, linearized safety filter, not a certified hardware safety
system. It reports infeasibility and nonlinear one-step violations explicitly.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


@dataclass
class CBFConfig:
    buffer: float = 0.08  # soft comfort separation
    clearance: float = 0.015  # geometric reserve for tracking error
    gain: float = 4.0
    soft_weight: float = 500.0
    smooth_weight: float = 0.15
    difference_step: float = 0.001


class DynamicCBF:
    def __init__(self, limits, speeds, accelerations, dt, config=None):
        self.limits = np.asarray(limits, float)
        self.speeds = np.asarray(speeds, float)
        self.accelerations = np.asarray(accelerations, float)
        self.dt = float(dt)
        self.config = config or CBFConfig()
        if self.dt <= 0 or np.any(self.speeds <= 0) or np.any(self.accelerations <= 0):
            raise ValueError("Require positive timestep, speeds, and accelerations")
        if self.limits.shape != (len(self.speeds), 2) or np.any(
            self.limits[:, 0] >= self.limits[:, 1]
        ):
            raise ValueError("Invalid joint limits")
        if self.config.clearance < 0 or self.config.buffer < self.config.clearance:
            raise ValueError("Comfort buffer must exceed nonnegative collision reserve")
        self.previous_q = self.previous_distances = None
        self.velocity = np.zeros_like(self.speeds)
        self.obstacle_rate = None

    def filter(self, q, nominal_velocity, distances, soft_mask=None):
        q = np.asarray(q, float)
        nominal = np.asarray(nominal_velocity, float)
        if not np.isfinite(q).all() or not np.isfinite(nominal).all():
            raise ValueError("Nonfinite robot state or nominal action")
        d = np.asarray(distances(q), float)
        if not np.isfinite(d).all():
            raise ValueError("Nonfinite geometry")
        cfg = self.config
        if self.previous_q is None:
            rate = np.zeros_like(d)
        else:
            rate = (distances(self.previous_q) - self.previous_distances) / self.dt
        # A brief low-pass suppresses noisy normals; retain fast incoming motion.
        if self.obstacle_rate is not None:
            rate = np.minimum(rate, 0.5 * self.obstacle_rate + 0.5 * rate)
        self.obstacle_rate = rate.copy()
        jac = np.column_stack(
            [
                (
                    distances(q + np.eye(len(q))[j] * cfg.difference_step)
                    - distances(q - np.eye(len(q))[j] * cfg.difference_step)
                )
                / (2 * cfg.difference_step)
                for j in range(len(q))
            ]
        )
        self.previous_q, self.previous_distances = q.copy(), d.copy()
        mask = (
            np.ones_like(d, dtype=bool)
            if soft_mask is None
            else np.asarray(soft_mask, bool)
        )
        active = (d < max(cfg.buffer + 0.08, 0.16)) | (d + rate * 0.3 < cfg.buffer)
        jac, gap, drift, mask = jac[active], d[active], rate[active], mask[active]
        # Variables are normalized joint speeds and one shared comfort slack.
        # The hard constraints never use this slack.
        a = np.column_stack([jac * self.speeds, np.zeros(len(gap))])
        hard_rhs = -cfg.gain * (gap - cfg.clearance) - drift
        soft_a = a[mask].copy()
        soft_a[:, -1] = 1.0
        soft_rhs = -cfg.gain * (gap[mask] - cfg.buffer) - drift[mask]
        matrix = np.concatenate([a, soft_a])
        rhs = np.concatenate([hard_rhs, soft_rhs])
        constraint = LinearConstraint(matrix, rhs, np.inf)
        nominal = np.clip(nominal / self.speeds, -1, 1)
        prior = self.velocity / self.speeds

        def objective(x):
            return (
                np.sum((x[:-1] - nominal) ** 2)
                + cfg.smooth_weight * np.sum((x[:-1] - prior) ** 2)
                + cfg.soft_weight * x[-1] ** 2
            )

        def gradient(x):
            return np.r_[
                2 * (x[:-1] - nominal) + 2 * cfg.smooth_weight * (x[:-1] - prior),
                2 * cfg.soft_weight * x[-1],
            ]

        recovering_limits = bool(
            np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1])
        )
        lower = np.maximum(-1, (self.limits[:, 0] - q) / (self.dt * self.speeds))
        upper = np.minimum(1, (self.limits[:, 1] - q) / (self.dt * self.speeds))
        # A disturbance can leave the measured state outside joint limits.
        # Recover at bounded speed, and report that the safety set was violated.
        lower, upper = np.clip(lower, -1, 1), np.clip(upper, -1, 1)
        dv = self.accelerations * self.dt / self.speeds
        low_acc, high_acc = np.maximum(lower, prior - dv), np.minimum(upper, prior + dv)
        start = np.r_[np.clip(nominal, lower, upper), 0.0]
        if len(soft_rhs):
            start[-1] = max(0, float(np.max(soft_rhs - soft_a[:, :-1] @ start[:-1])))
        solved = None
        emergency = False
        for lo, hi in ((low_acc, high_acc), (lower, upper)):
            if np.any(lo > hi):
                emergency = True
                continue
            solved = minimize(
                objective,
                start,
                jac=gradient,
                method="SLSQP",
                bounds=Bounds(np.r_[lo, 0], np.r_[hi, np.inf]),
                constraints=[constraint] if len(rhs) else [],
                options={"ftol": 1e-8, "maxiter": 80},
            )
            if solved.success and np.all(matrix @ solved.x >= rhs - 1e-5):
                break
            emergency = True
        feasible = bool(
            solved is not None
            and solved.success
            and np.all(matrix @ solved.x >= rhs - 1e-5)
        )
        if feasible:
            velocity = solved.x[:-1] * self.speeds
        else:
            # Best-effort bounded escape, explicitly reported as infeasible.
            # A zero command is not necessarily safe when an obstacle advances.
            def violation(x):
                error = np.minimum(a[:, :-1] @ x - hard_rhs, 0)
                return float(error @ error + 1e-5 * np.sum(x * x))

            escape = minimize(
                violation, start[:-1], method="SLSQP", bounds=Bounds(lower, upper)
            )
            velocity = escape.x * self.speeds
        self.velocity = velocity.copy()
        predicted = distances(q + velocity * self.dt) + rate * self.dt
        return velocity, {
            "cbf_feasible": feasible and not recovering_limits,
            "cbf_emergency": emergency,
            "cbf_joint_limit_recovery": recovering_limits,
            "cbf_soft_slack": float(solved.x[-1]) if feasible else None,
            "cbf_predicted_min": float(np.min(predicted)) if len(predicted) else None,
            "cbf_nonlinear_violation": bool(np.any(predicted < cfg.clearance - 1e-4)),
            "cbf_obstacle_closing": float(max(0, -np.min(rate))) if len(rate) else 0.0,
            "cbf_intervention": float(np.linalg.norm(velocity / self.speeds - nominal)),
        }
