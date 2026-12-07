"""Differential-drive navigation comparison: MPC, CBF, and MPC + CBF.

A CPU kinematic benchmark, NOT an Isaac/Stretch hardware validation. Robot
and people are circles; the robot obeys unicycle dynamics and bounded v/w
and acceleration. All controllers see the same current human position and
velocity, not the future script. MPC predicts constant human velocity.
CBF uses the differential-drive control Jacobian, rather than pretending the
base can move sideways. A goal-heading servo supplies CBF's nominal command.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize, minimize_scalar

DT = 0.05
R_ROBOT = 0.30
R_PERSON = 0.28
SPEED_LO = np.array([-0.20, -1.2])
SPEED_HI = np.array([0.35, 1.2])
ACCEL = np.array([0.60, 2.5])
GOAL = np.array([4.0, 0.0])
CASES = (
    "clear",
    "crossing",
    "temporary_block",
    "permanent_block",
    "approaching",
    "narrow_block",
)
METHODS = ("mpc", "cbf", "mpc_cbf")


def person(case, t):
    if case == "clear":
        return np.array([1.8, 1.1]), np.zeros(2)
    if case == "crossing":
        elapsed = np.clip(t - 1.5, 0, 8)
        return np.array([1.6, -1.2 + 0.3 * elapsed]), np.array(
            [0, 0.3 if 1.5 < t < 9.5 else 0]
        )
    if case == "approaching":
        x = 2.6 - 0.25 * np.clip(t - 1, 0, 6)
        y = 0.5 * np.clip(t - 12, 0, 3)
        return np.array([x, y]), np.array(
            [-0.25 if 1 < t < 7 else 0, 0.5 if 12 < t < 15 else 0]
        )
    if case == "permanent_block":
        return np.array([1.8, 0.0]), np.zeros(2)
    y = 0.5 * np.clip(t - 12, 0, 3)
    return np.array([1.8, y]), np.array([0, 0.5 if 12 < t < 15 else 0])


def advance(q, u, dt=DT):
    # Exact constant-twist integration, including the straight-motion limit.
    angle = u[1] * dt
    scale = np.sinc(angle / (2 * np.pi))
    return (
        q
        + np.r_[
            u[0]
            * dt
            * scale
            * np.array([np.cos(q[2] + angle / 2), np.sin(q[2] + angle / 2)]),
            angle,
        ]
    )


def gaps(q, p, wall):
    return np.array(
        [
            np.linalg.norm(q[:2] - p) - R_ROBOT - R_PERSON,
            wall - R_ROBOT - q[1],
            wall - R_ROBOT + q[1],
        ]
    )


def bounded(u, prior):
    return np.clip(
        np.clip(u, prior - ACCEL * DT, prior + ACCEL * DT), SPEED_LO, SPEED_HI
    )


def nominal(q):
    error = GOAL - q[:2]
    yaw = np.arctan2(error[1], error[0]) - q[2]
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    speed = min(0.35, 1.2 * np.linalg.norm(error)) * max(0, np.cos(yaw))
    return np.array([speed, np.clip(2 * yaw, -1.2, 1.2)])


class MobileCBF:
    """Velocity CBF-QP specialized to a circular differential-drive base.

    Angular velocity cannot instantaneously change a circular footprint's
    separation, so the barrier constrains forward/reverse speed. Steering
    comes from the nominal controller, which may be MPC or another planner.
    The scalar convex QP is minimized with a bounded scalar solver.
    """

    def __init__(self, buffer=0.15):
        self.buffer = float(buffer)

    def filter(self, q, command, prior, p, vp, wall):
        direction = np.array([np.cos(q[2]), np.sin(q[2])])
        normal = (q[:2] - p) / max(np.linalg.norm(q[:2] - p), 1e-9)
        gradient = np.array([normal @ direction, -direction[1], direction[1]])
        drift = np.array([-normal @ vp, 0, 0])
        distance = gaps(q, p, wall)
        rhs = -2.0 * (distance - 0.03) - drift
        soft_rhs = -2.0 * (distance - np.array([self.buffer, 0.05, 0.05])) - drift
        nominal_u = bounded(command, prior)
        emergency = False
        feasible = False
        for lower, upper in (
            (
                max(SPEED_LO[0], prior[0] - ACCEL[0] * DT),
                min(SPEED_HI[0], prior[0] + ACCEL[0] * DT),
            ),
            (SPEED_LO[0], SPEED_HI[0]),
        ):
            lo, hi = lower, upper
            feasible = True
            for a, b in zip(gradient, rhs):
                if a > 1e-9:
                    lo = max(lo, b / a)
                elif a < -1e-9:
                    hi = min(hi, b / a)
                elif b > 1e-7:
                    feasible = False
            if feasible and lo <= hi:
                break
            feasible = False
            emergency = True
        if feasible:

            def cost(v):
                return ((v - nominal_u[0]) / 0.35) ** 2 + 250 * np.sum(
                    np.maximum(soft_rhs - gradient * v, 0) ** 2
                )

            v = (
                lo
                if hi - lo < 1e-9
                else minimize_scalar(
                    cost, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7}
                ).x
            )
        else:

            def cost(v):
                return (
                    10000 * np.sum(np.maximum(rhs - gradient * v, 0) ** 2)
                    + (v - nominal_u[0]) ** 2
                )

            v = minimize_scalar(
                cost, bounds=(SPEED_LO[0], SPEED_HI[0]), method="bounded"
            ).x
        return np.array([v, nominal_u[1]]), {
            "cbf_feasible": feasible,
            "cbf_emergency": emergency,
        }


class MobileMPC:
    def __init__(self, buffer=0.15):
        self.buffer = float(buffer)
        self.horizon = 12
        self.dts = np.r_[DT, np.full(self.horizon - 1, 0.25)]
        self.sequence = np.zeros((self.horizon, 2))
        self.tick = 0

    def step(self, q, prior, p, vp, wall):
        n = self.horizon
        dts = self.dts
        future_people = p + np.cumsum(dts)[:, None] * vp

        def costs(flat):
            u = flat.reshape(-1, n, 2)
            angle = u[:, :, 1] * dts
            headings = q[2] + np.cumsum(angle, axis=1) - angle / 2
            step = u[:, :, 0] * dts * np.sinc(angle / (2 * np.pi))
            xy = q[:2] + np.cumsum(
                step[:, :, None]
                * np.stack([np.cos(headings), np.sin(headings)], axis=-1),
                axis=1,
            )
            error = np.sum((xy - GOAL) ** 2, axis=-1)
            human_gap = np.linalg.norm(xy - future_people, axis=-1) - R_ROBOT - R_PERSON
            wall_gap = wall - R_ROBOT - np.abs(xy[:, :, 1])
            change = np.diff(
                np.concatenate([np.broadcast_to(prior, (len(u), 1, 2)), u], axis=1),
                axis=1,
            )
            return (
                np.sum(error, axis=1)
                + 8 * error[:, -1]
                + 2500
                * np.sum(
                    np.maximum(self.buffer - human_gap, 0) ** 2
                    + np.maximum(0.05 - wall_gap, 0) ** 2,
                    axis=1,
                )
                + 0.1 * np.sum(u**2, axis=(1, 2))
                + 0.4 * np.sum(change**2, axis=(1, 2))
            )

        def objective(x):
            epsilon = 1e-5
            batch = np.vstack([x, x[None] + epsilon * np.eye(len(x))])
            values = costs(batch)
            return values[0], (values[1:] - values[0]) / epsilon

        matrix = np.eye(2 * n)
        matrix[2:, :-2] -= np.eye(2 * n - 2)
        delta = (dts[:, None] * ACCEL).reshape(-1)
        lower, upper = -delta.copy(), delta.copy()
        lower[:2] += prior
        upper[:2] += prior
        constraint = LinearConstraint(matrix, lower, upper)
        seeds = [self.sequence.reshape(-1)]
        # Symmetry-breaking rollout seeds let MPC consider both passing sides.
        if self.tick % 20 == 0:
            for side in (-1, 1):
                seed = np.tile([0.3, 0], (n, 1))
                seed[:5, 1] = side * 0.6
                seed[5:, 1] = -side * 0.3
                seeds.append(seed.reshape(-1))
        best = None
        for seed in seeds:
            solution = minimize(
                objective,
                seed,
                jac=True,
                method="SLSQP",
                bounds=Bounds(np.tile(SPEED_LO, n), np.tile(SPEED_HI, n)),
                constraints=[constraint],
                options={"maxiter": 40, "ftol": 1e-4},
            )
            if best is None or solution.fun < best.fun:
                best = solution
        self.sequence = best.x.reshape(n, 2)
        self.tick += 1
        return bounded(self.sequence[0], prior), {"mpc_success": bool(best.success)}


def run(case, method, duration):
    q = np.array([0.0, 0.0, 0.0])
    prior = np.zeros(2)
    wall = 0.65 if case == "narrow_block" else 1.2
    mpc, cbf = MobileMPC(), MobileCBF()
    rows = []
    reached = None
    for step in range(round(duration / DT)):
        t = step * DT
        p, vp = person(case, t)
        started = time.perf_counter()
        info = {}
        if method in ("mpc", "mpc_cbf"):
            u, info = mpc.step(q, prior, p, vp, wall)
        else:
            u = bounded(nominal(q), prior)
        if method in ("cbf", "mpc_cbf"):
            u, flags = cbf.filter(q, u, prior, p, vp, wall)
            info.update(flags)
        elapsed = time.perf_counter() - started
        q = advance(q, u)
        next_p, _ = person(case, t + DT)
        distances = gaps(q, next_p, wall)
        error = float(np.linalg.norm(q[:2] - GOAL))
        if error < 0.10 and reached is None:
            reached = t + DT
        rows.append(
            {
                "t": t + DT,
                "q": q.tolist(),
                "u": u.tolist(),
                "human": next_p.tolist(),
                "human_gap": float(distances[0]),
                "wall_gap": float(min(distances[1:])),
                "goal_error": error,
                "controller_ms": 1000 * elapsed,
                **info,
            }
        )
        prior = u
    return {
        "case": case,
        "method": method,
        "reached_s": reached,
        "human_overlap_frames": sum(r["human_gap"] < 0 for r in rows),
        "wall_overlap_frames": sum(r["wall_gap"] < 0 for r in rows),
        "min_human_gap_m": min(r["human_gap"] for r in rows),
        "min_wall_gap_m": min(r["wall_gap"] for r in rows),
        "final_goal_error_m": rows[-1]["goal_error"],
        "cbf_infeasible_frames": sum(r.get("cbf_feasible") is False for r in rows),
        "mpc_failure_frames": sum(r.get("mpc_success") is False for r in rows),
        "median_controller_ms": float(
            np.median([r["controller_ms"] for r in rows][1:])
        ),
        "p95_controller_ms": float(
            np.percentile([r["controller_ms"] for r in rows][1:], 95)
        ),
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=30)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for case in CASES:
        for method in METHODS:
            summary, rows = run(case, method, args.duration)
            results.append(summary)
            (args.out_dir / f"{case}_{method}.json").write_text(json.dumps(rows) + "\n")
            print(json.dumps(summary), flush=True)
            (args.out_dir / "comparison.json").write_text(
                json.dumps(
                    {
                        "scope": __doc__,
                        "dt": DT,
                        "robot_radius": R_ROBOT,
                        "person_radius": R_PERSON,
                        "results": results,
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
