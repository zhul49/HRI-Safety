"""Run a paired Stretch safety-controller benchmark and save machine-readable metrics.

Example: .venv/bin/python scripts/safety/compare_safety.py --out-dir media/videos/hri_mobile_reach/comparison_v1
Existing completed runs are read, never overwritten. Use a new output directory
when changing controller code. All variants share seed, scene, task goal,
physical model, and actuator limits. The benchmark tests reach variations;
it cannot establish performance on grasping, navigation, or another robot.
"""

import argparse
import ast
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = {
    "block": ("block", []),
    "cross": ("cross", []),
    "clear": ("clear", []),
    "near_block": (
        "block",
        [
            "env.scene.objects.cube.common.pos=[[0.6787116774,-0.70,0.94],[0.6787116774,-0.70,0.94]]",
            "env.sim.seed=57",
        ],
    ),
    "high_cross": (
        "cross",
        [
            "env.scene.objects.cube.common.pos=[[0.6787116774,-0.76,1.04],[0.6787116774,-0.76,1.04]]",
            "env.sim.seed=81",
        ],
    ),
    "lateral_clear": (
        "clear",
        [
            "env.scene.objects.cube.common.pos=[[0.73,-0.76,0.98],[0.73,-0.76,0.98]]",
            "env.sim.seed=91",
        ],
    ),
}


def summarize(folder):
    log = (folder / "run.log").read_text(errors="replace")
    line = next((s for s in log.splitlines() if s.startswith("MPC_RESULT ")), None)
    if line is None or not (folder / "trace.json").exists():
        return {"completed": False}
    result = ast.literal_eval(line.removeprefix("MPC_RESULT "))
    rows = json.loads((folder / "trace.json").read_text())
    person = np.array([r["robot_to_person_m"] for r in rows])
    table = np.array([r["robot_to_table_m"] for r in rows])
    q = np.array([r["arm"] for r in rows])
    cmd = np.array([r["arm_cmd"] for r in rows])
    extension = 4 * q[:, 1]
    peaks = find_peaks(extension, prominence=0.002)[0]
    troughs = find_peaks(-extension, prominence=0.002)[0]
    extrema = np.sort(np.r_[peaks, troughs])
    times = np.array([r["t"] for r in rows])
    reversals = int(np.sum(np.diff(times[extrema]) < 0.5))
    latency = np.array([r["solve_ms"] for r in rows])
    settled = []
    for i in range(16, len(rows)):
        if np.ptp(4 * cmd[i - 15 : i + 1, 1]) < 0.001:
            settled.append(float(abs(4 * (q[i, 1] - cmd[i, 1]))))
    return {
        "completed": True,
        "physical_contact_reporting": result.get("physical_contact_reporting", False),
        "human_contact_frames": result.get("human_contact_frames"),
        "table_contact_frames": result.get("table_contact_frames"),
        **(
            json.loads((folder / "self_collision.json").read_text())
            if (folder / "self_collision.json").exists()
            else {}
        ),
        "reached_s": result.get("reached_at_s"),
        "min_person_m": float(person.min()),
        "min_table_m": float(table.min()),
        "person_overlap_frames": int(np.sum(person < 0)),
        "table_overlap_frames": int(np.sum(table < 0)),
        "minimum_goal_error_m": min(r["gripper_to_cube_m"] for r in rows),
        "final_goal_error_m": result["final_gripper_to_cube_m"],
        "extension_travel_m": float(np.abs(np.diff(extension)).sum()),
        "rapid_extension_reversals": reversals,
        "settled_extension_error_max_m": max(settled) if settled else None,
        "settled_samples": len(settled),
        "controller_ms_median": float(np.median(latency[1:])),
        "controller_ms_p95": float(np.percentile(latency[1:], 95)),
        "over_33ms_fraction": float(np.mean(latency[1:] > 33.333)),
        "cbf_infeasible_frames": sum(r.get("cbf_feasible") is False for r in rows),
        "cbf_emergency_frames": sum(r.get("cbf_emergency", False) for r in rows),
        "cbf_nonlinear_violation_frames": sum(
            r.get("cbf_nonlinear_violation", False) for r in rows
        ),
        "failed_mpc_solves": result["mpc_failed_solves"],
        "hand_out_s": result.get("hand_out_s"),
    }


def report(out):
    results = {}
    for scenario in SCENARIOS:
        for method in ("mpc", "cbf", "mpc_cbf"):
            folder = out / f"{scenario}_{method}"
            if (folder / "run.log").exists():
                results[f"{scenario}_{method}"] = summarize(folder)
    payload = {
        "scope": "Paired simulated Stretch reaches; whole-body sphere/hull clearance, not hardware certification.",
        "scenarios": SCENARIOS,
        "results": results,
    }
    (out / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS)
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["mpc", "cbf", "mpc_cbf"],
        default=["mpc", "cbf", "mpc_cbf"],
    )
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        print(json.dumps(report(out), indent=2))
        return
    files = [
        "legacy/mpc_reach/mpc_reach.py",
        "scripts/safety/cbf.py",
        "src/magicsim/Env/Planner/CuroboReactive.py",
    ]
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    provenance = out / "source_hashes.json"
    if provenance.exists() and json.loads(provenance.read_text()) != hashes:
        raise RuntimeError(
            "Controller source changed: use a new output directory to keep the comparison paired."
        )
    provenance.write_text(json.dumps(hashes, indent=2) + "\n")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=args.gpu,
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    env.pop("PYTHONPATH", None)
    env.pop("LD_LIBRARY_PATH", None)
    for scenario in args.scenarios:
        kind, overrides = SCENARIOS[scenario]
        for method in args.methods:
            folder = out / f"{scenario}_{method}"
            if (folder / "run.log").exists():
                if summarize(folder)["completed"]:
                    continue
                raise RuntimeError(
                    f"Incomplete previous run at {folder}; inspect it and use a new directory."
                )
            folder.mkdir(parents=True)
            cmd = [
                str(ROOT / "src/magicsim/Env/Test/run_with_kit_usd.sh"),
                "legacy/mpc_reach/mpc_reach.py",
                "--config",
                "src/magicsim/Task/MobileManip/Conf/hri_mobile_reach_env.yaml",
                "--out-dir",
                str(folder),
                "--steps",
                "450",
                "--controller",
                method,
                "--avoid-person",
                "--overview",
                "1.6",
                "-0.2",
                "1.5",
                "0.68",
                "-0.8",
                "0.95",
            ]
            mix = {k: float(k == kind) for k in ("block", "cross", "clear")}
            for override in [f"task.person_motion.mix={json.dumps(mix)}", *overrides]:
                cmd += ["--set", override]
            if scenario == "lateral_clear":
                cmd.append("--free-wrist")
            (folder / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
            print(time.strftime("%H:%M:%S"), scenario, method, "started", flush=True)
            with (folder / "run.log").open("w") as log:
                try:
                    run = subprocess.run(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=900,
                        check=False,
                    )
                    status = run.returncode
                except subprocess.TimeoutExpired:
                    status = "timeout"
            metrics = report(out)[f"{scenario}_{method}"]
            print(
                time.strftime("%H:%M:%S"),
                scenario,
                method,
                status,
                json.dumps(metrics),
                flush=True,
            )


if __name__ == "__main__":
    main()
