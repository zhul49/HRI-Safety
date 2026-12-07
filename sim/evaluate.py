"""Check safety-layer runs from their saved evidence and compare them.

Distances are recomputed from the recorded link poses and the Franka's own
link meshes against the person's part triangles (``clearance_series`` from the
repo's avatar verifier), so they do not depend on the sphere model the layer
uses. Contacts are the PhysX contact reports between robot links and the
person's body parts.

    .venv/bin/python scripts/safety/evaluate.py scripts/safety/runs/*_layer-*
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "manipulation"))

# Mesh distance and its 5 mm "touching" resolution come from the repo verifier.
from verify_avatar_arm import TOUCH_M, clearance_series  # noqa: E402


def evaluate(folder, stride=1):
    folder = Path(folder)
    report = json.loads((folder / "report.json").read_text())
    rows = json.loads((folder / "trajectory.json").read_text())
    assert report["success"], f"simulation did not finish: {report.get('error')}"
    assert len(rows) == report["steps"] > 0
    dt = float(report["control_dt_s"])
    time = np.array([r["time_s"] for r in rows])
    distance, closest = clearance_series(folder, stride=stride)
    np.save(folder / "mesh_clearance.npy", distance)
    mesh = np.nan_to_num(distance, nan=np.inf)
    nearest = int(np.argmin(mesh))
    contact_steps = [i for i, r in enumerate(rows) if r["contacts"]]
    impulses = [c["impulse"] for r in rows for c in r["contacts"]]
    command = np.array([r["joint_cmd"] for r in rows])
    # Fastest commanded joint, rad/s: zero while the layer holds the robot.
    command_speed = np.abs(np.diff(command, axis=0, prepend=command[:1])).max(1) / dt
    events = {}
    for e in report["events"]:
        events.setdefault(e["event"], e)
    result = {
        "run": folder.name,
        "scenario": report["scenario"],
        "layer": report["layer"],
        "layer_config": report["layer_config"],
        "steps": len(rows),
        "contact_steps": len(contact_steps),
        "first_contact_s": float(time[contact_steps[0]]) if contact_steps else None,
        "maximum_contact_impulse": float(max(impulses)) if impulses else 0.0,
        "minimum_mesh_distance_m": float(mesh[nearest]),
        "minimum_mesh_distance_time_s": float(time[nearest]),
        "closest_pair": closest[nearest],
        "minimum_layer_gap_m": float(min(r["gap_m"] for r in rows)),
        "arrivals": report.get("arrivals", []),
        "pushes": sum(bool(r["pushed"]) for r in rows),
        "modes": dict(
            Counter(r["layer"]["mode"] if r["layer"] else "off" for r in rows)
        ),
        "median_filter_ms": float(1000 * np.median([r["filter_s"] for r in rows])),
        "median_solve_ms": float(1000 * np.median([r["solve_s"] for r in rows])),
    }
    if contact_steps:
        first = contact_steps[0]
        result["at_first_contact"] = {
            "mode": rows[first]["layer"]["mode"] if rows[first]["layer"] else "off",
            "commanded_joint_speed_rad_s": float(command_speed[first]),
            "pairs": rows[first]["contacts"][:4],
        }
        result["modes_during_contact"] = dict(
            Counter(
                rows[i]["layer"]["mode"] if rows[i]["layer"] else "off"
                for i in contact_steps
            )
        )
    arrivals_b = [a for a in result["arrivals"] if a["goal"] == "B"]
    if report["scenario"] == "blocked":
        result["reached_b_s"] = arrivals_b[0]["time_s"] if arrivals_b else None
        withdrawn = events.get("hand_withdrawn")
        if arrivals_b and withdrawn:
            result["reached_b_after_withdrawal_s"] = (
                arrivals_b[0]["time_s"] - withdrawn["time_s"]
            )
    touched = bool(contact_steps) or result["minimum_mesh_distance_m"] <= TOUCH_M
    result["touched"] = touched
    (folder / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def table(results):
    header = (
        "| Run | Layer | Touched | Contact steps | First contact | Closest (mesh) "
        "| Goals reached | Steps pass / away / slow / stop |"
    )
    lines = [header, "|" + " --- |" * 8]
    for r in results:
        modes = r["modes"]
        counts = " / ".join(
            str(modes.get(m, 0)) for m in ("pass", "away", "slow", "stop")
        )
        first = "" if r["first_contact_s"] is None else f"{r['first_contact_s']:.2f} s"
        lines.append(
            f"| {r['scenario']} | {'on' if r['layer'] else 'off'} "
            f"| {'yes' if r['touched'] else 'no'} | {r['contact_steps']} | {first} "
            f"| {100 * r['minimum_mesh_distance_m']:.1f} cm "
            f"| {len(r['arrivals'])} | {counts if r['layer'] else ''} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    results = []
    for folder in args.folders:
        results.append(evaluate(folder, args.stride))
        print(json.dumps(results[-1]), flush=True)
    print()
    print(table(results))
