"""Make plots and a local side-by-side video review from compare_safety output."""

import argparse
import html
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = {"mpc": "MPC", "cbf": "CBF + Cartesian servo", "mpc_cbf": "MPC + CBF"}
COLORS = {"mpc": "#b34b3c", "cbf": "#217a59", "mpc_cbf": "#465bc6"}


def render(root):
    data = json.loads((root / "comparison.json").read_text())
    result = data["results"]
    scenarios = [
        s
        for s in data["scenarios"]
        if any(result.get(f"{s}_{m}", {}).get("completed") for m in METHODS)
    ]
    aggregate = {}
    for method in METHODS:
        runs = [
            v
            for k, v in result.items()
            if k.endswith("_" + method)
            and k.removesuffix("_" + method) in data["scenarios"]
            and v.get("completed")
        ]
        aggregate[method] = {
            "completed_runs": len(runs),
            "reached_runs": sum(r["reached_s"] is not None for r in runs),
            "reached_without_modeled_overlap": sum(
                r["reached_s"] is not None
                and r["person_overlap_frames"] == 0
                and r["table_overlap_frames"] == 0
                and r.get("self_overlap_frames", 0) == 0
                for r in runs
            ),
            "reached_without_contacts_or_overlap": sum(
                r["reached_s"] is not None
                and r.get("physical_contact_reporting", False)
                and r.get("human_contact_frames") == 0
                and r.get("table_contact_frames") == 0
                and r["person_overlap_frames"] == 0
                and r["table_overlap_frames"] == 0
                and r.get("self_overlap_frames", 0) == 0
                for r in runs
            ),
            "human_contact_frames": sum(
                r.get("human_contact_frames") or 0 for r in runs
            ),
            "table_contact_frames": sum(
                r.get("table_contact_frames") or 0 for r in runs
            ),
            "human_overlap_frames": sum(r["person_overlap_frames"] for r in runs),
            "table_overlap_frames": sum(r["table_overlap_frames"] for r in runs),
            "rapid_extension_reversals": sum(
                r["rapid_extension_reversals"] for r in runs
            ),
            "median_of_run_controller_ms": float(
                np.median([r["controller_ms_median"] for r in runs])
            )
            if runs
            else None,
            "cbf_infeasible_frames": sum(r["cbf_infeasible_frames"] for r in runs),
        }
    (root / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    sections = []
    for scenario in scenarios:
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        videos = []
        table_rows = []
        for method, label in METHODS.items():
            key = f"{scenario}_{method}"
            folder = root / key
            if not (folder / "trace.json").exists():
                continue
            rows = json.loads((folder / "trace.json").read_text())
            t = [r["t"] for r in rows]
            for ax, field, scale in zip(
                axes, ["robot_to_person_m", "gripper_to_cube_m", "arm"], [100, 100, 400]
            ):
                y = [
                    r[field][1] * scale if field == "arm" else r[field] * scale
                    for r in rows
                ]
                ax.plot(t, y, color=COLORS[method], label=label, linewidth=1.5)
            videos.append(
                f'<div><h3>{label}</h3><video controls preload="metadata" src="{key}/overview.mp4"></video><p><a href="{key}/head_cam.mp4">Head camera</a> · <a href="{key}/wrist_cam.mp4">Wrist camera</a> · <a href="{key}/trace.json">Trace</a></p></div>'
            )
            r = result.get(key, {})
            if r.get("completed"):
                reached = (
                    f"{r['reached_s']:.2f} s"
                    if r["reached_s"] is not None
                    else "Not reached"
                )
                table_rows.append(
                    f"<tr><td>{label}</td><td>{reached}</td><td>{100 * r['min_person_m']:.2f} cm</td><td>{100 * r['min_table_m']:.2f} cm</td><td>{r.get('human_contact_frames', '—')} / {r.get('table_contact_frames', '—')}</td><td>{r['person_overlap_frames']} / {r['table_overlap_frames']}</td><td>{r['rapid_extension_reversals']}</td><td>{r['controller_ms_median']:.1f} / {r['controller_ms_p95']:.1f} ms</td><td>{r['cbf_infeasible_frames'] if method != 'mpc' else '—'}</td></tr>"
                )
        if not videos:
            plt.close(fig)
            continue
        axes[0].axhline(0, color="black", linewidth=1)
        axes[0].axhline(
            8, color="gray", linestyle=":", label="8 cm reference (hand comfort buffer)"
        )
        axes[1].axhline(5, color="gray", linestyle=":", label="Reach success threshold")
        for ax, ylabel in zip(
            axes,
            ["Whole-body human gap (cm)", "Cube distance (cm)", "Arm extension (cm)"],
        ):
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize=8, loc="upper right")
        axes[2].set_xlabel("Simulation time (s)")
        fig.suptitle(scenario.replace("_", " ").title())
        fig.tight_layout()
        fig.savefig(root / f"{scenario}.png", dpi=150)
        plt.close(fig)
        inputs = [root / f"{scenario}_{method}" / "overview.mp4" for method in METHODS]
        if all(
            result.get(f"{scenario}_{method}", {}).get("completed")
            for method in METHODS
        ):
            output = root / f"{scenario}_compare.mp4"
            if not output.exists() or output.stat().st_size == 0:
                command = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-filter_complex_threads",
                    "1",
                ]
                for path in inputs:
                    command += ["-i", str(path)]
                filters = [
                    f"[{i}:v]drawtext=text='{label}':x=12:y=12:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7[v{i}]"
                    for i, label in enumerate(METHODS.values())
                ]
                filters.append("[v0][v1][v2]hstack=inputs=3[v]")
                command += [
                    "-filter_complex",
                    ";".join(filters),
                    "-map",
                    "[v]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "22",
                    str(output),
                ]
                subprocess.run(command, check=True)
        sections.append(
            f'<section id="{scenario}"><h2>{scenario.replace("_", " ").title()}</h2><p><a href="{scenario}_compare.mp4">Open combined comparison video</a></p><button onclick="playGroup(this)">Play these three together</button><button onclick="pauseGroup(this)">Pause</button><div class="videos">{"".join(videos)}</div><div class="table"><table><thead><tr><th>Controller</th><th>Reached</th><th>Min human gap</th><th>Min table gap</th><th>PhysX contact frames human/table</th><th>Overlap frames human/table</th><th>Rapid reversals</th><th>Controller median/p95</th><th>CBF infeasible frames</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table></div><img src="{scenario}.png" alt="Human clearance, task error and extension over time"></section>'
        )
    summaries = []
    for method, label in METHODS.items():
        r = aggregate[method]
        if r["completed_runs"]:
            summaries.append(
                f"<tr><td>{label}</td><td>{r['reached_runs']}/{r['completed_runs']}</td><td>{r['reached_without_contacts_or_overlap']}/{r['completed_runs']}</td><td>{r['human_contact_frames']} / {r['table_contact_frames']}</td><td>{r['human_overlap_frames']} / {r['table_overlap_frames']}</td><td>{r['rapid_extension_reversals']}</td><td>{r['median_of_run_controller_ms']:.1f} ms</td></tr>"
            )
    content = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Stretch safety controller comparison</title><style>body{font:16px system-ui,sans-serif;max-width:1400px;margin:35px auto;padding:0 20px;color:#26313b;background:#f8fafb}h1{font-size:30px}h2{margin-top:0}.videos{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}video{width:100%;border-radius:8px;background:#111}section{background:white;padding:22px;margin:28px 0;border:1px solid #d8dee4;border-radius:12px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #ddd}.table{overflow:auto}img{max-width:100%;display:block;margin:15px auto}button{padding:9px 13px;margin:0 8px 10px 0;cursor:pointer}a{color:#315ac0}.note{max-width:1050px;color:#4b5663}nav a{margin-right:20px}</style><h1>Stretch safety controller comparison</h1><p class="note">Paired 15-second simulated reaches. Identical human timelines and task goals within each case; all controllers use the corrected robot inertias. CBF uses a Cartesian pose servo; the hybrid filters MPC commands. Neither CBF variant uses a fixed retreat pose. Videos continue after first task success to test later hand approaches.</p>"""
    content += (
        "<nav>"
        + " ".join(
            f'<a href="#{s}">{html.escape(s.replace("_", " "))}</a>' for s in scenarios
        )
        + "</nav>"
    )
    content += (
        "<h2>Completed results</h2><table><thead><tr><th>Controller</th><th>Reached</th><th>Reached without contact or modeled overlap</th><th>PhysX human/table contacts</th><th>Human/table overlap frames</th><th>Rapid reversals</th><th>Median run latency</th></tr></thead><tbody>"
        + "".join(summaries)
        + "</tbody></table>"
    )
    content += '<p class="note">PhysX contact counts include touch events with contact points, including zero-impulse touches. Negative gap means overlap in the robot sphere / avatar hull model. The 8 cm buffer is soft and applies to hands and forearms, not the entire person. Reversal counts require at least 2 mm of extension change and successive extrema less than 0.5 s apart; intentional yielding can contribute. A CBF failure means the optimizer did not return a solution satisfying all linearized conditions; this is not a proof that no such solution exists. Best-effort escape is logged, not certified safe. MPC collision avoidance is a penalty and does not supply an equivalent feasibility certificate. Latency excludes the first cold solve. Physics advances synchronously: delays beyond 33 ms were measured but were not injected into human motion.</p>'
    content += '<p class="note">Scope: these cases test reach variations, not grasping, placing, navigation, or transfer to another robot. MPC plans against padded body-part boxes; CBF evaluates tight hulls. These results compare the implemented configurations, not a universal ranking of the algorithms. See <a href="comparison.json">metrics</a>, <a href="source_hashes.json">source hashes</a>, and each run’s command.json for reproduction.</p>'
    content += "".join(sections)
    content += """<script>function playGroup(button){const vs=button.closest('section').querySelectorAll('video');vs.forEach(v=>{v.currentTime=0;v.play()})}function pauseGroup(button){button.closest('section').querySelectorAll('video').forEach(v=>v.pause())}</script></html>"""
    (root / "review.html").write_text(content)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
