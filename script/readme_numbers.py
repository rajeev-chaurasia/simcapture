"""Render the README results from evidence/*/summary.json.

uv run python -m script.readme_numbers [--check]
"""

from __future__ import annotations

import glob
import json
import sys
from typing import Any

START = "<!-- results:start -->"
END = "<!-- results:end -->"
CHECK_NAMES = {
    "files": "Files",
    "timing": "Timing",
    "trajectory": "Trajectory",
    "task": "Task",
    "collisions": "Collisions",
    "actions": "Actions",
    "alignment": "Alignment",
}


def table() -> str:
    s: dict[str, Any] = {}
    for path in sorted(glob.glob("evidence/*/summary.json")):
        with open(path, encoding="utf-8") as f:
            x = json.load(f)
        s[x["phase"]] = x[x["phase"]]
    c, v, f, r, g = s["capture"], s["validation"], s["faults"], s["repro"], s["cloud"]
    sp = v["splits"]
    out = [
        START,
        "| Dataset | Result |",
        "|---|---|",
        f"| Recorded | **{c['episodes']} episodes**, {c['frames']:,} frames across"
        f" {c['scenes']} scene configurations, in {c['wall_hours']} GPU hours on an"
        f" {c['gpu']} ({c['seconds_per_episode']} s an episode) |",
        f"| Passed every check | **{v['passed']} episodes, {v['frames_passed']:,} frames**,"
        f" from {v['scenes_with_passes']} of {c['scenes']} scenes |",
        "| Splits (by seed) | "
        + ", ".join(
            f"{k} {sp[k]['episodes']} episodes / {sp[k]['frames']:,} frames"
            for k in ("train", "val", "test")
        )
        + " |",
        f"| Annotations | RGB, depth and instance segmentation from 2 cameras per frame;"
        f" {v['boxes']:,} 2D object boxes; joint states, actions, end-effector and object"
        " poses, contacts |",
        f"| Randomization | {c['unique_seeds']} distinct seeds; {c['table_materials']} table"
        f" materials; dome light intensity {c['dome_intensity_range'][0]:.0f} to"
        f" {c['dome_intensity_range'][1]:.0f}; targets "
        + ", ".join(f"{k} {n}" for k, n in c["target_kinds"].items())
        + " |",
        "",
        "| Check | Episodes failing |",
        "|---|---|",
    ]
    out += [f"| {name} | {v['failed_by_check'][k]} |" for k, name in CHECK_NAMES.items()]
    out += [
        "",
        f"| Fault injected into each of the {f['episodes']} episodes that passed | Check meant"
        " to catch it | Caught |",
        "|---|---|---|",
    ]
    out += [
        f"| `{k}` | {CHECK_NAMES[x['check']]} | {x['caught']}/{x['injected']} |"
        for k, x in f["by_fault"].items()
    ]
    out += [
        "",
        "| Reproducibility | Result |",
        "|---|---|",
        f"| Episodes recorded again from the same seeds | {r['episodes']} |",
        f"| Identical randomized parameters | {r['same_parameters']}/{r['episodes']} |",
        f"| Identical frame count | {r['same_frame_count']}/{r['episodes']} |",
        f"| Largest joint difference | {r['max_joint_diff_rad']:.4g} rad |",
        f"| Largest final target position difference | {1000 * r['max_final_target_diff_m']:.3g}"
        " mm |",
        f"| Largest mean pixel difference (front camera) | {r['max_mean_pixel_diff']:.3g} of 255 |",
        f"| Cloud resources left after teardown | {g['left']} of {g['checks']} checks |",
        "",
        "Rendered by `uv run python -m script.readme_numbers` from"
        " `evidence/*/summary.json`; CI fails if these tables and the evidence disagree.",
        END,
    ]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    with open("README.md", encoding="utf-8") as f:
        readme = f.read()
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    updated = head + table() + tail
    if "--check" in argv[1:]:
        if updated != readme:
            print("README.md results do not match the evidence", file=sys.stderr)
            return 1
        return 0
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(updated)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
