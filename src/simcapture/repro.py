"""Compare episodes recorded twice from the same seeds.

    uv run python -m simcapture.repro FIRST SECOND OUT.json

For each episode recorded in both runs: whether every randomized parameter is
identical, the largest joint-position difference over the episode, the target's
final-position difference, and the mean pixel difference between the two runs'
front-camera images.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from simcapture.episode import Episode


def compare(a: Episode, b: Episode) -> dict[str, Any]:
    n = min(a.table.num_rows, b.table.num_rows)
    qa, qb = a.col("joint_pos")[:n], b.col("joint_pos")[:n]
    pa, pb = a.col("target_pose")[:, :3], b.col("target_pose")[:, :3]
    diffs = []
    for k in range(0, n, max(1, n // 10)):
        x = np.asarray(Image.open(a.path("front", "rgb", k)), np.float64)
        y = np.asarray(Image.open(b.path("front", "rgb", k)), np.float64)
        diffs.append(float(np.mean(np.abs(x - y))))
    return {
        "episode_id": a.meta["episode_id"],
        "same_parameters": a.meta["randomization"] == b.meta["randomization"],
        "frames": [a.table.num_rows, b.table.num_rows],
        "max_joint_diff_rad": round(float(np.max(np.abs(qa - qb))), 6),
        "final_target_diff_m": round(float(np.linalg.norm(pa[-1] - pb[-1])), 6),
        "mean_pixel_diff": round(float(np.mean(diffs)), 4),
    }


def main(argv: list[str]) -> int:
    first, second, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    rows = []
    for meta in sorted(second.glob("*/*/meta.json")):
        twin = first / meta.parent.relative_to(second)
        if (twin / "meta.json").exists():
            rows.append(compare(Episode(twin), Episode(meta.parent)))
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(
        json.dumps(
            {"episodes": len(rows), "same_parameters": sum(r["same_parameters"] for r in rows)}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
