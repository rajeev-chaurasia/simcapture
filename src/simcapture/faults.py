"""Known faults injected into copies of clean episodes. Every validator must
flag the fault meant for it, which shows the checks can fail at all.

    uv run python -m simcapture.faults EPISODES SCRATCH OUT.jsonl

injects every fault into a copy of every episode, validates the copy, and
writes which checks flagged it.
"""

from __future__ import annotations

import itertools
import json
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from simcapture import validate
from simcapture.episode import KINDS, Episode, name

Fault = Callable[[Path], None]


def rows(root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = pq.read_table(root / "steps.parquet").to_pylist()
    return out


def save(root: Path, r: list[dict[str, Any]]) -> None:
    pq.write_table(pa.Table.from_pylist(r), root / "steps.parquet")


def drop_image(root: Path) -> None:
    cam = sorted(Episode(root).meta["cameras"])[0]
    (root / cam / "rgb" / f"{name(len(rows(root)) // 2)}.jpg").unlink()


def late_stamp(root: Path) -> None:
    r = rows(root)
    k = len(r) // 2
    key = sorted(r[k]["stamps"])[0]
    r[k]["stamps"][key] += 0.1
    save(root, r)


def skipped_frame(root: Path) -> None:
    r = rows(root)
    for x in r[len(r) // 2 :]:
        x["t"] += 0.1
        x["stamps"] = {k: v + 0.1 for k, v in x["stamps"].items()}
    save(root, r)


def joint_limit(root: Path) -> None:
    r = rows(root)
    hi = Episode(root).meta["robot"]["upper"]
    r[len(r) // 3]["joint_pos"][3] = hi[3] + 0.2
    save(root, r)


def velocity_spike(root: Path) -> None:
    r = rows(root)
    vmax = Episode(root).meta["robot"]["max_velocity"]
    r[len(r) // 3]["joint_vel"][1] = vmax[1] * 2
    save(root, r)


def dropped_object(root: Path) -> None:
    r = rows(root)
    z0 = r[0]["target_pose"][2]
    for x in r:
        x["target_pose"][2] = z0
    save(root, r)


def arm_hits_table(root: Path) -> None:
    r = rows(root)
    r[len(r) // 2]["contacts"].append({"a": "robot/panda_link4", "b": "table", "force": 25.0})
    save(root, r)


def shifted_actions(root: Path) -> None:
    r = rows(root)
    acts = [x["action"] for x in r]
    for i, x in enumerate(r):
        x["action"] = acts[max(0, i - 3)]
    save(root, r)


def stale_images(root: Path) -> None:
    """Each frame gets the images of the frame before it."""
    for cam in json.loads((root / "meta.json").read_text())["cameras"]:
        for kind in KINDS:
            files = sorted((root / cam / kind).iterdir())
            for older, newer in reversed(list(itertools.pairwise(files))):
                shutil.copyfile(older, newer)


def moved_camera(root: Path) -> None:
    meta = json.loads((root / "meta.json").read_text())
    cam = "front"
    ext = np.array(meta["cameras"][cam]["cam_from_world"])
    ext[0, 3] += 0.25
    meta["cameras"][cam]["cam_from_world"] = ext.tolist()
    (root / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


# Each fault and the check that must catch it.
FAULTS: dict[str, tuple[Fault, str]] = {
    "drop_image": (drop_image, "files"),
    "late_stamp": (late_stamp, "timing"),
    "skipped_frame": (skipped_frame, "timing"),
    "joint_limit": (joint_limit, "trajectory"),
    "velocity_spike": (velocity_spike, "trajectory"),
    "dropped_object": (dropped_object, "task"),
    "arm_hits_table": (arm_hits_table, "collisions"),
    "shifted_actions": (shifted_actions, "actions"),
    "stale_images": (stale_images, "alignment"),
    "moved_camera": (moved_camera, "alignment"),
}


def inject(src: Path, out: Path, fault: str) -> Path:
    dest = out / f"{src.name}--{fault}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    FAULTS[fault][0](dest)
    return dest


def flagged(args: tuple[Path, Path, str]) -> dict[str, Any]:
    src, out, fault = args
    dest = inject(src, out, fault)
    result = validate.run(Episode(dest))
    shutil.rmtree(dest)
    return {
        "episode_id": src.name,
        "fault": fault,
        "meant_for": FAULTS[fault][1],
        "flagged_by": sorted(k for k, v in result.items() if v),
    }


def main(argv: list[str]) -> int:
    src, scratch, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    episodes = sorted(p.parent for p in src.glob("*/*/meta.json"))
    jobs = [(ep, scratch, f) for ep in episodes for f in FAULTS]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(flagged, jobs))
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    caught = sum(r["meant_for"] in r["flagged_by"] for r in rows)
    print(json.dumps({"injected": len(rows), "caught": caught}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
