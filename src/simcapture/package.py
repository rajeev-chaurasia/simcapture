"""Validate every episode and write the dataset index.

    uv run python -m simcapture.package EPISODES OUT

OUT/episodes.parquet  one row per episode: scene, seed, frames, every check's
                      verdict and problems, and its split (by seed, within scene)
OUT/boxes.parquet     2D boxes per frame, camera and object, from the instance
                      segmentation
OUT/dataset.json      sensors, robot, simulator and the scene configurations
"""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from simcapture import config, validate
from simcapture.episode import Episode

SPLITS = (("train", 0.8), ("val", 0.1), ("test", 0.1))


def split_of(seed: int) -> str:
    x = int(hashlib.sha256(f"split:{seed}".encode()).hexdigest()[:8], 16) / 2**32
    acc = 0.0
    for name, share in SPLITS:
        acc += share
        if x < acc:
            return name
    return SPLITS[-1][0]


def boxes(ep: Episode) -> list[dict[str, Any]]:
    labels = ep.meta["segmentation"]["labels"]
    out = []
    for cam in ep.meta["cameras"]:
        for k in range(ep.table.num_rows):
            seg = ep.seg(cam, k)
            for i in np.unique(seg):
                name = labels.get(str(int(i)), "")
                if not (name in ("target",) or name.startswith("distractor")):
                    continue
                ys, xs = np.nonzero(seg == i)
                out.append(
                    {
                        "episode_id": ep.meta["episode_id"],
                        "frame": k,
                        "camera": cam,
                        "object": name,
                        "x0": int(xs.min()),
                        "y0": int(ys.min()),
                        "x1": int(xs.max()) + 1,
                        "y1": int(ys.max()) + 1,
                        "pixels": len(xs),
                    }
                )
    return out


def one(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ep = Episode(root)
    result = validate.run(ep)
    m = ep.meta
    row = {
        "episode_id": m["episode_id"],
        "scene_id": m["scene"]["id"],
        "family": m["scene"]["family"],
        "layout": m["scene"]["layout"],
        "seed": m["randomization"]["seed"],
        "frames": ep.table.num_rows,
        "seconds": round(ep.table.num_rows / m["sim"]["record_hz"], 2),
        "passed": validate.passed(result),
        "split": split_of(m["randomization"]["seed"]),
        **{f"ok_{k}": not v for k, v in result.items()},
        "problems": json.dumps({k: v for k, v in result.items() if v}, sort_keys=True),
    }
    return row, boxes(ep)


def main(argv: list[str]) -> int:
    src, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    roots = sorted(p.parent for p in src.glob("*/*/meta.json"))
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(one, roots))
    rows = [r for r, _ in results]
    pq.write_table(pa.Table.from_pylist(rows), out / "episodes.parquet")
    pq.write_table(
        pa.Table.from_pylist([b for _, bs in results for b in bs]), out / "boxes.parquet"
    )
    first = Episode(roots[0]).meta
    card = {
        "scenes": config.load()["scenes"],
        "simulator": first["sim"],
        "robot": first["robot"],
        "cameras": {
            k: {kk: vv for kk, vv in v.items() if kk != "cam_from_world"}
            for k, v in first["cameras"].items()
        },
        "episodes": len(rows),
        "frames": sum(r["frames"] for r in rows),
    }
    (out / "dataset.json").write_text(json.dumps(card, indent=1, sort_keys=True))
    print(
        json.dumps(
            {
                "episodes": len(rows),
                "passed": sum(r["passed"] for r in rows),
                "frames": card["frames"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
