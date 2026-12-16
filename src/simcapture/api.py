"""The dataset viewer's API.

    SIMCAPTURE_DATA=var/episodes SIMCAPTURE_INDEX=var/dataset \\
        uv run uvicorn simcapture.api:app --port 8000
"""

from __future__ import annotations

import io
import json
import os
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Response
from PIL import Image

from simcapture.episode import Episode

DATA = Path(os.environ.get("SIMCAPTURE_DATA", "var/episodes"))
INDEX = Path(os.environ.get("SIMCAPTURE_INDEX", "var/dataset"))
app = FastAPI(title="SimCapture")
PALETTE = (np.random.default_rng(3).integers(40, 255, size=(4096, 3))).astype(np.uint8)


@cache
def index() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = pq.read_table(INDEX / "episodes.parquet").to_pylist()
    return rows


def root_of(episode_id: str) -> Path:
    root = DATA / episode_id.split("-")[0] / episode_id
    if not (root / "meta.json").exists():
        raise HTTPException(404, "no such episode")
    return root


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    rows = index()
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["scene_id"]].append(r)
    scenes = [
        {
            "scene_id": s,
            "family": v[0]["family"],
            "layout": v[0]["layout"],
            "episodes": len(v),
            "passed": sum(x["passed"] for x in v),
            "frames": sum(x["frames"] for x in v),
            "thumb_episode": v[0]["episode_id"],
        }
        for s, v in sorted(by.items())
    ]
    checks = [k[3:] for k in rows[0] if k.startswith("ok_")] if rows else []
    return {
        "episodes": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "passed": sum(r["passed"] for r in rows),
        "passed_frames": sum(r["frames"] for r in rows if r["passed"]),
        "checks": {c: sum(r[f"ok_{c}"] for r in rows) for c in checks},
        "splits": {
            s: sum(r["split"] == s for r in rows if r["passed"]) for s in ("train", "val", "test")
        },
        "scenes": scenes,
    }


@app.get("/api/episodes")
def episodes(scene: str = "", status: str = "") -> list[dict[str, Any]]:
    out = [
        r
        for r in index()
        if (not scene or r["scene_id"] == scene)
        and (not status or (status == "passed") == r["passed"])
    ]
    return [
        {k: v for k, v in r.items() if k != "problems"} | {"problems": json.loads(r["problems"])}
        for r in out
    ]


@app.get("/api/episodes/{episode_id}")
def episode(episode_id: str) -> dict[str, Any]:
    ep = Episode(root_of(episode_id))
    row = next(r for r in index() if r["episode_id"] == episode_id)
    t = ep.table

    def series(name: str) -> list[Any]:
        return [[round(float(x), 4) for x in v] for v in t.column(name).to_pylist()]

    return {
        "meta": {
            k: ep.meta[k]
            for k in ("episode_id", "scene", "randomization", "sim", "outcome", "n_frames")
        },
        "joints": ep.meta["robot"]["joints"],
        "cameras": {
            k: {kk: v[kk] for kk in ("width", "height")} for k, v in ep.meta["cameras"].items()
        },
        "t": [round(float(x), 3) for x in t.column("t").to_pylist()],
        "joint_pos": series("joint_pos"),
        "action": series("action"),
        "ee": [p[:3] for p in series("ee_pose")],
        "target": [p[:3] for p in series("target_pose")],
        "phase": t.column("phase").to_pylist() if "phase" in t.column_names else [],
        "contacts": [len(c) for c in t.column("contacts").to_pylist()],
        "passed": row["passed"],
        "problems": json.loads(row["problems"]),
        "split": row["split"],
    }


@app.get("/media/{episode_id}/{cam}/{kind}/{k}")
def media(episode_id: str, cam: str, kind: str, k: int) -> Response:
    ep_root = root_of(episode_id)
    if kind == "rgb":
        path = ep_root / cam / "rgb" / f"{k:06d}.jpg"
        if not path.exists():
            raise HTTPException(404, "no such frame")
        return Response(path.read_bytes(), media_type="image/jpeg")
    ep = Episode(ep_root)
    if kind == "depth":
        d = ep.depth(cam, k)
        valid = d > 0
        lo, hi = np.percentile(d[valid], [2, 98]) if valid.any() else (0.0, 1.0)
        x = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
        # Near is warm, far is cool, missing depth is black.
        rgb = np.stack([1 - x, 0.4 + 0.4 * (1 - abs(x - 0.5) * 2), x], -1) * 255
        rgb[~valid] = 0
        img = Image.fromarray(rgb.astype(np.uint8))
    elif kind == "seg":
        img = Image.fromarray(PALETTE[ep.seg(cam, k) % len(PALETTE)])
    else:
        raise HTTPException(404, "kind is rgb, depth or seg")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")
