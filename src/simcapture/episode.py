"""The on-disk episode: one folder per episode.

    meta.json                 scene, seed, randomization, sensors, robot, outcome
    steps.parquet             one row per recorded frame: time, joint state, action,
                              end-effector and object poses, contacts, sensor stamps
    <camera>/rgb/000000.jpg   colour
    <camera>/depth/000000.png depth along the optical axis, uint16 millimetres
    <camera>/seg/000000.png   instance ids, uint16; meta.json maps ids to labels

Poses are [x, y, z, qw, qx, qy, qz] in metres in the world frame. Camera
extrinsics are OpenCV-style: cam_from_world maps world points into a frame
with +z along the optical axis and +y down the image.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from PIL import Image

KINDS = ("rgb", "depth", "seg")


def name(k: int) -> str:
    return f"{k:06d}"


class Writer:
    def __init__(self, root: Path, meta: dict[str, Any]) -> None:
        self.root, self.meta, self.rows = root, meta, []  # type: ignore[var-annotated]
        for cam in meta["cameras"]:
            for kind in KINDS:
                (root / cam / kind).mkdir(parents=True, exist_ok=True)

    def frame(
        self, k: int, images: dict[str, dict[str, NDArray[Any]]], row: dict[str, Any]
    ) -> None:
        for cam, img in images.items():
            Image.fromarray(img["rgb"][..., :3]).save(
                self.root / cam / "rgb" / f"{name(k)}.jpg", quality=92
            )
            depth = np.nan_to_num(img["depth"], nan=0.0, posinf=0.0, neginf=0.0)
            mm = np.clip(np.round(depth * 1000), 0, 65535).astype(np.uint16)
            Image.fromarray(mm).save(self.root / cam / "depth" / f"{name(k)}.png")
            Image.fromarray(img["seg"].astype(np.uint16)).save(
                self.root / cam / "seg" / f"{name(k)}.png"
            )
        self.rows.append({"frame": k, **row})

    def close(self, outcome: dict[str, Any]) -> None:
        pq.write_table(pa.Table.from_pylist(self.rows), self.root / "steps.parquet")
        meta = {**self.meta, "n_frames": len(self.rows), "outcome": outcome}
        (self.root / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))


class Episode:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.meta: dict[str, Any] = json.loads((root / "meta.json").read_text())
        self.table = pq.read_table(root / "steps.parquet")

    def col(self, name: str) -> NDArray[np.float64]:
        return np.array(self.table.column(name).to_pylist(), dtype=np.float64)

    def rows(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = self.table.to_pylist()
        return out

    def path(self, cam: str, kind: str, k: int) -> Path:
        return self.root / cam / kind / f"{name(k)}.{'jpg' if kind == 'rgb' else 'png'}"

    def depth(self, cam: str, k: int) -> NDArray[np.float64]:
        return np.asarray(Image.open(self.path(cam, "depth", k)), np.float64) / 1000.0

    def seg(self, cam: str, k: int) -> NDArray[np.int64]:
        return np.asarray(Image.open(self.path(cam, "seg", k)), np.int64)


def project(
    K: list[list[float]], cam_from_world: list[list[float]], p: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Pixel (u, v) and depth of a world point."""
    c = np.asarray(cam_from_world) @ np.append(p, 1.0)
    uvw = np.asarray(K) @ c[:3]
    return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2]), float(c[2])
