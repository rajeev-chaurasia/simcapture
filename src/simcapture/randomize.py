"""Everything random about an episode, drawn from one seed before the scene is built.

The draw is plain NumPy, so the parameters can be recomputed anywhere from the
seed alone; the simulator only applies them. An episode's metadata keeps both
the seed and the parameters, and validation checks that they agree.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


def episode_seed(dataset_seed: int, scene_id: str, index: int) -> int:
    digest = hashlib.sha256(f"{dataset_seed}:{scene_id}:{index}".encode()).hexdigest()
    return int(digest[:12], 16)


def color(rng: np.random.Generator) -> list[float]:
    h = rng.uniform(0, 1)
    s, v = rng.uniform(0.35, 0.95), rng.uniform(0.35, 0.95)
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return [round(float(x), 4) for x in rgb]


def place(
    rng: np.random.Generator, region: list[list[float]], taken: list[list[float]], gap: float
) -> list[float]:
    """A spot in the region at least `gap` from every spot already taken."""
    for _ in range(200):
        xy = [
            float(rng.uniform(region[0][0], region[0][1])),
            float(rng.uniform(region[1][0], region[1][1])),
        ]
        if all(math.dist(xy, t) >= gap for t in taken):
            return [round(v, 4) for v in xy]
    raise ValueError("no free spot in the pick region")


def obj(rng: np.random.Generator, kind: str, xy: list[float], r: dict[str, Any]) -> dict[str, Any]:
    base = float(rng.uniform(*r["object_base_size_m"]))
    scale = [round(float(rng.uniform(*r["object_scale"])), 4) for _ in range(3)]
    if kind in ("cube", "cylinder", "capsule"):
        # Keep the grip width within the gripper's 8 cm opening.
        scale[0] = scale[1] = min(scale[0], 0.07 / base)
    else:
        # Scanned objects scale evenly, so they keep their shape.
        scale = [scale[0]] * 3
    return {
        "kind": kind,
        "size_m": round(base, 4),
        "scale": scale,
        "xy": xy,
        "yaw_deg": round(float(rng.uniform(*r["object_yaw_deg"])), 2),
        "color": color(rng),
        "roughness": round(float(rng.uniform(*r["roughness"])), 3),
        "metallic": round(float(rng.uniform(*r["metallic"])), 3),
    }


def sample(cfg: dict[str, Any], scene: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    r = cfg["randomization"]
    fam, lay = cfg["families"][scene["family"]], cfg["layouts"][scene["layout"]]
    cam = cfg["capture"]["cameras"]["front"]

    def jitter(s: float) -> list[float]:
        return [round(float(rng.uniform(-s, s)), 4) for _ in range(3)]

    taken = [lay["place"]]
    target_xy = place(rng, lay["pick_region"], taken, 0.12)
    taken.append(target_xy)
    target = obj(rng, str(rng.choice(fam["target"])), target_xy, r)
    distractors = []
    for _ in range(lay["distractors"]):
        xy = place(rng, [[0.30, 0.70], [-0.35, 0.35]], taken, 0.12)
        taken.append(xy)
        distractors.append(obj(rng, str(rng.choice(fam["distractors"])), xy, r))
    return {
        "seed": seed,
        "lighting": {
            "dome_intensity": round(float(rng.uniform(*r["light_intensity"])), 1),
            "temperature_k": round(float(rng.uniform(*r["light_temperature_k"])), 1),
            "key_azimuth_deg": round(float(rng.uniform(*r["key_light_azimuth_deg"])), 2),
            "key_elevation_deg": round(float(rng.uniform(*r["key_light_elevation_deg"])), 2),
            "key_intensity": round(float(rng.uniform(*r["key_light_intensity"])), 1),
        },
        "front_camera": {
            "position": [
                round(a + b, 4)
                for a, b in zip(cam["position"], jitter(r["camera_position_jitter_m"]), strict=True)
            ],
            "look_at": [
                round(a + b, 4)
                for a, b in zip(cam["look_at"], jitter(r["camera_look_jitter_m"]), strict=True)
            ],
            "focal_mm": round(float(rng.uniform(*r["camera_focal_mm"])), 3),
        },
        "table_material": str(rng.choice(r["table_materials"])),
        "target": target,
        "distractors": distractors,
        "place_xy": [float(v) for v in lay["place"]],
    }
