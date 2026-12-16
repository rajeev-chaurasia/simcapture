"""A clean episode built without a simulator: a smooth joint trajectory, an end
effector moving along a known path, and images where that path is drawn as the
robot, so every validator has exact answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from simcapture.episode import Writer, project

JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
LOWER = [-2.9, -1.76, -2.9, -3.07, -2.9, -0.02, -2.9, 0.0, 0.0]
UPPER = [2.9, 1.76, 2.9, -0.07, 2.9, 3.75, 2.9, 0.04, 0.04]
VMAX = [2.17, 2.17, 2.17, 2.17, 2.61, 2.61, 2.61, 0.2, 0.2]
W, H = 160, 120
K = [[150.0, 0.0, W / 2], [0.0, 150.0, H / 2], [0.0, 0.0, 1.0]]
# Camera 1.2 m in front of the table looking back along -x, +y image axis down.
CAM = [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.4], [-1.0, 0.0, 0.0, 1.2], [0.0, 0.0, 0.0, 1.0]]


def episode(root: Path, n: int = 40, hz: int = 10) -> Path:
    meta: dict[str, Any] = {
        "episode_id": root.name,
        "scene": {"id": "s01", "family": "cubes", "layout": "plate_left", "table_top_z": 0.0},
        "sim": {"record_hz": hz, "physics_hz": 60},
        "robot": {
            "joints": JOINTS,
            "lower": LOWER,
            "upper": UPPER,
            "max_velocity": VMAX,
            "ee_link": "panda_hand",
        },
        "cameras": {"front": {"K": K, "width": W, "height": H, "cam_from_world": CAM}},
        "segmentation": {"robot_ids": [1], "labels": {"1": "robot/panda_hand", "2": "target"}},
        "randomization": {"place_xy": [0.45, 0.30], "seed": 1},
    }
    w = Writer(root, meta)
    s = np.linspace(0, 1, n)
    q = np.zeros((n, 9))
    q[:, 0] = 0.6 * np.sin(np.pi * s)
    q[:, 3] = -2.0 + 0.5 * s
    q[:, 7:] = 0.04 * (s < 0.4)[:, None] + 0.04 * (s > 0.8)[:, None]
    qd = np.gradient(q, 1 / hz, axis=0)
    # Each action is where the joints are one frame later.
    act = np.vstack([q[1:], q[-1:]])
    ee = np.stack(
        [0.45 + 0.1 * np.cos(np.pi * s), 0.3 * s - 0.1, 0.1 + 0.15 * np.sin(np.pi * s)], 1
    )
    target = np.stack(
        [
            0.45 + 0.0 * s,
            -0.1 + 0.4 * np.clip(s * 2 - 0.6, 0, 1),
            0.02 + 0.1 * np.sin(np.pi * np.clip(s * 2 - 0.6, 0, 1)),
        ],
        1,
    )
    for k in range(n):
        seg = np.zeros((H, W), np.uint16)
        depth = np.full((H, W), 2.0, np.float32)
        u, v, z = project(K, CAM, ee[k])
        y, x = np.ogrid[:H, :W]
        blob = (x - u) ** 2 + (y - v) ** 2 <= 5**2
        seg[blob], depth[blob] = 1, z
        tu, tv, _ = project(K, CAM, target[k])
        box = (abs(x - tu) <= 3) & (abs(y - tv) <= 3) & ~blob
        seg[box] = 2
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[blob] = 200
        t = k / hz
        w.frame(
            k,
            {"front": {"rgb": rgb, "depth": depth, "seg": seg}},
            {
                "t": t,
                "stamps": {"front_rgb": t, "front_depth": t, "state": t},
                "joint_pos": q[k].tolist(),
                "joint_vel": qd[k].tolist(),
                "action": act[k].tolist(),
                "ee_pose": [*ee[k].tolist(), 1.0, 0.0, 0.0, 0.0],
                "target_pose": [*target[k].tolist(), 1.0, 0.0, 0.0, 0.0],
                "contacts": [{"a": "robot/panda_leftfinger", "b": "target", "force": 3.0}]
                if 0.4 <= s[k] <= 0.8
                else [],
            },
        )
    w.close({"success": True})
    return root
