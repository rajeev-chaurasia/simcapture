"""Checks run on every recorded episode. Each returns a list of problems; an
empty list means the episode passes. The checks only read the episode folder,
so they run the same on the GPU machine, on a laptop and in CI.

- files: every frame has every image, and counts match the step table
- timing: frames are evenly spaced, and every sensor stamp equals the frame time
- trajectory: joints within limits, finite, and without velocity spikes
- task: the target was lifted and ended in the place zone
- collisions: the arm never touched the table or a distractor
- actions: the joints move the way the action at step t points
- alignment: the end effector, projected into each camera, lands on the robot in the
  segmentation at its depth or behind a nearer part of the robot; and the
  images were taken at the same instant as the state (see image_sync)
"""

from __future__ import annotations

import numpy as np

from simcapture.episode import KINDS, Episode, project

DT_TOL = 1e-4
LIMIT_MARGIN = 1e-3
LIFT_M = 0.03
PLACE_TOL_M = 0.06
CONTACT_N = 1.0
ROBOT_HIT_N = 5.0
PIXEL_RADIUS = 6
DEPTH_TOL_M = 0.10
MIN_ON_ROBOT = 0.8
SYNC_MOVE_M = 0.01
SYNC_TOL_M = 0.015
ACTION_COS = 0.3


def files(ep: Episode) -> list[str]:
    n = ep.table.num_rows
    out = []
    if n != ep.meta["n_frames"]:
        out.append(f"step table has {n} rows, meta says {ep.meta['n_frames']}")
    if ep.col("frame").tolist() != list(range(n)):
        out.append("frame indices are not 0..n-1")
    for cam in ep.meta["cameras"]:
        for kind in KINDS:
            have = len(list((ep.root / cam / kind).iterdir()))
            if have != n:
                out.append(f"{cam}/{kind} has {have} images for {n} frames")
    return out


def timing(ep: Episode) -> list[str]:
    t = ep.col("t")
    dt = 1.0 / ep.meta["sim"]["record_hz"]
    out = []
    gaps = np.diff(t)
    if len(gaps) and np.max(np.abs(gaps - dt)) > DT_TOL:
        out.append(
            f"frame spacing varies: {float(np.min(gaps)):.4f} to"
            f" {float(np.max(gaps)):.4f} s, want {dt:.4f}"
        )
    for r in ep.rows():
        late = {s: v for s, v in r["stamps"].items() if abs(v - r["t"]) > DT_TOL}
        if late:
            out.append(f"frame {r['frame']}: sensor stamps differ from frame time: {sorted(late)}")
            break
    return out


def trajectory(ep: Episode) -> list[str]:
    q, qd = ep.col("joint_pos"), ep.col("joint_vel")
    robot = ep.meta["robot"]
    lo, hi = np.array(robot["lower"]), np.array(robot["upper"])
    vmax = np.array(robot["max_velocity"])
    out = []
    if not (np.isfinite(q).all() and np.isfinite(qd).all()):
        out.append("non-finite joint values")
        return out
    bad = np.argwhere((q < lo - LIMIT_MARGIN) | (q > hi + LIMIT_MARGIN))
    if len(bad):
        f, j = bad[0]
        out.append(f"frame {f}: joint {robot['joints'][j]} at {q[f, j]:.3f} outside its limits")
    fast = np.argwhere(np.abs(qd) > vmax * 1.05)
    if len(fast):
        f, j = fast[0]
        out.append(
            f"frame {f}: joint {robot['joints'][j]} moving {qd[f, j]:.2f} rad/s, over its limit"
        )
    return out


def task(ep: Episode) -> list[str]:
    p = ep.col("target_pose")[:, :3]
    table_z = ep.meta["scene"]["table_top_z"]
    place = np.array(ep.meta["randomization"]["place_xy"])
    out = []
    if float(np.max(p[:, 2])) - p[0, 2] < LIFT_M:
        out.append("the target was never lifted")
    miss = float(np.linalg.norm(p[-1, :2] - place))
    if miss > PLACE_TOL_M:
        out.append(f"the target ended {miss:.3f} m from the place zone")
    if p[-1, 2] < table_z - 0.02:
        out.append("the target fell below the table")
    return out


def collisions(ep: Episode) -> list[str]:
    out = []
    for r in ep.rows():
        for c in r["contacts"]:
            if c["force"] < CONTACT_N:
                continue
            arm = (
                c["a"]
                if c["a"].startswith("robot/")
                else c["b"]
                if c["b"].startswith("robot/")
                else None
            )
            other = c["b"] if arm == c["a"] else c["a"]
            if arm is None:
                continue
            finger = "finger" in arm or "hand" in arm
            if other.startswith("table") and (not finger or c["force"] > ROBOT_HIT_N):
                out.append(f"frame {r['frame']}: {arm} hit the table ({c['force']:.1f} N)")
            elif other.startswith("distractor"):
                out.append(f"frame {r['frame']}: {arm} hit {other} ({c['force']:.1f} N)")
            if out:
                return out
    return out


def actions(ep: Episode) -> list[str]:
    out = []
    q, a = ep.col("joint_pos"), ep.col("action")
    arm = slice(0, 7)
    if len(q) > 3:
        # The command at t leads the state, so on average the joints move
        # towards it next (gripping and settling add motion no command asked
        # for). Actions taken from earlier steps point back along the path.
        lead = a[:-1, arm] - q[:-1, arm]
        step = q[1:, arm] - q[:-1, arm]
        moving = np.abs(step).sum(axis=1) > 1e-3
        cos = (lead * step).sum(axis=1) / (
            np.linalg.norm(lead, axis=1) * np.linalg.norm(step, axis=1) + 1e-12
        )
        if moving.sum() >= 5 and float(np.mean(cos[moving])) < ACTION_COS:
            out.append(
                f"joint states do not move the way the actions point (mean cosine"
                f" {float(np.mean(cos[moving])):.2f})"
            )
    return out


def alignment(ep: Episode) -> list[str]:
    out = []
    ee = ep.col("ee_pose")[:, :3]
    robot_ids = set(ep.meta["segmentation"]["robot_ids"])
    for cam, info in ep.meta["cameras"].items():
        hits = total = 0
        for k in range(0, ep.table.num_rows, max(1, ep.table.num_rows // 12)):
            ext = (
                info["cam_from_world"]
                if "cam_from_world" in info
                else ep.rows()[k][f"{cam}_cam_from_world"]
            )
            u, v, z = project(info["K"], ext, ee[k])
            if z <= 0 or not (0 <= u < info["width"] and 0 <= v < info["height"]):
                continue
            total += 1
            seg, depth = ep.seg(cam, k), ep.depth(cam, k)
            y0, y1 = max(0, int(v) - PIXEL_RADIUS), int(v) + PIXEL_RADIUS + 1
            x0, x1 = max(0, int(u) - PIXEL_RADIUS), int(u) + PIXEL_RADIUS + 1
            patch_ids, patch_d = seg[y0:y1, x0:x1], depth[y0:y1, x0:x1]
            on = np.isin(patch_ids, list(robot_ids))
            # Robot at the point's depth, or another part of the robot in front of it.
            if on.any() and np.min(patch_d[on] - z) < DEPTH_TOL_M:
                hits += 1
        if total >= 4 and hits / total < MIN_ON_ROBOT:
            out.append(f"{cam}: the end effector lands on the robot in {hits} of {total} frames")
    return out + image_sync(ep)


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def image_sync(ep: Episode) -> list[str]:
    """Back-project the end-effector link's pixels with their depth and express
    them in that link's own frame, using the recorded pose. When images and
    state come from the same instant those points stay put while the arm
    moves; an offset of a frame makes them swing by the distance the arm
    travels in a frame. Pairing each image with the pose one frame earlier or
    later must not hold the points stiller than pairing it with its own."""
    link = "robot/" + ep.meta["robot"]["ee_link"]
    ids = [int(i) for i, n in ep.meta["segmentation"]["labels"].items() if n == link]
    pose = ep.col("ee_pose")
    n = len(pose)
    moving = [
        k for k in range(1, n - 1) if np.linalg.norm(pose[k, :3] - pose[k - 1, :3]) >= SYNC_MOVE_M
    ]
    out = []
    for cam, info in ep.meta["cameras"].items():
        if "cam_from_world" not in info:
            continue  # a camera on the hand moves with the link it would measure
        K = np.asarray(info["K"])
        world_from_cam = np.linalg.inv(np.asarray(info["cam_from_world"]))
        local: dict[int, list[np.ndarray]] = {-1: [], 0: [], 1: []}
        for k in moving:
            depth = ep.depth(cam, k)
            ys, xs = np.nonzero(np.isin(ep.seg(cam, k), ids) & (depth > 0))
            if len(xs) < 20:
                continue
            z = depth[ys, xs]
            pts = np.stack(
                [(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)]
            )
            pw = (world_from_cam @ pts)[:3].T
            for lag in local:
                p = pose[k - lag]
                local[lag].append(((pw - p[:3]) @ rotation(p[3:7])).mean(axis=0))
        if len(local[0]) < 5:
            continue
        spread = {
            lag: float(np.median(np.linalg.norm(c - np.median(c, axis=0), axis=1)))
            for lag, c in ((lag, np.array(v)) for lag, v in local.items())
        }
        off = min(spread[-1], spread[1])
        if spread[0] > SYNC_TOL_M or spread[0] > off:
            out.append(
                f"{cam}: images and state are out of step (the end effector link moves"
                f" {spread[0] * 1000:.0f} mm in its own frame, {off * 1000:.0f} mm when"
                " paired a frame off)"
            )
    return out


CHECKS = {
    "files": files,
    "timing": timing,
    "trajectory": trajectory,
    "task": task,
    "collisions": collisions,
    "actions": actions,
    "alignment": alignment,
}
# The checks that read only the step table and meta.json, not the images.
STEP_CHECKS = ("timing", "trajectory", "task", "collisions", "actions")


def run(ep: Episode) -> dict[str, list[str]]:
    out = {}
    for k, fn in CHECKS.items():
        try:
            out[k] = fn(ep)
        except Exception as e:  # a malformed episode is a failure, not a crash
            out[k] = [f"could not check: {type(e).__name__}: {e}"]
    return out


def passed(result: dict[str, list[str]]) -> bool:
    return not any(result.values())
