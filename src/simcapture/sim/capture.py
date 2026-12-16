"""Record scripted pick-and-place episodes in Isaac Sim.

Runs inside Isaac Sim's Python on a machine with an RTX GPU:

    python -m simcapture.sim.capture OUT --scenes s01,s02 --episodes 20 [--start 0]

For each episode the scene is rebuilt from the parameters drawn by
simcapture.randomize, a Franka arm picks the target with Isaac Sim's
pick-and-place controller and puts it on the place mat, and every recorded
frame stores both cameras' RGB, depth and instance segmentation with the joint
state, the commanded action, the end-effector and object poses and the
contacts of that physics step. An episode already on disk is skipped, so a
stopped run carries on where it was.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "width": 640,
        "height": 480,
        "renderer": "RaytracedLighting",
        "anti_aliasing": 0,
    }
)

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.materials import PreviewSurface  # noqa: E402
from isaacsim.core.api.objects import (  # noqa: E402
    DynamicCapsule,
    DynamicCuboid,
    DynamicCylinder,
    FixedCuboid,
    VisualCylinder,
)
from isaacsim.core.prims import SingleRigidPrim  # noqa: E402
from isaacsim.core.utils.rotations import euler_angles_to_quat  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
from isaacsim.robot.manipulators.examples.franka.controllers.pick_place_controller import (  # noqa: E402
    PickPlaceController,
)
from isaacsim.sensors.camera import Camera  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, UsdLux  # noqa: E402

from simcapture import config, randomize  # noqa: E402
from simcapture.episode import Writer  # noqa: E402

YCB = {
    "mustard_bottle": "006_mustard_bottle",
    "soup_can": "005_tomato_soup_can",
    "sugar_box": "004_sugar_box",
    "cracker_box": "003_cracker_box",
}
TABLE_MATERIALS = {
    "oak": ([0.62, 0.45, 0.28], 0.6),
    "walnut": ([0.33, 0.22, 0.14], 0.55),
    "steel": ([0.62, 0.64, 0.66], 0.3),
    "white_laminate": ([0.9, 0.9, 0.88], 0.4),
    "slate": ([0.22, 0.24, 0.27], 0.8),
}
ROBOT = "/World/Franka"


def pose(prim: Any) -> list[float]:
    p, q = prim.get_world_pose()
    return [float(x) for x in (*p, *q)]


def look_at_quat(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World orientation (w, x, y, z) of a camera prim at eye looking at target,
    in Isaac's world convention for Camera.set_world_pose (+x forward, +z up)."""
    f = (target - eye) / np.linalg.norm(target - eye)
    yaw = math.atan2(f[1], f[0])
    pitch = -math.asin(f[2])
    return euler_angles_to_quat(np.array([0.0, pitch, yaw]))


def make_object(world: World, path: str, name: str, o: dict[str, Any], z0: float) -> Any:
    yaw = math.radians(o["yaw_deg"])
    quat = euler_angles_to_quat(np.array([0.0, 0.0, yaw]))
    mat = PreviewSurface(
        prim_path=f"/World/Looks/{name}",
        color=np.array(o["color"]),
        roughness=o["roughness"],
        metallic=o["metallic"],
    )
    s, sc = o["size_m"], np.array(o["scale"])
    if o["kind"] in YCB:
        root = get_assets_root_path()
        add_reference_to_stage(
            f"{root}/Isaac/Props/YCB/Axis_Aligned_Physics/{YCB[o['kind']]}.usd", path
        )
        prim = SingleRigidPrim(
            path, name=name, position=np.array([*o["xy"], z0 + 0.1]), orientation=quat, scale=sc
        )
        world.scene.add(prim)
        return prim
    size = s * sc
    pos = np.array([*o["xy"], z0 + size[2] / 2 + 0.002])
    if o["kind"] == "cube":
        return world.scene.add(
            DynamicCuboid(
                path,
                name=name,
                position=pos,
                orientation=quat,
                scale=size,
                size=1.0,
                mass=0.1,
                visual_material=mat,
            )
        )
    if o["kind"] == "cylinder":
        return world.scene.add(
            DynamicCylinder(
                path,
                name=name,
                position=pos,
                orientation=quat,
                radius=size[0] / 2,
                height=size[2],
                mass=0.1,
                visual_material=mat,
            )
        )
    return world.scene.add(
        DynamicCapsule(
            path,
            name=name,
            position=pos,
            orientation=quat,
            radius=size[0] / 2,
            height=max(size[2] - size[0], 0.01),
            mass=0.1,
            visual_material=mat,
        )
    )


def lights(stage: Any, L: dict[str, Any]) -> None:
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Dome"))
    dome.CreateIntensityAttr(L["dome_intensity"])
    dome.CreateEnableColorTemperatureAttr(True)
    dome.CreateColorTemperatureAttr(L["temperature_k"])
    key = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Key"))
    key.CreateIntensityAttr(L["key_intensity"])
    key.CreateEnableColorTemperatureAttr(True)
    key.CreateColorTemperatureAttr(L["temperature_k"])
    az, el = math.radians(L["key_azimuth_deg"]), math.radians(L["key_elevation_deg"])
    key.AddRotateZYXOp().Set(Gf.Vec3f(0.0, 90.0 - math.degrees(el), math.degrees(az)))


def contact_reports(stage: Any) -> None:
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(f"{ROBOT}/panda_") and prim.HasAPI("PhysicsRigidBodyAPI"):
            api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)


def contacts(physics_dt: float) -> list[dict[str, Any]]:
    headers, data = get_physx_simulation_interface().get_contact_report()
    out: dict[tuple[str, str], float] = {}
    for h in headers:
        a = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
        b = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
        impulse = sum(
            np.linalg.norm(data[i].impulse)
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
        )
        key = (label(a), label(b))
        out[key] = out.get(key, 0.0) + float(impulse) / physics_dt
    return [{"a": a, "b": b, "force": round(f, 3)} for (a, b), f in out.items()]


def label(path: str) -> str:
    if path.startswith(ROBOT):
        return "robot/" + path[len(ROBOT) + 1 :].split("/")[0]
    for key in ("Table", "Target", "Ground"):
        if f"/{key}" in path:
            return key.lower()
    if "/Distractor" in path:
        return "distractor" + path.split("/Distractor")[1].split("/")[0]
    return path


def intrinsics(cam: Camera) -> list[list[float]]:
    return [[float(v) for v in row] for row in cam.get_intrinsics_matrix()]


def extrinsics(cam: Camera) -> list[list[float]]:
    """OpenCV-style cam_from_world (+z forward, +y down)."""
    pos, quat = cam.get_world_pose(camera_axes="ros")
    w, x, y, z = quat
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ np.asarray(pos)
    return T.tolist()


def frame_of(cam: Camera) -> dict[str, Any]:
    f = cam.get_current_frame()
    seg = f["instance_id_segmentation"]
    return {
        "rgb": np.asarray(f["rgba"])[..., :3].astype(np.uint8),
        "depth": np.asarray(f["distance_to_image_plane"], np.float32),
        "seg": np.asarray(seg["data"], np.uint32),
        "info": seg["info"],
        "t": float(f.get("rendering_time", -1.0)),
    }


def seg_labels(info: dict[str, Any]) -> dict[int, str]:
    return {int(k): label(str(v)) for k, v in info["idToLabels"].items()}


def episode(cfg: dict[str, Any], scene: dict[str, Any], index: int, out: Path) -> dict[str, Any]:
    cap = cfg["capture"]
    seed = randomize.episode_seed(cap["dataset_seed"], scene["id"], index)
    params = randomize.sample(cfg, scene, seed)
    root = out / scene["id"] / f"{scene['id']}-{index:03d}"
    if (root / "meta.json").exists():
        return {"skipped": True}
    root.mkdir(parents=True, exist_ok=True)
    omni.usd.get_context().new_stage()
    physics_dt = 1.0 / cap["physics_hz"]
    world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=physics_dt)
    stage = omni.usd.get_context().get_stage()
    world.scene.add_default_ground_plane(z_position=-0.02)
    color, rough = TABLE_MATERIALS[params["table_material"]]
    table_mat = PreviewSurface("/World/Looks/table", color=np.array(color), roughness=rough)
    world.scene.add(
        FixedCuboid(
            "/World/Table",
            name="table",
            position=np.array([0.5, 0.0, -0.01]),
            scale=np.array([1.2, 1.4, 0.02]),
            size=1.0,
            visual_material=table_mat,
        )
    )
    world.scene.add(
        VisualCylinder(
            "/World/PlaceMat",
            name="place",
            radius=0.07,
            height=0.002,
            position=np.array([*params["place_xy"], 0.001]),
            color=np.array([0.1, 0.5, 0.9]),
        )
    )
    lights(stage, params["lighting"])
    franka = world.scene.add(Franka(prim_path=ROBOT, name="franka"))
    target = make_object(world, "/World/Target", "target", params["target"], 0.0)
    distractors = [
        make_object(world, f"/World/Distractor{i}", f"distractor{i}", d, 0.0)
        for i, d in enumerate(params["distractors"])
    ]
    fc = params["front_camera"]
    front = Camera(
        "/World/FrontCamera",
        resolution=(cap["cameras"]["front"]["width"], cap["cameras"]["front"]["height"]),
    )
    wrist = Camera(
        f"{ROBOT}/panda_hand/WristCamera",
        resolution=(cap["cameras"]["wrist"]["width"], cap["cameras"]["wrist"]["height"]),
        translation=np.array([0.06, 0.0, 0.02]),
        orientation=euler_angles_to_quat(np.array([0.0, -math.pi / 2, 0.0])),
    )
    world.reset()
    for cam, focal in ((front, fc["focal_mm"]), (wrist, cap["cameras"]["wrist"]["focal_mm"])):
        cam.initialize()
        cam.set_focal_length(focal / 10.0)
        cam.add_distance_to_image_plane_to_frame()
        cam.add_instance_id_segmentation_to_frame()
    eye = np.array(fc["position"])
    front.set_world_pose(eye, look_at_quat(eye, np.array(fc["look_at"])))
    contact_reports(stage)
    controller = PickPlaceController(
        name="pick_place", gripper=franka.gripper, robot_articulation=franka
    )
    franka.gripper.set_joint_positions(franka.gripper.joint_opened_positions)
    for _ in range(30):  # let objects settle before the first frame
        world.step(render=True)
    props = franka.dof_properties
    robot = {
        "joints": list(franka.dof_names),
        "lower": props["lower"].tolist(),
        "upper": props["upper"].tolist(),
        "max_velocity": props["maxVelocity"].tolist(),
        "usd": "Isaac/Robots/Franka/franka.usd",
    }
    cams = {"front": front, "wrist": wrist}
    meta = {
        "episode_id": root.name,
        "scene": {**scene, "table_top_z": 0.0},
        "randomization": params,
        "sim": {
            "isaac_sim": app.app.get_build_version(),
            "physics_hz": cap["physics_hz"],
            "record_hz": cap["record_hz"],
            "renderer": "RaytracedLighting",
        },
        "robot": robot,
        "cameras": {
            "front": {
                "K": intrinsics(front),
                "width": front.get_resolution()[0],
                "height": front.get_resolution()[1],
                "cam_from_world": extrinsics(front),
            },
            "wrist": {
                "K": intrinsics(wrist),
                "width": wrist.get_resolution()[0],
                "height": wrist.get_resolution()[1],
                "mounted_on": "panda_hand",
            },
        },
    }
    writer = Writer(root, meta)
    every = cap["physics_hz"] // cap["record_hz"]
    steps = int(cap["max_seconds"] * cap["physics_hz"])
    held = franka.get_joint_positions().copy()
    t0 = world.current_time
    seg_names: dict[int, str] = {}
    k = 0
    started = time.time()
    for step in range(steps):
        record = step % every == 0
        world.step(render=record)
        q = franka.get_joint_positions()
        tp = pose(target)
        action = controller.forward(
            picking_position=np.array(tp[:3]),
            placing_position=np.array([*params["place_xy"], tp[2]]),
            current_joint_positions=q,
            end_effector_offset=np.array([0.0, 0.005, 0.0]),
        )
        cmd = np.array(
            [
                held[i] if v is None or np.isnan(v) else v
                for i, v in enumerate(action.joint_positions)
            ],
            dtype=np.float64,
        )
        held = cmd
        if record:
            t = round(world.current_time - t0, 6)
            imgs, stamps = {}, {"state": t}
            for name, cam in cams.items():
                f = frame_of(cam)
                imgs[name] = f
                seg_names.update(seg_labels(f["info"]))
                stamps[f"{name}_rgb"] = stamps[f"{name}_depth"] = round(f["t"] - t0, 6)
            row = {
                "t": t,
                "stamps": stamps,
                "joint_pos": q.tolist(),
                "joint_vel": franka.get_joint_velocities().tolist(),
                "action": cmd.tolist(),
                "ee_pose": pose(franka.end_effector),
                "target_pose": tp,
                "distractor_poses": [pose(d) for d in distractors],
                "wrist_cam_from_world": extrinsics(wrist),
                "phase": int(controller.get_current_event()),
                "contacts": contacts(physics_dt),
            }
            writer.frame(k, imgs, row)
            k += 1
        franka.apply_action(action)
        if controller.is_done() and record:
            break
    writer.meta["segmentation"] = {
        "labels": {str(i): n for i, n in sorted(seg_names.items())},
        "robot_ids": sorted(i for i, n in seg_names.items() if n.startswith("robot/")),
    }
    writer.close(
        {
            "controller_done": bool(controller.is_done()),
            "frames": k,
            "wall_s": round(time.time() - started, 2),
        }
    )
    world.clear_instance()
    return {"frames": k, "done": bool(controller.is_done())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = config.load()
    scenes = [s for s in cfg["scenes"] if not a.scenes or s["id"] in a.scenes.split(",")]
    n = a.episodes or cfg["capture"]["episodes_per_scene"]
    log = a.out / "capture-log.jsonl"
    a.out.mkdir(parents=True, exist_ok=True)
    for i in range(a.start, a.start + n):
        for s in scenes:
            t = time.time()
            try:
                r = episode(cfg, s, i, a.out)
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {e}"}
            r.update(scene=s["id"], index=i, wall_s=round(time.time() - t, 2))
            with log.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
