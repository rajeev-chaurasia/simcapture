"""Record scripted pick-and-place episodes in Isaac Sim.

Runs inside Isaac Sim's Python on a machine with an RTX GPU:

    python -m simcapture.sim.capture OUT --scenes s01,s02 --episodes 20 [--start 0]

For each episode the scene is rebuilt from the parameters drawn by
simcapture.randomize, a Franka arm follows a scripted pick-and-place
sequence (RMPflow motion toward each waypoint, moving on once the gripper is
there) and puts the target on the place mat, and every recorded
frame stores both cameras' RGB, depth and instance segmentation with the joint
state, the commanded action, the end-effector and object poses and the
contacts of that physics step. An episode already on disk is skipped, so a
stopped run carries on where it was.
"""

from __future__ import annotations

import argparse
import importlib.metadata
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
from isaacsim.core.api.materials import PhysicsMaterial, PreviewSurface  # noqa: E402
from isaacsim.core.api.objects import (  # noqa: E402
    DynamicCapsule,
    DynamicCuboid,
    DynamicCylinder,
    FixedCuboid,
    VisualCuboid,
    VisualCylinder,
)
from isaacsim.core.prims import SingleRigidPrim  # noqa: E402
from isaacsim.core.utils.rotations import euler_angles_to_quat  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.robot.manipulators.examples.franka import Franka  # noqa: E402
from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import (  # noqa: E402
    RMPFlowController,
)
from isaacsim.sensors.camera import Camera  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

from simcapture import config, randomize  # noqa: E402
from simcapture.episode import Writer  # noqa: E402

# Asset and the (roll, pitch) in degrees it is stood in: the assets lie flat,
# so the bottle and the can are stood upright and the sugar box on its edge.
YCB = {
    "mustard_bottle": ("006_mustard_bottle", (90.0, 0.0)),
    "soup_can": ("005_tomato_soup_can", (90.0, 0.0)),
    "sugar_box": ("004_sugar_box", (0.0, 90.0)),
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


def usd_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> Gf.Quatd:
    """Orientation of a USD camera (looking down its -z, +y up) at eye facing target."""
    f = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    R = np.stack([x, y, -f], axis=1)  # columns: camera axes in the parent frame
    m = Gf.Matrix3d(*R.T.flatten().tolist())
    return m.ExtractRotation().GetQuat()


def wxyz(q: Gf.Quatd) -> np.ndarray:
    return np.array([q.GetReal(), *q.GetImaginary()])


def place_camera(
    cam: Camera,
    eye: list[float],
    target: list[float],
    up: list[float],
    focal_mm: float,
) -> None:
    """Pose a camera through Isaac's own API: the renderer reads that, while raw
    USD transform edits leave the rendered view where it was."""
    q = wxyz(usd_look_at(np.array(eye), np.array(target), np.array(up)))
    cam.set_world_pose(position=np.array(eye), orientation=q, camera_axes="usd")
    cam.prim.GetAttribute("focalLength").Set(float(focal_mm))


# In the hand's frame: beside the fingers, looking along the approach axis (+z)
# at the point between the fingertips.
WRIST_EYE, WRIST_AT, WRIST_UP = np.array([0.07, 0.0, 0.02]), np.array([0.0, 0.0, 0.14]), [1, 0, 0]


# Rubber pads on card, tin and plastic; the objects and the finger pads share it.
GRIP_FRICTION = 1.0


def bind_friction(stage: Any, paths: list[str]) -> None:
    mat = PhysicsMaterial(
        "/World/Physics/Objects",
        static_friction=GRIP_FRICTION,
        dynamic_friction=GRIP_FRICTION,
        restitution=0.0,
    )
    for path in paths:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(
            UsdShade.Material(mat.prim), UsdShade.Tokens.strongerThanDescendants, "physics"
        )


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
        asset, (roll, pitch) = YCB[o["kind"]]
        root = get_assets_root_path()
        add_reference_to_stage(f"{root}/Isaac/Props/YCB/Axis_Aligned_Physics/{asset}.usd", path)
        stand = euler_angles_to_quat(np.radians([roll, pitch, 0.0]))
        prim = SingleRigidPrim(
            path,
            name=name,
            position=np.array([*o["xy"], z0 + 0.3]),
            orientation=quat_mul(quat, stand),
            scale=sc,
        )
        # Lower it until its bottom sits 2 mm above the table.
        cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
        bottom = cache.ComputeWorldBound(prim.prim).ComputeAlignedRange().GetMin()[2]
        prim.set_world_pose(position=np.array([*o["xy"], z0 + 0.3 - (bottom - z0) + 0.002]))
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
        "rgb": np.asarray(f["rgb"])[..., :3].astype(np.uint8),
        "depth": np.asarray(f["distance_to_image_plane"], np.float32),
        "seg": np.asarray(seg["data"], np.uint32),
        "info": seg["info"],
    }


def seg_labels(info: dict[str, Any]) -> dict[int, str]:
    return {int(k): label(str(v)) for k, v in info["idToLabels"].items()}


def command(held: np.ndarray, action: Any) -> np.ndarray:
    """The full joint-position target after this action: the controller may set
    only some joints (the arm, or the gripper), and the rest keep their target."""
    out = held.copy()
    pos = action.joint_positions
    if pos is None:
        return out
    idx = action.joint_indices if action.joint_indices is not None else range(len(pos))
    for i, v in zip(idx, pos, strict=False):
        if v is not None and not np.isnan(v):
            out[int(i)] = float(v)
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def grasp_yaw(narrow_yaw: float, kind: str, azimuth: float) -> float:
    """Gripper yaw that closes the fingers across the object's narrow side.

    Pointing down, RMPflow's gripper frame closes the fingers along world y
    rotated by the yaw, so the yaw is the narrow axis's heading minus 90
    degrees. The last wrist joint sits near pi/4 + azimuth - yaw, so its
    middle (0) is at yaw = azimuth + pi/4. The gripper is symmetric under a
    half turn (a cube under a quarter turn), so the yaw is folded to within
    90 degrees (45 for a cube) of that.
    """
    psi = narrow_yaw - math.pi / 2
    fold = math.pi / 2 if kind == "cube" else math.pi
    centre = azimuth + math.pi / 4
    return centre + (psi - centre + fold / 2) % fold - fold / 2


def rotation(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def footprint(stage: Any, obj: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """World box and narrow-side heading of an object where it came to rest.
    Its local box is posed with the physics pose, since physics does not write
    settled poses back to the USD transforms the bounding-box cache reads. The
    local box leaves out the prim's own transform, so its scale is put back
    from that transform (the sampled scale is already in a primitive's size)."""
    prim = stage.GetPrimAtPath(obj.prim_path)
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    scale = np.array(Gf.Transform(UsdGeom.Xformable(prim).GetLocalTransformation()).GetScale())
    lo, hi = np.array(box.GetMin()) * scale, np.array(box.GetMax()) * scale
    pos, quat = obj.get_world_pose()
    R = rotation(quat)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    world = pos + corners @ R.T
    size = hi - lo
    up = int(np.argmax(np.abs(R[2])))
    narrow = min((a for a in range(3) if a != up), key=lambda a: size[a])
    return (
        world.min(axis=0),
        world.max(axis=0),
        math.atan2(R[1, narrow], R[0, narrow]),
    )


class Script:
    """Scripted pick and place: each waypoint is held until the gripper is
    near it (5 mm above the object, 8 mm where it grips or sets down, 2 cm in
    free space) and the arm has slowed down, or until its time runs out (the validators then report
    the failed grasp)."""

    SLOW, TIMEOUT_S = 0.1, 4.0
    # Obstacles steer every move except going down to the target, gripping
    # and lifting it: there, their pull on the arm's links kept the gripper
    # from reaching the target.
    AVOID_IN = ("approach", "carry", "lower", "release", "retreat")
    FINGER_STEP = 0.0012  # m per physics step, under the finger speed limit
    DWELL_STEPS = 30
    OPEN = 0.04

    def __init__(
        self,
        franka: Any,
        physics_dt: float,
        grasp: np.ndarray,
        place: np.ndarray,
        yaw: float,
        closed: float,
        grip_n: float,
    ) -> None:
        self.franka = franka
        self.rmp = RMPFlowController(name="rmp", robot_articulation=franka, physics_dt=physics_dt)
        down = quat_mul(
            euler_angles_to_quat(np.array([0.0, 0.0, yaw])),
            euler_angles_to_quat(np.array([0.0, math.pi, 0.0])),
        )
        up = np.array([0.0, 0.0, 0.15])
        lift = np.array([0.0, 0.0, 0.25 - grasp[2]])
        free, fine, above = 0.02, 0.008, 0.005
        self.plan: list[tuple[str, np.ndarray | None, float, float]] = [
            ("approach", grasp + up, self.OPEN, above),
            ("descend", grasp, self.OPEN, fine),
            ("close", None, closed, 0),
            ("lift", grasp + lift, closed, free),
            ("carry", np.array([place[0], place[1], 0.25]), closed, free),
            ("lower", place, closed, fine),
            ("release", None, self.OPEN, 0),
            ("retreat", place + up, self.OPEN, free),
        ]
        self.down = down
        self.yaw = yaw
        self.grip_n = grip_n
        self.obstacles = 0
        self.boxes: list[Any] = []
        self.avoiding = True  # obstacles start enabled when added
        self.phase = 0
        self.ticks = 0
        self.goal = self.plan[0][1]
        self.finger = self.OPEN
        self.dt = physics_dt

    def describe(self) -> dict[str, Any]:
        return {
            "waypoints": [
                {
                    "name": n,
                    "goal": None if g is None else [round(float(v), 4) for v in g],
                    "fingers": round(f, 4),
                    "reach_m": r,
                }
                for n, g, f, r in self.plan
            ],
            "yaw_deg": round(math.degrees(self.yaw), 2),
            "grip_force_n": round(self.grip_n, 2),
            "obstacles": self.obstacles,
        }

    def toggle_obstacles(self) -> None:
        on = not self.done() and self.plan[self.phase][0] in self.AVOID_IN
        if on == self.avoiding:
            return  # Lula refuses to enable an enabled obstacle, or the reverse
        self.avoiding = on
        for box in self.boxes:
            if on:
                self.rmp.rmp_flow.enable_obstacle(box)
            else:
                self.rmp.rmp_flow.disable_obstacle(box)
        self.rmp.rmp_flow.update_world()

    def done(self) -> bool:
        return self.phase >= len(self.plan)

    def gripper_pos(self, q: np.ndarray) -> np.ndarray:
        pos, _ = self.rmp.rmp_flow.get_end_effector_pose(q[:7])
        return np.asarray(pos)

    def step(self, q: np.ndarray, qd: np.ndarray) -> tuple[Any, float]:
        if self.done():  # hold the last pose
            _, goal, finger, reach = None, None, self.finger, 0.0
        else:
            _, goal, finger, reach = self.plan[self.phase]
        if goal is not None:
            self.goal = goal
        self.ticks += 1
        arm = self.rmp.forward(
            target_end_effector_position=self.goal, target_end_effector_orientation=self.down
        )
        self.finger += float(np.clip(finger - self.finger, -self.FINGER_STEP, self.FINGER_STEP))
        if goal is None:
            # Grip and release: the finger drives trail the command, so wait half a
            # second after it is reached and until the fingers have stopped.
            ramp = (
                abs(self.plan[self.phase - 1][2] - finger) / self.FINGER_STEP if self.phase else 0
            )
            settled = self.ticks > ramp + self.DWELL_STEPS
            arrived = settled and float(np.abs(qd[7:]).max()) < 0.005
        else:
            near = np.linalg.norm(self.gripper_pos(q) - goal) < reach
            arrived = near and float(np.abs(qd[:7]).max()) < self.SLOW
        if not self.done() and (arrived or self.ticks * self.dt > self.TIMEOUT_S):
            self.phase += 1
            self.toggle_obstacles()
            self.ticks = 0
        return arm, self.finger


OBSTACLE_MARGIN_M = 0.015


def avoid(stage: Any, script: Script, distractors: list[Any]) -> None:
    """Give RMPflow each distractor as a box padded by 1.5 cm, so the arm
    steers around the clutter instead of moving straight through it. The boxes are
    invisible: they exist only for the planner."""
    for i, d in enumerate(distractors):
        lo, hi, _ = footprint(stage, d)
        box = VisualCuboid(
            f"/World/Obstacles/Box{i}",
            position=(lo + hi) / 2,
            scale=hi - lo + 2 * OBSTACLE_MARGIN_M,
            size=1.0,
            visible=False,
        )
        script.rmp.rmp_flow.add_obstacle(box)
        script.boxes.append(box)
    script.obstacles = len(distractors)
    script.toggle_obstacles()


def make_script(
    stage: Any, franka: Any, target: Any, physics_dt: float, params: dict[str, Any]
) -> Script:
    """Waypoints from where the target came to rest: grip at half its height
    (at least 2 cm up so the fingertips clear the table, at most 6 cm), or
    higher on a tall object so the palm, 4.2 cm above the fingertips, stays
    clear of its top; then set it down on the mat 1 cm above where it was picked."""
    lo, hi, narrow_yaw = footprint(stage, target)
    height = float(hi[2] - lo[2])
    lift = max(min(height / 2, 0.06), height - 0.03, 0.02)
    centre = (lo + hi) / 2
    grasp = np.array([centre[0], centre[1], lo[2] + lift])
    place = np.array([*params["place_xy"], lift + 0.01])
    # Grip with twice the force friction needs to hold the object's weight:
    # the finger drive is capped at that force and told to close all the way.
    # About half the drive force reaches each pad (measured from the contact
    # reports), hence 2 m g / mu. A fixed strong grip makes the contact solver
    # fight the drive on light objects and the arm thrash.
    force = 2 * float(target.get_mass()) * 9.81 / GRIP_FRICTION
    franka.get_articulation_controller().set_max_efforts(
        np.array([force]), joint_indices=np.array([franka.dof_names.index("panda_finger_joint1")])
    )
    azimuth = math.atan2(grasp[1], grasp[0])
    yaw = grasp_yaw(narrow_yaw, params["target"]["kind"], azimuth)
    return Script(franka, physics_dt, grasp, place, yaw, 0.0, force)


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
    bind_friction(
        stage,
        [
            target.prim_path,
            *(d.prim_path for d in distractors),
            f"{ROBOT}/panda_leftfinger",
            f"{ROBOT}/panda_rightfinger",
        ],
    )
    fc = params["front_camera"]
    front = Camera(
        "/World/FrontCamera",
        resolution=(cap["cameras"]["front"]["width"], cap["cameras"]["front"]["height"]),
    )
    wrist = Camera(
        f"{ROBOT}/panda_hand/WristCamera",
        resolution=(cap["cameras"]["wrist"]["width"], cap["cameras"]["wrist"]["height"]),
    )
    # Contact reporting must be on the links before the simulation starts; changing
    # physics settings afterwards stops the arm's poses reaching the renderer.
    contact_reports(stage)
    world.reset()
    for cam in (front, wrist):
        cam.initialize()
        # The default near plane is 1 m, which hides everything the wrist camera sees.
        cam.set_clipping_range(0.01, 50.0)
        cam.add_distance_to_image_plane_to_frame()
        cam.add_instance_id_segmentation_to_frame()
    place_camera(front, fc["position"], fc["look_at"], [0, 0, 1], fc["focal_mm"])
    wrist.set_local_pose(
        translation=WRIST_EYE,
        orientation=wxyz(usd_look_at(WRIST_EYE, WRIST_AT, np.array(WRIST_UP))),
        camera_axes="usd",
    )
    wrist.prim.GetAttribute("focalLength").Set(float(cap["cameras"]["wrist"]["focal_mm"]))
    franka.gripper.set_joint_positions(franka.gripper.joint_opened_positions)
    for _ in range(30):  # let objects settle before the first frame
        world.step(render=True)
    script = make_script(stage, franka, target, physics_dt, params)
    avoid(stage, script, distractors)
    props = franka.dof_properties
    robot = {
        "joints": list(franka.dof_names),
        "lower": props["lower"].tolist(),
        "upper": props["upper"].tolist(),
        "max_velocity": props["maxVelocity"].tolist(),
        "usd": "Isaac/Robots/Franka/franka.usd",
        "ee_link": "panda_rightfinger",
    }
    cams = {"front": front, "wrist": wrist}
    meta = {
        "episode_id": root.name,
        "scene": {**scene, "table_top_z": 0.0},
        "randomization": params,
        "script": script.describe(),
        "sim": {
            "isaac_sim": importlib.metadata.version("isaacsim"),
            "kit": app.app.get_build_version(),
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
                "offset_in_hand_m": WRIST_EYE.tolist(),
            },
        },
    }
    writer = Writer(root, meta)
    every = cap["physics_hz"] // cap["record_hz"]
    steps = int(cap["max_seconds"] * cap["physics_hz"])
    held = franka.get_joint_positions().copy()
    fingers = [franka.dof_names.index(n) for n in ("panda_finger_joint1", "panda_finger_joint2")]
    t0 = world.current_time
    seg_names: dict[int, str] = {}
    k = 0
    started = time.time()
    # The renderer draws the scene as it stood at the previous render (measured:
    # the arm's links sit still in their own frame only with this pairing, and
    # extra renders or transform syncs do not change it), so the images taken
    # at one record step complete the frame recorded at the step before, and
    # the run goes one interval past the end to collect the last frame's images.
    pending: dict[str, Any] | None = None
    for step in range(steps + every):
        q, qd = franka.get_joint_positions(), franka.get_joint_velocities()
        tp = pose(target)
        record = step % every == 0
        if record:
            world.render()
            if pending is not None:
                imgs, stamps = {}, {"state": pending["t"]}
                for name, cam in cams.items():
                    f = frame_of(cam)
                    imgs[name] = f
                    seg_names.update(seg_labels(f["info"]))
                    stamps[f"{name}_rgb"] = stamps[f"{name}_depth"] = pending["t"]
                pending["stamps"] = stamps
                writer.frame(k, imgs, pending)
                k += 1
                pending = None
            if script.done() or step >= steps:
                break
        # Observe, then act: a frame holds the state and the command computed from it.
        phase = script.phase
        arm, finger = script.step(q, qd)
        held = command(held, arm)
        held[fingers] = finger
        if record:
            pending = {
                "t": round(world.current_time - t0, 6),
                "joint_pos": q.tolist(),
                "joint_vel": qd.tolist(),
                "action": held.tolist(),
                "ee_pose": pose(franka.end_effector),
                "target_pose": tp,
                "distractor_poses": [pose(d) for d in distractors],
                "wrist_cam_from_world": extrinsics(wrist),
                "phase": phase,
                "contacts": contacts(physics_dt),
            }
        franka.apply_action(arm)
        franka.apply_action(
            ArticulationAction(
                joint_positions=np.array([finger, finger]), joint_indices=np.array(fingers)
            )
        )
        world.step(render=False)
    writer.meta["segmentation"] = {
        "labels": {str(i): n for i, n in sorted(seg_names.items())},
        "robot_ids": sorted(i for i, n in seg_names.items() if n.startswith("robot/")),
    }
    writer.close(
        {
            "script_done": script.done(),
            "phases": [p[0] for p in script.plan],
            "frames": k,
            "wall_s": round(time.time() - started, 2),
        }
    )
    world.clear_instance()
    return {"frames": k, "done": script.done()}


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
