# SimCapture

Records pick-and-place demonstrations of a Franka arm in NVIDIA Isaac Sim and
packages them as a dataset for robot learning. Every frame holds synchronized
RGB, depth and instance segmentation from a fixed camera and a wrist camera,
together with the joint states, the commanded action, the end-effector and
object poses, and the contacts. Each episode is checked before it enters the
dataset, and a viewer shows the episodes with their checks.

![The dataset](docs/screenshots/dataset.png)

| An episode with both cameras, its checks and its parameters | Every episode and its verdict |
|---|---|
| ![Episode](docs/screenshots/episode.png) | ![Episodes](docs/screenshots/episodes.png) |

| Depth | Instance segmentation |
|---|---|
| ![Depth](docs/screenshots/depth.png) | ![Segmentation](docs/screenshots/segmentation.png) |

## How it works

```mermaid
flowchart TB
    subgraph setup["Configuration"]
        direction LR
        cfg["scenes.yaml<br/>12 scene configurations,<br/>randomization ranges"] --> seed["Seeded sampler<br/>one seed per episode"]
    end

    subgraph gpu["Isaac Sim on an L4 machine"]
        direction LR
        scene["Scene build<br/>OpenUSD lights, table,<br/>objects, cameras"] --> script["Scripted demonstration<br/>RMPflow waypoints,<br/>mass-based grip"]
        script --> rec["Recorder<br/>RGB, depth, segmentation,<br/>state, action, contacts"]
    end

    subgraph data["Episode folders"]
        direction LR
        ep[("meta.json<br/>steps.parquet<br/>images")]
    end

    subgraph qa["Checks and packaging"]
        direction LR
        checks["Seven checks<br/>per episode"] --> pkg["Package<br/>episodes, boxes, splits"]
        faults["Fault injection<br/>10 known faults"] --> checks
    end

    subgraph out["Results"]
        direction LR
        viewer["Viewer<br/>FastAPI and React"]
        evidence[("evidence/<br/>summaries, checksums")]
    end

    seed --> scene
    rec --> ep
    ep --> checks
    pkg --> viewer
    pkg --> evidence

    classDef cfgc fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef simc fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef datc fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef qac fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef outc fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    class cfg,seed cfgc
    class scene,script,rec simc
    class ep datc
    class checks,pkg,faults qac
    class viewer,evidence outc
    style setup fill:#eff6ff,stroke:#93c5fd,color:#1e3a8a
    style gpu fill:#f0fdf4,stroke:#86efac,color:#14532d
    style data fill:#fffbeb,stroke:#fcd34d,color:#78350f
    style qa fill:#fef2f2,stroke:#fca5a5,color:#7f1d1d
    style out fill:#f5f3ff,stroke:#c4b5fd,color:#4c1d95
```

- **Scenes.** `config/scenes.yaml` defines 12 scene configurations: four object
  families (cubes, cylinders, mixed primitives, and primitives among scanned
  household objects from the YCB set) times three layouts, each with its own
  pick region, place mat position and number of distractors.
- **Randomization.** Every episode's parameters come from a seed derived from
  the dataset seed, the scene and the episode index, so any episode can be
  rebuilt exactly: dome and key light intensity, direction and colour
  temperature; front camera position, aim and focal length; object kind, size,
  scale, yaw, colour, roughness and metallic; table material; and distractor
  placement. The parameters are stored in each episode's `meta.json`.
- **Demonstrations.** A scripted sequence drives the arm through approach,
  descend, grip, lift, carry, lower, release and retreat. RMPflow moves the
  gripper toward each waypoint, and the script moves on only once the gripper
  is there and the arm has slowed down. The grasp yaw closes the fingers across
  the object's narrow side, and the grip force is set from the object's mass.
- **Recording.** Physics runs at 60 Hz and frames are recorded at 10 Hz.
  Isaac Sim's renderer draws the scene as it stood at the previous render, so
  each frame's images are paired with the state recorded one step earlier; a
  check confirms the pairing on every episode. An episode is a folder with
  `meta.json` (parameters, camera intrinsics and extrinsics, robot limits,
  segmentation labels), `steps.parquet` (one row per frame) and the images.
  Runs resume where they stopped.
- **Checks.** Every episode is validated before packaging:
  - *Files*: every frame has all six images.
  - *Timing*: frames are evenly spaced and every sensor stamp matches.
  - *Trajectory*: joints stay finite, within their limits and under their speed limits.
  - *Task*: the target was lifted and ended on the mat.
  - *Collisions*: the arm never hit the table or a distractor.
  - *Actions*: the joints move the way the recorded actions point; actions
    taken from earlier steps point the other way.
  - *Alignment*: the end effector projected into each camera lands on the
    robot in the segmentation at the right depth, and the end-effector link's
    pixels, back-projected with depth into the link's own frame, stay put as
    the arm moves. Pairing images with the wrong step makes them swing.
- **Fault injection.** Ten known faults are written into copies of real
  episodes, such as a dropped image, a late stamp, a joint over its limit,
  actions shifted by three steps, images one frame stale, or a moved camera.
  The check meant for each must flag it.
- **Packaging.** `simcapture.package` validates all episodes in parallel and
  writes `episodes.parquet` (scene, seed, frames, every check's verdict, and a
  train, validation or test split by seed), `boxes.parquet` (2D boxes for each
  object in each frame from the segmentation) and `dataset.json`.
- **Viewer.** A FastAPI service and a React, TypeScript and Tailwind app in
  `web/` show the dataset, every episode with a frame scrubber over both
  cameras and their depth and segmentation, joint and object-height plots,
  its checks, and its randomized parameters.
- **Compute.** Episodes were recorded on one on-demand NVIDIA L4 machine on
  Google Cloud, created with Terraform from `deploy/terraform` and deleted
  afterwards; `evidence/cloud` holds the check that nothing was left behind.

## Results

Each published number is recomputed from the committed raw files. The step
tables and metadata of every episode are in `evidence/capture`; the images
(about 7 MB an episode) are not, and one complete episode is in `data/sample`.

<!-- results:start -->
| Dataset | Result |
|---|---|
| Recorded | **120 episodes**, 19,594 frames across 12 scene configurations, in 0.82 GPU hours on an NVIDIA L4 (24.5 s an episode) |
| Passed every check | **111 episodes, 18,062 frames**, from 12 of 12 scenes |
| Splits (by seed) | train 87 episodes / 14,141 frames, val 13 episodes / 2,062 frames, test 11 episodes / 1,859 frames |
| Annotations | RGB, depth and instance segmentation from 2 cameras per frame; 77,865 2D object boxes; joint states, actions, end-effector and object poses, contacts |
| Randomization | 120 distinct seeds; 5 table materials; dome light intensity 262 to 899; targets capsule 20, cube 47, cylinder 53 |

| Check | Episodes failing |
|---|---|
| Files | 0 |
| Timing | 0 |
| Trajectory | 4 |
| Task | 4 |
| Collisions | 7 |
| Actions | 0 |
| Alignment | 0 |

| Fault injected into each of the 111 episodes that passed | Check meant to catch it | Caught |
|---|---|---|
| `arm_hits_table` | Collisions | 111/111 |
| `drop_image` | Files | 111/111 |
| `dropped_object` | Task | 111/111 |
| `joint_limit` | Trajectory | 111/111 |
| `late_stamp` | Timing | 111/111 |
| `moved_camera` | Alignment | 111/111 |
| `shifted_actions` | Actions | 111/111 |
| `skipped_frame` | Timing | 111/111 |
| `stale_images` | Alignment | 111/111 |
| `velocity_spike` | Trajectory | 111/111 |

| Reproducibility | Result |
|---|---|
| Episodes recorded again from the same seeds | 12 |
| Identical randomized parameters | 12/12 |
| Identical frame count | 12/12 |
| Largest joint difference | 0 rad |
| Largest final target position difference | 0 mm |
| Largest mean pixel difference (front camera) | 1.33 of 255 |
| Cloud resources left after teardown | 0 of 5 checks |

Rendered by `uv run python -m script.readme_numbers` from `evidence/*/summary.json`; CI fails if these tables and the evidence disagree.
<!-- results:end -->

## Running it

Isaac Sim 5.1 needs an NVIDIA RTX GPU, and using it requires accepting
NVIDIA's Omniverse license. The checks, the packaging and the viewer run
anywhere with Python 3.11, uv and Node 22.

```bash
uv sync --all-groups
uv run pytest
uv run python -m script.validate_evidence check evidence/*/
```

Recording, on the GPU machine after `deploy/vm_setup.sh`:

```bash
OMNI_KIT_ACCEPT_EULA=YES ~/isaac/bin/python -m simcapture.sim.capture var/run --scenes s01,s02 --episodes 10
```

Packaging, fault injection and the viewer:

```bash
uv run python -m simcapture.package var/run var/dataset
uv run python -m simcapture.faults var/run var/faulty var/faults.jsonl
SIMCAPTURE_DATA=var/run SIMCAPTURE_INDEX=var/dataset uv run uvicorn simcapture.api:app --port 8000
cd web && npm install && npm run dev
```

The GPU machine: `terraform -chdir=deploy/terraform apply`, then
`deploy/vm_setup.sh` on it, `terraform destroy` afterwards, and
`script/gcp_leftovers.sh` to confirm nothing was left.

| Path | What it holds |
|---|---|
| `src/simcapture` | Randomization, the episode format, checks, fault injection, packaging, reproducibility comparison and the API |
| `src/simcapture/sim` | The Isaac Sim recording script |
| `config/` | Scene configurations and randomization ranges |
| `deploy/` | Terraform for the GPU machine and its setup script |
| `web/` | The dataset viewer |
| `data/sample` | One complete recorded episode |
| `evidence/` | Raw results, summaries and checksums for every run |
