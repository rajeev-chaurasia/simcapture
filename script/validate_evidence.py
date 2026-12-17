"""Compute each evidence directory's summary from its raw files, and check that
the committed summaries and manifests still match.

    uv run python -m script.validate_evidence summarize evidence/capture
    uv run python -m script.validate_evidence check evidence/*/

Every episode's step table and meta.json are committed (the images are not:
about 7 MB an episode). From those, the checks that read only the step table
(timing, trajectory, task, collisions, actions) are run again here and must
give the verdicts recorded when the dataset was packaged; the image checks
(files, alignment) are taken as recorded, and CI runs every check, images
included, on the complete sample episode in data/sample.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from simcapture import validate
from simcapture.episode import Episode

RAW = (
    "run.json",
    "capture-log.jsonl",
    "meta.json",
    "steps.parquet",
    "episodes.parquet",
    "boxes.parquet",
    "dataset.json",
    "matrix.jsonl",
    "repro.jsonl",
    "leftovers.txt",
)
E = Path("evidence")


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def episodes() -> list[Episode]:
    return [Episode(p.parent) for p in sorted((E / "capture" / "episodes").glob("*/*/meta.json"))]


def capture(d: Path) -> dict[str, Any]:
    run, log = load(d / "run.json"), lines(d / "capture-log.jsonl")
    eps = episodes()
    if {e.meta["episode_id"] for e in eps} != {f"{x['scene']}-{x['index']:03d}" for x in log}:
        raise ValueError("the committed episodes are not the ones the capture log lists")
    by_id = {f"{x['scene']}-{x['index']:03d}": x for x in log}
    for e in eps:
        if by_id[e.meta["episode_id"]]["frames"] != e.table.num_rows:
            raise ValueError(f"{e.meta['episode_id']}: frame count differs from the log")
    rand = [e.meta["randomization"] for e in eps]
    light = [x["lighting"]["dome_intensity"] for x in rand]
    return {
        "episodes": len(eps),
        "frames": sum(e.table.num_rows for e in eps),
        "scenes": len({e.meta["scene"]["id"] for e in eps}),
        "episodes_per_scene": dict(sorted(Counter(e.meta["scene"]["id"] for e in eps).items())),
        "gpu": run["gpu"],
        "machine": run["machine"],
        "isaac_sim": eps[0].meta["sim"]["isaac_sim"],
        "wall_hours": r(sum(x["wall_s"] for x in log) / 3600, 2),
        "seconds_per_episode": r(np.mean([x["wall_s"] for x in log]), 1),
        "target_kinds": dict(sorted(Counter(x["target"]["kind"] for x in rand).items())),
        "distractor_kinds": dict(
            sorted(Counter(d["kind"] for x in rand for d in x["distractors"]).items())
        ),
        "table_materials": len({x["table_material"] for x in rand}),
        "dome_intensity_range": [r(min(light), 1), r(max(light), 1)],
        "unique_seeds": len({x["seed"] for x in rand}),
    }


def validation(d: Path) -> dict[str, Any]:
    rows = pq.read_table(d / "episodes.parquet").to_pylist()
    recorded = {x["episode_id"]: json.loads(x["problems"]) for x in rows}
    for e in episodes():
        for check in validate.STEP_CHECKS:
            got = validate.CHECKS[check](e)
            if got != recorded[e.meta["episode_id"]].get(check, []):
                raise ValueError(f"{e.meta['episode_id']}: {check} no longer gives {got}")
    passed = [x for x in rows if x["passed"]]
    boxes = pq.read_table(d / "boxes.parquet", columns=["episode_id"]).column(0).to_pylist()
    kept = {x["episode_id"] for x in passed}
    return {
        "episodes": len(rows),
        "passed": len(passed),
        "frames_passed": sum(x["frames"] for x in passed),
        "failed_by_check": {c: sum(not x[f"ok_{c}"] for x in rows) for c in validate.CHECKS},
        "splits": {
            s: {
                "episodes": sum(x["split"] == s for x in passed),
                "frames": sum(x["frames"] for x in passed if x["split"] == s),
            }
            for s in ("train", "val", "test")
        },
        "boxes": sum(b in kept for b in boxes),
        "scenes_with_passes": len({x["scene_id"] for x in passed}),
    }


def faults(d: Path) -> dict[str, Any]:
    # Only faults written into episodes that passed every check count: in an
    # episode that already fails a check, that check proves nothing.
    table = pq.read_table(E / "validation" / "episodes.parquet").to_pylist()
    clean = {x["episode_id"] for x in table if x["passed"]}
    rows = [x for x in lines(d / "matrix.jsonl") if x["episode_id"] in clean]
    by: dict[str, dict[str, int]] = {}
    for x in rows:
        f = by.setdefault(x["fault"], {"injected": 0, "caught": 0})
        f["injected"] += 1
        f["caught"] += x["meant_for"] in x["flagged_by"]
    meant = {x["fault"]: x["meant_for"] for x in rows}
    return {
        "faults": len(by),
        "episodes": len({x["episode_id"] for x in rows}),
        "injected": len(rows),
        "caught": sum(f["caught"] for f in by.values()),
        "by_fault": {
            k: {"check": meant[k], "caught": v["caught"], "injected": v["injected"]}
            for k, v in sorted(by.items())
        },
    }


def repro(d: Path) -> dict[str, Any]:
    rows = lines(d / "repro.jsonl")
    return {
        "episodes": len(rows),
        "same_parameters": sum(x["same_parameters"] for x in rows),
        "same_frame_count": sum(x["frames"][0] == x["frames"][1] for x in rows),
        "max_joint_diff_rad": max(x["max_joint_diff_rad"] for x in rows),
        "max_final_target_diff_m": max(x["final_target_diff_m"] for x in rows),
        "max_mean_pixel_diff": max(x["mean_pixel_diff"] for x in rows),
    }


def cloud(d: Path) -> dict[str, Any]:
    text = (d / "leftovers.txt").read_text().splitlines()
    left = [x for x in text if x.startswith("LEFT:")]
    if (text[-1] == "project clean") == bool(left):
        raise ValueError("leftovers.txt contradicts itself")
    return {"checks": sum(x.startswith(("none:", "LEFT:")) for x in text), "left": len(left)}


def summarize(d: Path) -> dict[str, Any]:
    phase = d.name
    fn = {
        "capture": capture,
        "validation": validation,
        "faults": faults,
        "repro": repro,
        "cloud": cloud,
    }[phase]
    return {"phase": phase, phase: fn(d)}


def manifest_of(d: Path) -> str:
    out = []
    for root, _, files in sorted(os.walk(d)):
        for name in sorted(files):
            if name in RAW:
                p = Path(root) / name
                out.append(f"{sha256(p)}  {p.relative_to(d)}\n")
    return "".join(out)


def render(s: dict[str, Any]) -> str:
    return json.dumps(s, indent=2, sort_keys=True) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("summarize", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    failed = False
    for name in argv[2:]:
        d = Path(name)
        summary, sums = render(summarize(d)), manifest_of(d)
        if argv[1] == "summarize":
            (d / "summary.json").write_text(summary)
            (d / "SHA256SUMS").write_text(sums)
            print(f"{d}: summarized")
            continue
        ok = all(
            (d / n).read_text() == want
            for n, want in (("summary.json", summary), ("SHA256SUMS", sums))
        )
        print(
            f"{d}: {'ok' if ok else 'does not match its raw files'}",
            file=sys.stdout if ok else sys.stderr,
        )
        failed = failed or not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
