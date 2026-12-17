"""Copy a finished run's raw results into evidence/, and one complete episode
into data/sample for the viewer and the tests.

    uv run python -m script.pack_evidence VAR SAMPLE_EPISODE_ID

VAR holds run/ (the capture), run.json, dataset/ (from simcapture.package),
faults.jsonl, repro.jsonl and leftovers.txt.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

E = Path("evidence")


def main(var: Path, sample: str) -> None:
    cap = E / "capture"
    shutil.rmtree(cap / "episodes", ignore_errors=True)
    for meta in sorted((var / "run").glob("*/*/meta.json")):
        dest = cap / "episodes" / meta.parent.parent.name / meta.parent.name
        dest.mkdir(parents=True)
        for name in ("meta.json", "steps.parquet"):
            shutil.copy(meta.parent / name, dest / name)
    shutil.copy(var / "run" / "capture-log.jsonl", cap / "capture-log.jsonl")
    shutil.copy(var / "run.json", cap / "run.json")

    val = E / "validation"
    val.mkdir(exist_ok=True)
    for name in ("episodes.parquet", "boxes.parquet", "dataset.json"):
        shutil.copy(var / "dataset" / name, val / name)

    for src, phase, name in (
        ("faults.jsonl", "faults", "matrix.jsonl"),
        ("repro.jsonl", "repro", "repro.jsonl"),
        ("leftovers.txt", "cloud", "leftovers.txt"),
    ):
        (E / phase).mkdir(exist_ok=True)
        shutil.copy(var / src, E / phase / name)

    scene = sample.split("-")[0]
    dest = Path("data/sample") / scene / sample
    shutil.rmtree(Path("data/sample"), ignore_errors=True)
    shutil.copytree(var / "run" / scene / sample, dest)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
