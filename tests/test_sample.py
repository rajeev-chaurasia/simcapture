"""The committed sample is a real recorded episode with its images, so every
check, the image ones included, runs on Isaac Sim output in CI."""

from __future__ import annotations

import hashlib
from pathlib import Path

from simcapture import validate
from simcapture.episode import Episode

SAMPLE = next(Path("data/sample").glob("*/*/meta.json")).parent


def test_the_sample_episode_passes_every_check() -> None:
    result = validate.run(Episode(SAMPLE))
    assert validate.passed(result), result


def test_the_sample_is_the_recorded_episode_in_the_evidence() -> None:
    twin = Path("evidence/capture/episodes") / SAMPLE.parent.name / SAMPLE.name
    for name in ("meta.json", "steps.parquet"):
        a, b = (hashlib.sha256((p / name).read_bytes()).hexdigest() for p in (SAMPLE, twin))
        assert a == b, name
