from __future__ import annotations

from pathlib import Path

import pytest

from simcapture import validate
from simcapture.episode import Episode
from simcapture.faults import FAULTS, inject
from tests.synthetic import episode


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return episode(tmp_path_factory.mktemp("eps") / "s01-000")


def test_a_clean_episode_passes_every_check(clean: Path) -> None:
    result = validate.run(Episode(clean))
    assert validate.passed(result), result


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_each_fault_is_caught_by_its_check(fault: str, clean: Path, tmp_path: Path) -> None:
    result = validate.run(Episode(inject(clean, tmp_path, fault)))
    assert result[FAULTS[fault][1]], f"{fault} was not caught: {result}"


def test_packaging_indexes_episodes_and_boxes(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    from simcapture import package

    for i in range(3):
        episode(tmp_path / "eps" / "s01" / f"s01-{i:03d}")
    assert package.main(["package", str(tmp_path / "eps"), str(tmp_path / "out")]) == 0
    rows = pq.read_table(tmp_path / "out" / "episodes.parquet").to_pylist()
    assert len(rows) == 3 and all(r["passed"] for r in rows)
    boxes = pq.read_table(tmp_path / "out" / "boxes.parquet").to_pylist()
    assert boxes and {b["object"] for b in boxes} == {"target"}
