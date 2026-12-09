"""Tests de consolidation des fragments d'un même entraînement."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plots import load  # noqa: E402


def _write_run(path, rows):
    path.mkdir()
    with (path / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_load_reconstructs_honeypot_captures_without_editing_csv(tmp_path):
    run = tmp_path / "run"
    _write_run(run, [
        dict(scenario="scenario1_iot", seed=0, phase=3, episode=1, global_episode=1,
             deception_events=7, mtd_invalidations=2),
    ])

    data = load([str(run)])

    assert data["honeypot_captures"].tolist() == [5]
    assert "honeypot_captures" not in (run / "episodes.csv").read_text().splitlines()[0]


def test_combine_parts_continues_phase_episode_numbers(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_run(first, [
        dict(scenario="scenario1_iot", seed=0, phase=1, episode=1, global_episode=1),
        dict(scenario="scenario1_iot", seed=0, phase=2, episode=1, global_episode=2),
    ])
    _write_run(second, [
        dict(scenario="scenario1_iot", seed=0, phase=2, episode=1, global_episode=1),
        dict(scenario="scenario1_iot", seed=0, phase=3, episode=1, global_episode=2),
    ])

    combined = load([str(first), str(second)], combine_parts=True)

    assert combined[["phase", "episode"]].values.tolist() == [
        [1, 1], [2, 1], [2, 2], [3, 1]]
    assert combined["global_episode"].tolist() == [1, 2, 3, 4]
    assert combined["run"].nunique() == 1
