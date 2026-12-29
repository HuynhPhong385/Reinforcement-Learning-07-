"""Fixture tạm chỉ test bộ đọc CSV/NPY, không lưu vào results."""
import csv
import numpy as np
import pytest
from theory.analyze_results import read_rows


def test_missing_csv(tmp_path):
    assert read_rows(tmp_path / "missing.csv") == []


@pytest.mark.parametrize("decay", [False, True])
def test_read_schema_and_rewards(tmp_path, decay):
    path = tmp_path / "results.csv"
    prefix = "evaluation_" if decay else ""
    row = dict(algorithm="Q-learning" if decay else "q_learning",
               is_slippery="True", seed=42, episodes=1000, alpha=.1,
               gamma=.99, eps_start=1., eps_min=.01, eps_decay=.9995)
    row["environment" if decay else "experiment"] = "slippery"
    row.update({prefix+"success_rate": .5, prefix+"mean_reward": .5, prefix+"mean_steps": 20.})
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    suffix = "_decay0.9995" if decay else ""
    arr_path = tmp_path / f"rewards_q_learning_slippery{suffix}_seed42.npy"
    np.save(arr_path, np.r_[np.zeros(500), np.ones(500)])
    result = read_rows(path, decay)[0]
    assert (result["first"], result["last"], result["success"]) == (0., 1., .5)
    np.save(arr_path, np.full(1000, np.nan))
    with pytest.raises(ValueError, match="reward không hợp lệ"):
        read_rows(path, decay)
