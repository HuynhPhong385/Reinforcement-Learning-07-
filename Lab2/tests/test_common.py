import numpy as np
import pytest

import run_lab2
from common import common_config as C


def rng():
    return np.random.default_rng(0)


# Minimum + normal
def test_env_size():
    env = C.make_env(False)
    assert (env.observation_space.n, env.action_space.n) == (16, 4)


def test_greedy_picks_best_action():
    Q = np.zeros((16, 4)); Q[0, 2] = 1
    assert C.epsilon_greedy(Q, 0, 0.0, rng()) == 2


def test_decay():
    assert C.decay_epsilon(1.0, 0.5, 0.01) == 0.5


# Edge
def test_decay_stops_at_min():
    assert C.decay_epsilon(0.01, 0.5, 0.01) == 0.01


def test_ties_are_broken_randomly():
    r = rng()
    assert {C.epsilon_greedy(np.zeros((16, 4)), 0, 0.0, r) for _ in range(200)} == {0, 1, 2, 3}


# Random test
def test_random_actions_stay_valid():
    r = rng()
    Q = r.random((16, 4))
    for _ in range(1000):
        a = C.epsilon_greedy(Q, int(r.integers(16)), float(r.random()), r)
        assert 0 <= a < 4


# Failure
@pytest.mark.parametrize("eps", [-0.1, 1.1])
def test_bad_epsilon(eps):
    with pytest.raises(ValueError):
        C.epsilon_greedy(np.zeros((16, 4)), 0, eps, rng())


def test_bad_q_shape():
    with pytest.raises(ValueError):
        C.evaluate_policy(np.zeros((4, 4)), False, n_episodes=1)


def test_zero_eval_episodes():
    with pytest.raises(ValueError):
        C.evaluate_policy(np.zeros((16, 4)), False, n_episodes=0)


# Integration: run_one với hàm train giả (không phải thuật toán của TV2/TV3)
def test_run_one_with_fake_train(monkeypatch):
    monkeypatch.setattr(C, "N_EPISODES", 3)

    def fake_train(env, n, *args):
        return np.zeros((16, 4)), [0.0] * n

    Q, rewards = run_lab2.run_one(fake_train, False, 0)
    assert Q.shape == (16, 4) and len(rewards) == 3


# Integration: chạy một seed không được ghi đè CSV của --all-seeds
def test_single_and_all_seeds_csv_are_separate(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "N_EPISODES", 2)
    monkeypatch.setattr(C, "EVAL_EPISODES", 2)
    monkeypatch.setattr(run_lab2, "ROOT", tmp_path)
    fake = lambda env, n, *args: (np.zeros((16, 4)), [0.0] * n)
    monkeypatch.setattr(run_lab2, "load_algorithms", lambda: {"fake": fake})
    for argv in (["run_lab2.py", "--all-seeds"], ["run_lab2.py"]):
        monkeypatch.setattr("sys.argv", argv)
        run_lab2.main()
    out = tmp_path / "results"
    assert (out / "experiment_results.csv").exists()
    assert (out / f"experiment_results_seed{C.SEED}.csv").exists()
