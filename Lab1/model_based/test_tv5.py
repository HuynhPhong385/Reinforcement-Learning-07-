# Test tối thiểu cho TV5 (assert thuần, chạy: python test_tv5.py).
# Phủ: normal / invariant / unseen / terminal / invalid / edge theo luật vibecode.

import numpy as np

from model_estimation import estimate_model
from value_iteration import value_iteration

N_STATES, N_GRID, TERMINAL = 4, 3, 3  # states lưới 0..2, terminal = 3


def expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"phải raise ValueError: {label}")


def test_estimate_normal():
    # (0,0): 100 mẫu, nửa sang 1 nửa sang 2, reward luân phiên 0/2 -> R_hat = 1
    s = np.zeros(100, int); a = np.zeros(100, int)
    s2 = np.array([1] * 50 + [2] * 50); r = np.array([0.0, 2.0] * 50)
    m = estimate_model(s, a, r, s2, N_STATES, N_GRID)
    assert abs(m.P_hat[(0, 0)][1] - 0.5) < 1e-12 and abs(m.P_hat[(0, 0)][2] - 0.5) < 1e-12
    assert m.R_hat[(0, 0)] == 1.0 and m.counts_sa[(0, 0)] == 100
    # xác định: luôn sang 1
    m2 = estimate_model([0], [1], [1.0], [1], N_STATES, N_GRID)
    assert m2.P_hat[(0, 1)] == {1: 1.0}
    print("test_estimate_normal OK")


def test_estimate_invariant():
    rng = np.random.default_rng(0)
    s = rng.integers(0, N_GRID, 5000); a = rng.integers(0, 2, 5000)
    s2 = rng.integers(0, N_STATES, 5000); r = rng.normal(size=5000)
    m = estimate_model(s, a, r, s2, N_STATES, N_GRID)
    for pair, dist in m.P_hat.items():
        assert abs(sum(dist.values()) - 1.0) < 1e-12, pair
    assert sum(m.counts_sa.values()) == 5000
    print("test_estimate_invariant OK")


def test_estimate_unseen_and_coverage():
    # chỉ (0,0) có mẫu -> 5/6 cặp unseen; state 1,2 unseen hoàn toàn
    m = estimate_model([0, 0], [0, 0], [1.0, 1.0], [1, TERMINAL], N_STATES, N_GRID)
    assert (0, 1) not in m.P_hat and (0, 1) not in m.R_hat and (0, 1) not in m.counts_sa
    assert m.coverage["n_sa_total"] == 6 and m.coverage["n_sa_seen"] == 1
    assert abs(m.coverage["pct_ge1"] - 100 / 6) < 1e-9
    assert m.unseen_states == [1, 2]
    print("test_estimate_unseen_and_coverage OK")


def test_estimate_terminal():
    m = estimate_model([0], [0], [1.0], [TERMINAL], N_STATES, N_GRID)
    assert m.P_hat[(0, 0)] == {TERMINAL: 1.0}  # rơi xuống terminal vẫn được đếm
    assert all(src != TERMINAL for (src, _) in m.P_hat)  # terminal không phải nguồn
    print("test_estimate_terminal OK")


def test_estimate_invalid():
    good = dict(s=[0], a=[0], r=[1.0], s2=[1])
    expect_value_error(lambda: estimate_model([], [], [], [], N_STATES, N_GRID), "rỗng")
    expect_value_error(lambda: estimate_model([0, 1], [0], [1, 1], [1, 1], N_STATES, N_GRID), "lệch độ dài")
    expect_value_error(lambda: estimate_model([0], [0], [np.nan], [1], N_STATES, N_GRID), "reward NaN")
    expect_value_error(lambda: estimate_model([N_STATES], [0], [1.0], [1], N_STATES, N_GRID), "s ngoài miền")
    expect_value_error(lambda: estimate_model([0], [2], [1.0], [1], N_STATES, N_GRID), "a ngoài miền")
    expect_value_error(lambda: estimate_model([TERMINAL], [0], [1.0], [1], N_STATES, N_GRID), "terminal làm nguồn")
    expect_value_error(lambda: estimate_model(**good, n_states=3, n_grid=3), "n_grid = n_states")
    print("test_estimate_invalid OK")


def test_vi_analytic():
    # 1 state (0) tự chuyển về chính nó, R=1: V* = 1/(1-gamma) = 100 với gamma=0.99
    m = estimate_model([0] * 10, [0] * 10, [1.0] * 10, [0] * 10, 2, 1)
    res = value_iteration(m, gamma=0.99, theta=1e-4)
    assert res.converged and abs(res.V[0] - 100.0) < 0.05, res.V
    assert res.V[1] == 0.0 and res.policy[0] == 0  # terminal = 1
    # gamma = 0: V* = max_a R(s,a); hai action R = 1 và 5 -> chọn action 1, V = 5 (kiểm chứng tay)
    m2 = estimate_model([0, 0], [0, 1], [1.0, 5.0], [0, 0], 2, 1)
    res2 = value_iteration(m2, gamma=0.0, theta=1e-12)
    assert res2.V[0] == 5.0 and res2.policy[0] == 1
    print("test_vi_analytic OK")


def test_vi_terminal_and_unseen():
    # chỉ chuyển tới terminal với R=1 -> V = 1 (gamma*V[terminal] = 0)
    m = estimate_model([0] * 5, [0] * 5, [1.0] * 5, [TERMINAL] * 5, N_STATES, N_GRID)
    res = value_iteration(m, gamma=0.99, theta=1e-12)
    assert res.V[0] == 1.0 and res.V[TERMINAL] == 0.0 and res.policy[0] == 0
    # state 2 không có mẫu nào: V = 0, policy mặc định 0, không crash
    assert res.V[2] == 0.0 and res.policy[2] == 0 and 2 in m.unseen_states
    print("test_vi_terminal_and_unseen OK")


def test_vi_stopping_and_invalid():
    m = estimate_model([0] * 10, [0] * 10, [1.0] * 10, [0] * 10, 2, 1)
    assert value_iteration(m, theta=10.0).n_iter == 1  # delta đầu = 1 < 10
    res = value_iteration(m, theta=1e-12, max_iter=1)
    assert not res.converged and res.n_iter == 1 and res.final_delta >= 1e-12
    expect_value_error(lambda: value_iteration(m, gamma=1.5), "gamma > 1")
    expect_value_error(lambda: value_iteration(m, theta=0), "theta = 0")
    expect_value_error(lambda: value_iteration(m, max_iter=0), "max_iter = 0")
    print("test_vi_stopping_and_invalid OK")


def test_vi_integration_real_data():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent / "discretization"))
    from discretization import load_transitions

    data = Path(__file__).parent / "data" / "transitions_mixed.npz"
    disc, s, a, r, s2 = load_transitions(data, "A_6x6x6x6")
    m = estimate_model(s[:50_000], a[:50_000], r[:50_000], s2[:50_000],
                       disc.n_states, disc.n_grid)
    res = value_iteration(m, gamma=0.99, theta=1e-4)
    assert np.isfinite(res.V).all() and res.V[disc.terminal] == 0.0
    assert set(res.policy.tolist()) <= {0, 1}
    assert res.V.max() <= 100.0 + 1e-6  # chặn lý thuyết R_max/(1-gamma)
    print(f"test_vi_integration_real_data OK (n_iter={res.n_iter}, converged={res.converged})")


if __name__ == "__main__":
    test_estimate_normal()
    test_estimate_invariant()
    test_estimate_unseen_and_coverage()
    test_estimate_terminal()
    test_estimate_invalid()
    test_vi_analytic()
    test_vi_terminal_and_unseen()
    test_vi_stopping_and_invalid()
    test_vi_integration_real_data()
    print("ALL TV5 TESTS PASSED")
