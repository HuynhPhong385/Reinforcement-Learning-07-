# Test tối thiểu cho TV5 (assert thuần, chạy: python test_tv5.py).
# Phủ: normal / invariant / unseen / terminal / invalid / edge theo luật vibecode.

import numpy as np

from model_estimation import estimate_model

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


if __name__ == "__main__":
    test_estimate_normal()
    test_estimate_invariant()
    test_estimate_unseen_and_coverage()
    test_estimate_terminal()
    test_estimate_invalid()
    print("ALL MODEL ESTIMATION TESTS PASSED")
