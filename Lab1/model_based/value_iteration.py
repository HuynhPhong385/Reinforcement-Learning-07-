# TV5: Value Iteration trên model đã ước lượng (dạng sparse).
#
# Công thức (Lab1.pdf, mục 4):
#   V_new(s) = max_a Σ_s' P_hat(s'|s,a) [ R_hat(s,a) + gamma * V_old(s') ]
# với V[terminal] = 0 cố định. Action chưa từng quan sát bị loại (Q = -inf,
# quy ước "exclude" ở model_estimation.py) nên policy không chọn hành động
# chưa có dữ liệu; state mà mọi action đều unseen giữ V = 0, policy mặc định 0.
#
# Bản sparse bằng numpy thuần: mỗi vòng lặp chỉ duyệt các bộ ba (s,a,s')
# đã quan sát qua np.bincount, chi phí tỉ lệ số chuyển tiếp khác nhau —
# không dựng ma trận P đặc |S| x |S| x |A| (với cấu hình B là 5185^2 x 2).

import time
from dataclasses import dataclass, field

import numpy as np

DEFAULT_GAMMA = 0.99
DEFAULT_THETA = 1e-4


@dataclass
class VIResult:
    V: np.ndarray
    policy: np.ndarray
    Q: np.ndarray
    n_iter: int
    converged: bool
    final_delta: float
    runtime_s: float
    gamma: float
    theta: float
    delta_history: list = field(default_factory=list)


def _backup(model, V, gamma):
    """Q(s,a) cho mọi (s,a) từ V hiện tại; cặp unseen -> -inf."""
    n_sa = model.n_states * model.n_actions
    expected_next = np.bincount(
        model.trans_sa, weights=model.trans_prob * V[model.trans_s_next], minlength=n_sa
    )
    Q = (model.reward_sa + gamma * expected_next).reshape(model.n_states, model.n_actions)
    Q = np.where(model.seen_sa.reshape(model.n_states, model.n_actions), Q, -np.inf)
    return Q


def greedy_policy(model, V, gamma=DEFAULT_GAMMA):
    """Suy chính sách tham lam từ V: policy[s] = argmax_a Q(s,a) (unseen không được chọn)."""
    Q = _backup(model, V, gamma)
    policy = np.argmax(Q, axis=1).astype(np.int64)  # hàng toàn -inf -> argmax trả 0
    policy[model.terminal] = 0
    return policy, Q


def value_iteration(model, gamma=DEFAULT_GAMMA, theta=DEFAULT_THETA, max_iter=10_000):
    """Chạy Value Iteration tới khi max|ΔV| < theta hoặc chạm max_iter.

    Trả VIResult kèm số vòng lặp, delta cuối, lịch sử delta và thời gian chạy
    để ghi vào báo cáo và để TV6 so sánh với Policy Iteration trên cùng model.
    """
    if model.trans_prob is None or model.seen_sa is None:
        raise ValueError("model thiếu mảng sparse (trans_*): hãy dùng estimate_model")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError("gamma phải thuộc [0, 1]")
    if theta <= 0:
        raise ValueError("theta phải dương")
    if int(max_iter) < 1:
        raise ValueError("max_iter phải >= 1")
    max_iter = int(max_iter)

    V = np.zeros(model.n_states)
    delta_history, converged, final_delta = [], False, float("inf")
    start = time.perf_counter()
    for _ in range(max_iter):
        Q = _backup(model, V, gamma)
        V_new = Q.max(axis=1)
        V_new[~np.isfinite(V_new)] = 0.0  # state mọi action đều unseen
        V_new[model.terminal] = 0.0
        final_delta = float(np.abs(V_new - V).max())
        delta_history.append(final_delta)
        V = V_new
        if final_delta < theta:
            converged = True
            break
    runtime_s = time.perf_counter() - start

    policy, Q = greedy_policy(model, V, gamma)
    return VIResult(
        V=V, policy=policy, Q=Q, n_iter=len(delta_history), converged=converged,
        final_delta=final_delta, runtime_s=runtime_s, gamma=float(gamma),
        theta=float(theta), delta_history=delta_history,
    )
