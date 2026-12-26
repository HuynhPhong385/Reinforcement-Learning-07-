"""Lab 1 – TV6: Policy Iteration trên chính sparse model của TV5.

Giao diện model giống value_iteration.py của TV5:
n_states, n_actions, trans_sa, trans_s_next, trans_prob,
reward_sa, seen_sa, terminal. Không xây model hoặc discretizer mới.
"""

import time
from dataclasses import dataclass, field
import numpy as np

DEFAULT_GAMMA = 0.99
DEFAULT_THETA = 1e-4


@dataclass
class PIResult:
    V: np.ndarray
    policy: np.ndarray
    Q: np.ndarray
    n_iter: int                 # Số vòng Policy Evaluation + Improvement
    evaluation_sweeps: int       # Tổng sweep đánh giá policy
    converged: bool
    final_delta: float
    runtime_s: float
    gamma: float
    theta: float
    history: list = field(default_factory=list)


def validate_model(model):
    """Kiểm tra contract TV5; không sửa hoặc chuẩn hóa lại model."""
    n, a = int(model.n_states), int(model.n_actions)
    if n < 1 or a < 1:
        raise ValueError("n_states và n_actions phải dương.")
    for name in ("trans_sa", "trans_s_next", "trans_prob", "reward_sa", "seen_sa", "terminal"):
        if not isinstance(getattr(model, name, None), np.ndarray):
            raise ValueError(f"Model TV5 thiếu mảng numpy: {name}")
    sa, sp, p = model.trans_sa, model.trans_s_next, model.trans_prob
    if sa.ndim != 1 or sp.shape != sa.shape or p.shape != sa.shape:
        raise ValueError("Các mảng trans_* phải là 1D và có cùng độ dài.")
    if not (np.issubdtype(sa.dtype, np.integer) and np.issubdtype(sp.dtype, np.integer)):
        raise ValueError("trans_sa và trans_s_next phải là chỉ số nguyên.")
    if np.any((sa < 0) | (sa >= n*a)) or np.any((sp < 0) | (sp >= n)):
        raise ValueError("Chỉ số chuyển trạng thái nằm ngoài model.")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("Xác suất phải hữu hạn và không âm.")
    if model.reward_sa.shape != (n*a,) or model.seen_sa.shape != (n*a,):
        raise ValueError("reward_sa, seen_sa phải có shape (n_states*n_actions,).")
    if model.terminal.shape != (n,) or model.terminal.dtype != bool or model.seen_sa.dtype != bool:
        raise ValueError("terminal và seen_sa phải là mask boolean của TV5.")
    if not np.all(np.isfinite(model.reward_sa[model.seen_sa])):
        raise ValueError("Reward của cặp đã quan sát phải hữu hạn.")
    # Bellman co với gamma<1 khi mỗi hàng xác suất không vượt 1.
    row_sum = np.bincount(sa, weights=p, minlength=n*a)
    if np.any(row_sum > 1.0 + 1e-5):
        raise ValueError("Tổng xác suất một cặp (s,a) vượt 1; kiểm tra model TV5.")


def _active_states(model):
    return model.seen_sa.reshape(model.n_states, model.n_actions).any(axis=1) & ~model.terminal


def _backup(model, V, gamma):
    """Cùng phép backup TV5: Q = R + gamma * E[V(s')]."""
    expected_next = np.bincount(
        model.trans_sa,
        weights=model.trans_prob * V[model.trans_s_next],
        minlength=model.n_states * model.n_actions,
    )
    Q = (model.reward_sa + gamma * expected_next).reshape(model.n_states, model.n_actions)
    return np.where(model.seen_sa.reshape(model.n_states, model.n_actions), Q, -np.inf)


def policy_evaluation(model, policy, gamma=DEFAULT_GAMMA, theta=DEFAULT_THETA,
                      max_iter=10_000, V_initial=None):
    """Tính V^pi bằng lặp Bellman. Trả V, số sweep, delta cuối, hội tụ."""
    if not 0 <= gamma < 1 or theta <= 0 or max_iter < 1:
        raise ValueError("Cần 0 <= gamma < 1, theta > 0 và max_iter >= 1.")
    n, a = model.n_states, model.n_actions
    policy = np.asarray(policy)
    if policy.shape != (n,) or not np.issubdtype(policy.dtype, np.integer):
        raise ValueError("policy phải là vector chỉ số action nguyên.")
    if np.any((policy < 0) | (policy >= a)):
        raise ValueError("policy chứa action ngoài phạm vi.")
    active = _active_states(model)
    chosen_sa = np.arange(n, dtype=np.int64) * a + policy
    if np.any(~model.seen_sa[chosen_sa[active]]):
        raise ValueError("policy chọn action unseen tại state có dữ liệu.")

    # Chỉ giữ transition thuộc action đang chọn. Terminal và state không có
    # mẫu luôn có V=0, giống cách xử lý của Value Iteration.
    source = model.trans_sa // a
    selected = active[source] & (model.trans_sa == chosen_sa[source])
    src = source[selected]
    dst = model.trans_s_next[selected]
    prob = model.trans_prob[selected]
    reward = np.zeros(n)
    reward[active] = model.reward_sa[chosen_sa[active]]
    V = np.zeros(n) if V_initial is None else np.asarray(V_initial, dtype=float).copy()
    if V.shape != (n,) or not np.all(np.isfinite(V)):
        raise ValueError("V_initial phải là vector hữu hạn có n_states phần tử.")
    V[~active] = 0.0

    for sweep in range(1, int(max_iter) + 1):
        expected = np.bincount(src, weights=prob * V[dst], minlength=n)
        new_V = reward + gamma * expected
        new_V[~active] = 0.0
        delta = float(np.max(np.abs(new_V - V)))
        V = new_V
        if delta < theta:
            return V, sweep, delta, True
    return V, sweep, delta, False


def policy_improvement(model, V, policy, gamma=DEFAULT_GAMMA):
    """Greedy improvement, chỉ xét action đã quan sát. Giữ action cũ khi hòa."""
    active = _active_states(model)
    V = np.asarray(V, dtype=float).copy()
    V[~active] = 0.0
    Q = _backup(model, V, gamma)
    new_policy = np.argmax(Q, axis=1).astype(np.int64)
    # Chỉ so sánh giá trị hữu hạn ở state có dữ liệu; tránh phép -inf - -inf.
    ids = np.flatnonzero(active)
    old_q = Q[ids, policy[ids]]
    best_q = Q[ids, new_policy[ids]]
    tied = np.isclose(best_q, old_q, rtol=0.0, atol=1e-12)
    new_policy[ids[tied]] = policy[ids[tied]]
    new_policy[~active] = 0
    return new_policy, Q, bool(np.array_equal(new_policy, policy))


def policy_iteration(model, gamma=DEFAULT_GAMMA, theta=DEFAULT_THETA,
                     max_iter=1_000, max_eval_iter=10_000):
    """Lặp đánh giá/cải thiện đến khi policy ổn định và evaluation hội tụ.

    Không thiết lập gamma trong model, không tái ước lượng P/R.
    Nếu chạm giới hạn, converged=False; V luôn ứng với policy đã đánh giá.
    """
    start = time.perf_counter()
    if not 0 <= gamma < 1 or theta <= 0 or max_iter < 1 or max_eval_iter < 1:
        raise ValueError("Tham số hội tụ không hợp lệ.")
    validate_model(model)
    active = _active_states(model)
    # np.argmax trên mask trả action đã quan sát đầu tiên, hoặc 0 nếu unseen hết.
    policy = np.argmax(model.seen_sa.reshape(model.n_states, model.n_actions), axis=1).astype(np.int64)
    policy[~active] = 0
    V = np.zeros(model.n_states)
    history, total_sweeps = [], 0
    converged = False
    for iteration in range(1, int(max_iter) + 1):
        V, sweeps, delta, eval_ok = policy_evaluation(
            model, policy, gamma, theta, max_eval_iter, V_initial=V
        )
        total_sweeps += sweeps
        new_policy, Q, stable = policy_improvement(model, V, policy, gamma)
        best = Q.max(axis=1)
        best[~active] = 0.0
        residual = float(np.max(np.abs(best - V)))
        history.append({
            "iteration": iteration,
            "evaluation_sweeps": sweeps,
            "total_evaluation_sweeps": total_sweeps,
            "evaluation_delta": delta,
            "optimality_residual": residual,
            "policy_changes": int(np.count_nonzero(new_policy != policy)),
            "evaluation_converged": eval_ok,
        })
        if stable and eval_ok:
            converged = True
            break
        # Không trả policy mới nếu chưa có cơ hội đánh giá nó.
        if not eval_ok or iteration == int(max_iter):
            break
        policy = new_policy

    return PIResult(V, policy, Q, len(history), total_sweeps, converged,
                    delta, time.perf_counter() - start, float(gamma), float(theta), history)
