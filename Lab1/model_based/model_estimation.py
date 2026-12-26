# TV5: Ước lượng model-based MDP (P_hat, R_hat) từ transitions của TV4.
#
# Đầu vào là các mảng rời rạc (s, a, r, s') mà TV4 bàn giao qua
# discretization.load_transitions. Đầu ra giữ đúng contract TV5 -> TV6:
#   P_hat[(s, a)][s_next] = prob        R_hat[(s, a)] = trung bình reward
# đồng thời cung cấp mảng sparse (theo từng bộ ba (s,a,s') duy nhất) để
# Value Iteration tính bằng np.bincount mà không cần ma trận P đặc.
#
# Quy ước xử lý (s,a) chưa có mẫu: KHÔNG bịa xác suất. Cặp đó vắng mặt trong
# P_hat/R_hat; Value Iteration đặt Q(s,a_unseen) = -inf ("exclude").

from dataclasses import dataclass

import numpy as np


@dataclass
class ModelEstimate:
    P_hat: dict          # (s, a) -> {s_next: prob}
    R_hat: dict          # (s, a) -> trung bình reward
    counts_sa: dict      # (s, a) -> số mẫu đã quan sát
    coverage: dict       # độ phủ trên các cặp (s,a) của state không phải terminal
    unseen_states: list  # state (không terminal) mà cả hai action đều chưa có mẫu
    n_states: int
    n_grid: int
    terminal: int
    n_actions: int = 2
    # Dạng mảng sparse cho Value Iteration:
    trans_sa: np.ndarray = None       # sa_id = s*n_actions + a của từng bộ ba duy nhất
    trans_s_next: np.ndarray = None   # s' của từng bộ ba
    trans_prob: np.ndarray = None     # xác suất của từng bộ ba
    reward_sa: np.ndarray = None      # R_hat dạng mảng theo sa_id (0 ở cặp unseen)
    seen_sa: np.ndarray = None        # mask (s,a) đã có mẫu


def _check_int_array(name, x, lo, hi):
    x = np.asarray(x)
    if x.dtype.kind == "f":
        if not np.isfinite(x).all() or not np.all(x == np.round(x)):
            raise ValueError(f"{name} phải là số nguyên hữu hạn")
    elif x.dtype.kind not in "iu":
        raise ValueError(f"{name} phải là mảng số nguyên")
    x = x.astype(np.int64)
    if len(x) and (x.min() < lo or x.max() >= hi):
        raise ValueError(f"{name} ngoài miền [{lo}, {hi})")
    return x


def estimate_model(s, a, r, s2, n_states, n_grid, n_actions=2):
    """Ước lượng P_hat, R_hat từ transitions rời rạc.

    P_hat(s'|s,a) = count(s,a,s') / count(s,a);  R_hat(s,a) = mean reward của (s,a).
    terminal = n_grid là trạng thái hấp thụ của TV4: không được xuất hiện làm
    state nguồn. Trạng thái hấp thụ không có hàng chuyển tiếp đi ra.
    """
    n_states, n_grid, n_actions = int(n_states), int(n_grid), int(n_actions)
    if not (0 < n_grid < n_states) or n_actions < 1:
        raise ValueError("cần 0 < n_grid < n_states và n_actions >= 1")
    terminal = n_grid

    s = np.asarray(s); a = np.asarray(a); r = np.asarray(r, float); s2 = np.asarray(s2)
    if not (len(s) == len(a) == len(r) == len(s2)):
        raise ValueError("độ dài s, a, r, s2 phải bằng nhau")
    if len(s) == 0:
        raise ValueError("transitions rỗng: không ước lượng được model")
    if not np.isfinite(r).all():
        raise ValueError("reward chứa NaN/inf")
    s = _check_int_array("s", s, 0, n_states)
    a = _check_int_array("a", a, 0, n_actions)
    s2 = _check_int_array("s2", s2, 0, n_states)
    if (s == terminal).any():
        raise ValueError("terminal không được là state nguồn của transition")

    sa_id = s * n_actions + a
    total_sa = n_states * n_actions
    counts_arr = np.bincount(sa_id, minlength=total_sa)
    reward_sum = np.bincount(sa_id, weights=r, minlength=total_sa)
    seen_sa = counts_arr > 0
    reward_sa = np.where(seen_sa, reward_sum / np.maximum(counts_arr, 1), 0.0)

    # Đếm từng bộ ba (s,a,s') duy nhất bằng khóa nguyên đã mã hóa.
    key = sa_id * n_states + s2
    uniq_key, tri_counts = np.unique(key, return_counts=True)
    trans_sa = (uniq_key // n_states).astype(np.int64)
    trans_s_next = (uniq_key % n_states).astype(np.int64)
    trans_prob = tri_counts / counts_arr[trans_sa]

    P_hat, R_hat, counts_sa = {}, {}, {}
    for sa, sn, p in zip(trans_sa, trans_s_next, trans_prob):
        s_sa, a_sa = int(sa // n_actions), int(sa % n_actions)
        P_hat.setdefault((s_sa, a_sa), {})[int(sn)] = float(p)
    for sa in np.flatnonzero(seen_sa):
        pair = (int(sa // n_actions), int(sa % n_actions))
        R_hat[pair] = float(reward_sa[sa])
        counts_sa[pair] = int(counts_arr[sa])

    # Độ phủ tính trên các cặp (s,a) của state lưới (loại terminal), khớp cách TV4 báo cáo.
    grid_counts = counts_arr[: n_grid * n_actions]
    seen_counts = grid_counts[grid_counts > 0]
    coverage = dict(
        n_sa_total=int(n_grid * n_actions),
        n_sa_seen=int((grid_counts >= 1).sum()),
        pct_ge1=float(100 * np.mean(grid_counts >= 1)),
        pct_ge10=float(100 * np.mean(grid_counts >= 10)),
        median_samples_per_seen_sa=float(np.median(seen_counts)) if len(seen_counts) else 0.0,
    )
    seen_by_state = seen_sa[: n_grid * n_actions].reshape(n_grid, n_actions)
    unseen_states = [int(i) for i in np.flatnonzero(~seen_by_state.any(axis=1))]

    return ModelEstimate(
        P_hat=P_hat, R_hat=R_hat, counts_sa=counts_sa, coverage=coverage,
        unseen_states=unseen_states, n_states=n_states, n_grid=n_grid,
        terminal=terminal, n_actions=n_actions,
        trans_sa=trans_sa, trans_s_next=trans_s_next, trans_prob=trans_prob,
        reward_sa=reward_sa, seen_sa=seen_sa,
    )
