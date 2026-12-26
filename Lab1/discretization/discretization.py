# Module của TV4 (Lab1_TV4/discretization/discretization.py), chép nguyên vẹn vào repo
# để TV5/TV6 dùng chung một bản Discretizer/load_transitions. Không sửa logic tại đây.
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
N_SAMPLES = 500_000
STATE_NAMES = ["x", "x_dot", "theta", "theta_dot"]

# Giới hạn từng chiều.
THETA_MAX = 12 * np.pi / 180
LOW = np.array([-2.4, -3.0, -THETA_MAX, -3.5])
HIGH = -LOW

# Số bins cho (x, x_dot, theta, theta_dot)
CONFIGS = {
    "A_6x6x6x6": (6, 6, 6, 6),
    "B_6x6x12x12": (6, 6, 12, 12),
    "C_10x10x10x10": (10, 10, 10, 10),
    "D_20x20x20x20": (20, 20, 20, 20),
}
class Discretizer:
    
    def __init__(self, bins, low=LOW, high=HIGH):
        self.bins = tuple(int(b) for b in bins)
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        # chỉ giữ các mép TRONG, nên giá trị ngoài giới hạn tự rơi vào bin biên
        self.edges = [np.linspace(l, h, b + 1)[1:-1]
                      for l, h, b in zip(self.low, self.high, self.bins)]
        self.n_grid = int(np.prod(self.bins))
        self.terminal = self.n_grid
        self.n_states = self.n_grid + 1

    def __call__(self, obs):
        """obs shape (4,) -> int ; shape (N, 4) -> mảng (N,)."""
        obs = np.asarray(obs, float)
        if not np.isfinite(obs).all():
            raise ValueError("observation chứa NaN/inf")
        idx = tuple(np.digitize(obs[..., i], self.edges[i]) for i in range(4))
        out = np.ravel_multi_index(idx, self.bins)
        return int(out) if obs.ndim == 1 else out

    def unravel(self, index):
        """Chỉ số ô lưới -> (i_x, i_x_dot, i_theta, i_theta_dot)."""
        return tuple(int(i) for i in np.unravel_index(index, self.bins))

    def center(self, index):
        """Tâm của ô lưới (state liên tục đại diện)."""
        width = (self.high - self.low) / np.array(self.bins)
        return self.low + (np.array(self.unravel(index)) + 0.5) * width


def collect_transitions(n_samples, exploring_fraction, seed=SEED):
    
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)

    obs_arr = np.empty((n_samples, 4), np.float32)
    next_arr = np.empty((n_samples, 4), np.float32)
    act = np.empty(n_samples, np.int8)
    rew = np.empty(n_samples, np.float32)
    term = np.empty(n_samples, bool)
    trunc = np.empty(n_samples, bool)
    episode = np.empty(n_samples, np.int32)

    n_explore = int(n_samples * exploring_fraction)
    i, ep = 0, 0
    while i < n_samples:
        obs, _ = env.reset()
        if i < n_explore:
            env.unwrapped.state = rng.uniform(LOW, HIGH)
            obs = np.array(env.unwrapped.state, np.float32)
        done = False
        while not done and i < n_samples:
            a = int(rng.integers(2))
            obs2, r, terminated, truncated, _ = env.step(a)
            obs_arr[i], act[i], rew[i], next_arr[i] = obs, a, r, obs2
            term[i], trunc[i], episode[i] = terminated, truncated, ep
            obs, done = obs2, terminated or truncated
            i += 1
        ep += 1
    env.close()
    return dict(obs=obs_arr, action=act, reward=rew, next_obs=next_arr,
                terminated=term, truncated=trunc, episode=episode)


def discretize_transitions(data, disc):
    s = disc(data["obs"])
    s2 = disc(data["next_obs"])
    s2[data["terminated"]] = disc.terminal
    return s, data["action"].astype(np.int64), data["reward"].astype(float), s2


def load_transitions(path, config="B_6x6x12x12"):
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    disc = Discretizer(CONFIGS[config])
    return (disc, *discretize_transitions(data, disc))


def coverage(data, disc):
    s, a, _, _ = discretize_transitions(data, disc)
    counts = np.bincount(s * 2 + a, minlength=disc.n_grid * 2)
    seen = counts[counts > 0]
    return dict(
        states_visited=int((counts.reshape(-1, 2).sum(1) > 0).sum()),
        sa_ge1_pct=round(100 * np.mean(counts >= 1), 2),
        sa_ge10_pct=round(100 * np.mean(counts >= 10), 2),
        median_samples_per_seen_sa=float(np.median(seen)),
    )


def self_test():
    d = Discretizer(CONFIGS["C_10x10x10x10"])
    assert d.n_grid == 10_000 and d.n_states == 10_001
    assert d(LOW) == 0 and d(HIGH) == d.n_grid - 1
    assert d(LOW * 100) == 0 and d(HIGH * 100) == d.n_grid - 1
    assert all(d(d.center(i)) == i for i in range(d.n_grid))


def main():
    self_test()
    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    datasets = {"random": collect_transitions(N_SAMPLES, 0.0),
                "mixed": collect_transitions(N_SAMPLES, 0.5)}
    for name, data in datasets.items():
        np.savez_compressed(f"data/transitions_{name}.npz", **data)
        lengths = np.bincount(data["episode"])
        outside = np.mean((data["obs"] < LOW) | (data["obs"] > HIGH), axis=0)
        print(f"[{name}] episodes={len(lengths)} mean_len={lengths.mean():.2f} "
              f"terminated={data['terminated'].sum()} truncated={data['truncated'].sum()}")
        print("   % ngoài giới hạn:", dict(zip(STATE_NAMES, (100 * outside).round(3).tolist())))

    rows = []
    for name, data in datasets.items():
        for cfg, bins in CONFIGS.items():
            disc = Discretizer(bins)
            rows.append(dict(data=name, config=cfg, n_grid=disc.n_grid,
                             n_sa=2 * disc.n_grid,
                             dense_P_MB=round(disc.n_states**2 * 2 * 8 / 1e6, 1),
                             **coverage(data, disc)))
    with open("results/config_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)

    sizes = [1_000, 5_000, 10_000, 50_000, 100_000, 200_000, 500_000]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (name, frac) in zip(axes, [("random", 0.0), ("mixed", 0.5)]):
        # mỗi cỡ mẫu được thu thập riêng 
        subsets = [collect_transitions(n, frac) for n in sizes]
        for cfg, bins in CONFIGS.items():
            disc = Discretizer(bins)
            ax.plot(sizes, [coverage(d, disc)["sa_ge1_pct"] for d in subsets],
                    marker="o", label=cfg)
        ax.set(xscale="log", title=name, xlabel="Number of transitions")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("(s,a) pairs with >= 1 sample (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("results/coverage.png", dpi=150)

if __name__ == "__main__":
    main()
