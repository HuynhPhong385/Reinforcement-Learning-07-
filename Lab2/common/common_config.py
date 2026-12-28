"""Cấu hình và hàm dùng chung cho Lab 2 (TV1). Cả nhóm import từ đây."""
import random

import gymnasium as gym
import numpy as np

ENV_ID = "FrozenLake-v1"
MAP_NAME = "4x4"
MAX_STEPS = 100            # giới hạn bước mỗi episode (truncated)

N_EPISODES = 20_000        # số episode huấn luyện
ALPHA = 0.1
GAMMA = 0.99
EPS_START = 1.0
EPS_MIN = 0.01
EPS_DECAY = 0.9995         # nhân sau MỖI episode

SEED = 42
SEEDS = [0, 1, 2, 3, 4]    # dùng chung cho Q-learning và SARSA (TV7)
EVAL_EPISODES = 1_000
EVAL_SEED = 10_000         # seed đánh giá, tách khỏi seed huấn luyện
MA_WINDOW = 500            # cửa sổ trung bình trượt cho learning curve

EXPERIMENTS = {"deterministic": False, "slippery": True}  # tên -> is_slippery


def make_env(is_slippery: bool, render_mode=None):
    return gym.make(ENV_ID, map_name=MAP_NAME, is_slippery=is_slippery,
                    max_episode_steps=MAX_STEPS, render_mode=render_mode)


def set_seed(env, seed: int) -> np.random.Generator:
    """Gọi MỘT lần trước khi huấn luyện; sau đó chỉ gọi env.reset()."""
    random.seed(seed)
    np.random.seed(seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return np.random.default_rng(seed)


def epsilon_greedy(Q, state, epsilon, rng) -> int:
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon phải trong [0, 1], nhận {epsilon}")
    n_actions = Q.shape[1]
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    best = np.flatnonzero(Q[state] == Q[state].max())  # phá hoà ngẫu nhiên
    return int(rng.choice(best))


def decay_epsilon(epsilon, decay=EPS_DECAY, eps_min=EPS_MIN) -> float:
    return max(eps_min, epsilon * decay)


def evaluate_policy(Q, is_slippery, n_episodes=EVAL_EPISODES, seed=EVAL_SEED) -> dict:
    """Đánh giá policy greedy (epsilon = 0)."""
    if n_episodes < 1:
        raise ValueError("n_episodes phải >= 1")
    env = make_env(is_slippery)
    expected = (env.observation_space.n, env.action_space.n)
    if Q.shape != expected:
        env.close()
        raise ValueError(f"Q phải có kích thước {expected}, nhận {Q.shape}")
    state, _ = env.reset(seed=seed)
    returns, lengths = [], []
    for ep in range(n_episodes):
        if ep:
            state, _ = env.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(int(np.argmax(Q[state])))
            total += reward
            steps += 1
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)
    env.close()
    return {"mean_reward": float(np.mean(returns)),
            "success_rate": float(np.mean(np.array(returns) > 0)),
            "mean_steps": float(np.mean(lengths))}
