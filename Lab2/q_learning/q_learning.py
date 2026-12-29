"""Q-learning (off-policy TD control) cho FrozenLake.

Khác SARSA ở đúng một điểm: target dùng ``max_a' Q(s', a')`` (hành động tối ưu
giả định ở trạng thái kế tiếp) thay vì ``Q(s', a')`` của hành động thực tế sẽ
thực hiện. Hành vi thu thập dữ liệu vẫn là epsilon-greedy, còn chính sách được
đánh giá trong target là greedy -- đó là lý do Q-learning là off-policy.
"""

import numpy as np

from common import common_config as C


def train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, rng):
    """Huấn luyện Q-learning và trả về ``(Q, rewards)``.

    ``rewards`` là tổng reward không chiết khấu của từng episode.
    Quy ước chung Lab 2: chỉ gọi ``env.reset()`` (seed đã đặt trước bằng
    ``common_config.set_seed``); ``terminated`` không bootstrap,
    ``truncated`` vẫn bootstrap; epsilon giảm sau mỗi episode.
    """
    if n_episodes < 1:
        raise ValueError("n_episodes phải >= 1")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha phải trong [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma phải trong [0, 1]")
    if not 0.0 <= eps_start <= 1.0:
        raise ValueError("eps_start phải trong [0, 1]")
    if not 0.0 <= eps_min <= 1.0:
        raise ValueError("eps_min phải trong [0, 1]")
    if eps_min > eps_start:
        raise ValueError("eps_min không được lớn hơn eps_start")
    if not 0.0 <= eps_decay <= 1.0:
        raise ValueError("eps_decay phải trong [0, 1]")

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions), dtype=float)
    rewards = np.zeros(n_episodes, dtype=float)
    epsilon = float(eps_start)

    for episode in range(n_episodes):
        state, _ = env.reset()
        state = int(state)
        episode_reward = 0.0
        done = False

        while not done:
            action = C.epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = int(next_state)
            episode_reward += float(reward)

            if terminated:
                target = float(reward)
            else:
                # Off-policy: bootstrap theo hành động tối ưu giả định,
                # không phụ thuộc hành động epsilon-greedy sẽ chọn tiếp theo.
                target = float(reward) + gamma * np.max(Q[next_state])
            Q[state, action] += alpha * (target - Q[state, action])

            done = terminated or truncated
            state = next_state

        rewards[episode] = episode_reward
        epsilon = C.decay_epsilon(epsilon, eps_decay, eps_min)

    return Q, rewards


def evaluate_policy(Q, is_slippery, n_episodes=C.EVAL_EPISODES, seed=C.EVAL_SEED):
    """Đánh giá policy greedy bằng hàm chung của Lab 2."""
    return C.evaluate_policy(Q, is_slippery, n_episodes=n_episodes, seed=seed)
