"""SARSA (on-policy TD control) cho FrozenLake."""

import numpy as np

from common import common_config as C


def train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, rng):
    """Huấn luyện SARSA và trả về ``(Q, rewards)``.

    ``rewards`` là tổng reward không chiết khấu của từng episode.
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

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions), dtype=float)
    rewards = np.zeros(n_episodes, dtype=float)
    epsilon = float(eps_start)

    for episode in range(n_episodes):
        state, _ = env.reset()
        action = C.epsilon_greedy(Q, int(state), epsilon, rng)
        episode_reward = 0.0
        done = False

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = int(next_state)
            episode_reward += float(reward)

            if terminated:
                target = float(reward)
                td_error = target - Q[state, action]
            else:
                next_action = C.epsilon_greedy(Q, next_state, epsilon, rng)
                target = float(reward) + gamma * Q[next_state, next_action]
                td_error = target - Q[state, action]

            Q[state, action] += alpha * td_error

            done = terminated or truncated
            state = next_state
            if not done:
                action = next_action

        rewards[episode] = episode_reward
        epsilon = C.decay_epsilon(epsilon, eps_decay, eps_min)

    return Q, rewards


def evaluate_policy(Q, is_slippery, n_episodes=C.EVAL_EPISODES, seed=C.EVAL_SEED):
    """Đánh giá policy greedy bằng hàm chung của Lab 2."""
    return C.evaluate_policy(Q, is_slippery, n_episodes=n_episodes, seed=seed)
