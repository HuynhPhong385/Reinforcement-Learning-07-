"""TV6: kiểm tra phép tính TD, cấu hình và contract train thật khi có module.

Fixture chuyển trạng thái nhân tạo chỉ kiểm thử, không phải thí nghiệm FrozenLake.
"""
import importlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from common import common_config as C

ROOT = Path(__file__).resolve().parents[1]


def td_reference(old, reward, next_values, alpha, gamma, terminated, next_action=None):
    """Oracle nhỏ để diễn giải công thức; không phải train của TV2/TV3."""
    future = 0 if terminated else (
        max(next_values) if next_action is None else next_values[next_action]
    )
    return old + alpha * (reward + gamma * future - old)


def test_reference_q_learning():
    assert td_reference(.2, 0, [.2, .8, .4, .1], .1, .99, False) == pytest.approx(.2592)


def test_reference_sarsa_non_greedy():
    assert td_reference(.2, 0, [.2, .8, .4, .1], .1, .99, False, 2) == pytest.approx(.2196)


def test_reference_same_if_greedy():
    args = (.2, 0, [.2, .8, .4, .1], .1, .99, False)
    assert td_reference(*args) == pytest.approx(td_reference(*args, next_action=1))


@pytest.mark.parametrize("action", [None, 2])
def test_reference_terminal(action):
    assert td_reference(.2, 1, [.2, .8, .4, .1], .1, .99, True, action) == pytest.approx(.28)


def test_common_epsilon_schedule():
    epsilon = C.EPS_START
    for k in range(1, C.N_EPISODES + 1):
        last = epsilon
        epsilon = C.decay_epsilon(epsilon)
        assert C.EPS_MIN <= epsilon <= last
        assert epsilon == pytest.approx(max(C.EPS_MIN, C.EPS_START * C.EPS_DECAY**k))
    assert epsilon == pytest.approx(C.EPS_MIN)


@pytest.mark.parametrize("slippery", [False, True])
def test_common_eval_reproducible(slippery):
    # Policy cố định có chủ đích, không phải Q-table đã train.
    q = np.zeros((16, 4))
    for state, action in {0:1, 4:1, 8:2, 9:2, 10:1, 14:2}.items():
        q[state, action] = 1
    a = C.evaluate_policy(q, slippery, n_episodes=50, seed=C.EVAL_SEED)
    b = C.evaluate_policy(q, slippery, n_episodes=50, seed=C.EVAL_SEED)
    assert a == b
    assert a["mean_reward"] == a["success_rate"]
    assert 0 <= a["success_rate"] <= 1
    if not slippery:
        assert a["success_rate"] == 1 and a["mean_steps"] == 6


@pytest.fixture(params=["q_learning", "sarsa"])
def train(request):
    name = request.param
    if not (ROOT / name / f"{name}.py").is_file():
        pytest.skip(f"Chưa nhận module {name} của TV2/TV3")
    # Lỗi import nội bộ không được chuyển thành skip.
    return importlib.import_module(f"{name}.{name}").train


class TwoEpisodeEnv(gym.Env):
    """Episode 1 học Q(1,0)=.5; episode 2 đến state 1 và kết thúc."""
    observation_space = gym.spaces.Discrete(2)
    action_space = gym.spaces.Discrete(1)

    def __init__(self, terminated, truncated):
        self.flags = terminated, truncated
        self.episode = 0
        self.done = True

    def reset(self, *, seed=None, options=None):
        assert seed is None, "train không được seed lại"
        assert self.done, "reset trước khi hoàn tất episode"
        self.episode += 1
        self.done = False
        return (1 if self.episode == 1 else 0), {}

    def step(self, action):
        assert not self.done, "step sau khi episode đã kết thúc"
        assert action == 0
        self.done = True
        if self.episode == 1:
            return 1, 1.0, True, False, {}
        return 1, 0.0, *self.flags, {}


@pytest.mark.parametrize("terminated,truncated,expected", [
    (True, False, 0.0), (False, True, .225), (True, True, 0.0),
])
def test_actual_terminal_and_truncation(train, terminated, truncated, expected):
    env = TwoEpisodeEnv(terminated, truncated)
    q, rewards = train(env, 2, .5, .9, 0., 0., 1., np.random.default_rng(42))
    assert q.shape == (2, 1)
    assert q[1, 0] == pytest.approx(.5)
    assert q[0, 0] == pytest.approx(expected)
    assert np.asarray(rewards).tolist() == [1.0, 0.0]
    assert env.episode == 2


@pytest.mark.parametrize("slippery", [False, True])
def test_actual_smoke_and_repeat_seed(train, slippery):
    def once():
        env = C.make_env(slippery)
        try:
            rng = C.set_seed(env, C.SEED)
            q, rewards = train(env, 30, C.ALPHA, C.GAMMA, C.EPS_START,
                               C.EPS_MIN, C.EPS_DECAY, rng)
            return np.asarray(q), np.asarray(rewards)
        finally:
            env.close()
    q, rewards = once()
    q2, rewards2 = once()
    assert q.shape == (16, 4) and np.isfinite(q).all()
    assert rewards.shape == (30,) and np.isin(rewards, [0, 1]).all()
    np.testing.assert_array_equal(q, q2)
    np.testing.assert_array_equal(rewards, rewards2)


class NonGreedyEnv(gym.Env):
    """Episode 1 tạo Q(1,0)=.5; episode 2 chọn a'=1 khi Q(1,1)=0."""
    observation_space = gym.spaces.Discrete(2)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.episode = 0
        self.state = 0
        self.done = True
        self.actions = []

    def reset(self, *, seed=None, options=None):
        assert seed is None and self.done
        self.episode += 1
        self.state = 1 if self.episode == 1 else 0
        self.done = False
        return self.state, {}

    def step(self, action):
        assert not self.done
        self.actions.append(int(action))
        if self.episode == 1:
            self.done = True
            return 1, 1., True, False, {}
        if self.state == 0:
            self.state = 1
            return 1, 0., False, False, {}
        self.done = True
        return 1, 0., True, False, {}


class ScriptedRng:
    """Dành cho hàm epsilon_greedy chung, epsilon=1."""
    def __init__(self, env):
        self.env = env
        self.visits = 0

    def random(self):
        return 0.

    def integers(self, *args, **kwargs):
        if self.env.episode == 2 and self.env.state == 1 and not self.env.done:
            self.visits += 1
            return 1 if self.visits == 1 else 0
        return 0

    def choice(self, values):
        return values[0]


@pytest.mark.parametrize("name,expected", [("q_learning", .225), ("sarsa", 0.)])
def test_actual_non_greedy_target_and_sarsa_carry(name, expected):
    if not (ROOT / name / f"{name}.py").is_file():
        pytest.skip(f"Chưa nhận module {name} của TV2/TV3")
    train_fn = importlib.import_module(f"{name}.{name}").train
    env = NonGreedyEnv()
    q, rewards = train_fn(env, 2, .5, .9, 1., 1., 1., ScriptedRng(env))
    assert env.actions == [0, 0, 1], "SARSA phải carry a' thay vì chọn lại"
    assert q[0, 0] == pytest.approx(expected)
    assert np.asarray(rewards).tolist() == [1., 0.]
