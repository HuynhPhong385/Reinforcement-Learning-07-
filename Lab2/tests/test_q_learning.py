"""Test Q-learning (TV2): normal / off-policy / terminal / edge / invalid / integration."""
from types import SimpleNamespace

import numpy as np
import pytest

from common import common_config as C
from q_learning import evaluate_policy, train


class FakeEnv:
    """Môi trường giả tất định: mỗi episode là (state đầu, [(s', r, terminated, truncated), ...])."""

    def __init__(self, episodes, n_states=3, n_actions=1):
        self.episodes = episodes
        self.observation_space = SimpleNamespace(n=n_states)
        self.action_space = SimpleNamespace(n=n_actions)
        self._ep = -1
        self._steps = []

    def reset(self, seed=None):
        self._ep += 1
        start, self._steps = self.episodes[self._ep]
        self._steps = list(self._steps)
        return start, {}

    def step(self, action):
        next_state, reward, terminated, truncated = self._steps.pop(0)
        return next_state, reward, terminated, truncated, {}

    def close(self):
        pass


def rng():
    return np.random.default_rng(0)


# Normal: cập nhật Q kiểm chứng tay (1 action để không phụ thuộc phá hoà)
def test_update_hand_computed():
    # 0 -> 1 (r=0) -> 2 (r=1, terminated), alpha=0.5, gamma=0.9
    ep = (0, [(1, 0.0, False, False), (2, 1.0, True, False)])
    Q, rewards = train(FakeEnv([ep, ep]), 2, 0.5, 0.9, 0.0, 0.0, 1.0, rng())
    # Episode 1: Q[1] = 0.5*1 = 0.5; Q[0] = 0 (max Q[1] lúc đó còn 0)
    # Episode 2: Q[0] = 0.5*(0.9*0.5) = 0.225; Q[1] = 0.5 + 0.5*(1-0.5) = 0.75
    assert Q.shape == (3, 1)
    assert Q[0, 0] == pytest.approx(0.225)
    assert Q[1, 0] == pytest.approx(0.75)
    assert rewards.tolist() == [1.0, 1.0]


# Off-policy: target lấy max_a' Q(s',a'), không lấy action thực tế kế tiếp
def test_target_uses_max_not_actual_next_action(monkeypatch):
    actions = iter([0, 1, 0, 0])  # ep1: a=0 rồi a=1; ep2: a=0 rồi a=0
    monkeypatch.setattr(C, "epsilon_greedy", lambda Q, s, eps, r: next(actions))
    ep = (0, [(1, 0.0, False, False), (2, 1.0, True, False)])
    ep2 = (0, [(1, 0.0, False, False), (2, 0.0, True, False)])
    Q, _ = train(FakeEnv([ep, ep2], n_actions=2), 2, 1.0, 1.0, 0.0, 0.0, 1.0, rng())
    # Sau ep1: Q[1,1] = 1. Ở ep2, action thực tế tại state 1 là 0 (Q[1,0]=0)
    # nhưng Q[0,0] vẫn = max_a' Q[1,a'] = 1 -> đúng bản chất off-policy.
    assert Q[1, 1] == 1.0 and Q[1, 0] == 0.0
    assert Q[0, 0] == 1.0


# Terminal: terminated không bootstrap, truncated vẫn bootstrap
def test_terminated_no_bootstrap_truncated_bootstraps():
    build = (1, [(2, 1.0, True, False)])            # Q[1] = 1 (alpha=1)
    trunc = (0, [(1, 0.0, False, True)])            # Q[0] = gamma*Q[1] = 0.9
    Q, _ = train(FakeEnv([build, trunc]), 2, 1.0, 0.9, 0.0, 0.0, 1.0, rng())
    assert Q[0, 0] == pytest.approx(0.9)

    term = (0, [(1, 0.0, True, False)])             # terminated: target = r = 0
    Q, _ = train(FakeEnv([build, trunc, term]), 3, 1.0, 0.9, 0.0, 0.0, 1.0, rng())
    assert Q[0, 0] == 0.0


# Edge: epsilon giảm sau mỗi episode và chạm sàn eps_min
def test_epsilon_decays_after_each_episode(monkeypatch):
    seen_eps = []

    def fake_greedy(Q, state, epsilon, r):
        seen_eps.append(epsilon)
        return 0

    monkeypatch.setattr(C, "epsilon_greedy", fake_greedy)
    ep = (0, [(2, 1.0, True, False)])
    train(FakeEnv([ep] * 4), 4, 0.1, 0.99, 1.0, 0.01, 0.1, rng())
    assert seen_eps == pytest.approx([1.0, 0.1, 0.01, 0.01])


# Failure: tham số ngoài miền
@pytest.mark.parametrize("kwargs", [
    {"n_episodes": 0},
    {"alpha": -0.1}, {"alpha": 1.1},
    {"gamma": -0.1}, {"gamma": 1.1},
    {"eps_start": 1.1}, {"eps_min": -0.1},
    {"eps_start": 0.1, "eps_min": 0.2},
    {"eps_decay": 1.1},
])
def test_invalid_params(kwargs):
    params = dict(n_episodes=1, alpha=0.1, gamma=0.99,
                  eps_start=1.0, eps_min=0.01, eps_decay=0.9995)
    params.update(kwargs)
    env = FakeEnv([(0, [(2, 1.0, True, False)])])
    with pytest.raises(ValueError):
        train(env, rng=rng(), **params)


def test_evaluate_policy_bad_shape():
    with pytest.raises(ValueError):
        evaluate_policy(np.zeros((4, 4)), False, n_episodes=1)


# Integration: FrozenLake thật, huấn luyện ngắn
def test_train_on_real_frozenlake():
    env = C.make_env(False)
    r = C.set_seed(env, C.SEED)
    Q, rewards = train(env, 500, C.ALPHA, C.GAMMA,
                       C.EPS_START, C.EPS_MIN, C.EPS_DECAY, r)
    env.close()
    assert Q.shape == (16, 4) and np.isfinite(Q).all()
    assert len(rewards) == 500 and set(rewards.tolist()) <= {0.0, 1.0}
    metrics = evaluate_policy(Q, False, n_episodes=100)
    assert set(metrics) == {"mean_reward", "success_rate", "mean_steps"}
    assert 0.0 <= metrics["success_rate"] <= 1.0
