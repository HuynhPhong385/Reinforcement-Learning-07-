import os
import numpy as np
import gymnasium as gym

CFG = dict(map_name="4x4", episodes=10_000, max_steps=100, alpha=0.1, gamma=0.99,
           eps_start=1.0, eps_min=0.01, eval_episodes=1000, seeds=list(range(10)))
DECAYS = {"nhanh (0.99)": 0.99, "vua (0.999)": 0.999, "cham (0.9995)": 0.9995}
ALGOS = ["Q-learning", "SARSA"]

def make_env(slippery):
    return gym.make("FrozenLake-v1", map_name=CFG["map_name"], is_slippery=slippery,
                    max_episode_steps=CFG["max_steps"])

def choose(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    q = Q[s]
    m = max(q)
    best = [a for a in range(4) if q[a] == m]      # pha hoa ngau nhien
    return best[int(rng.integers(len(best)))] if len(best) > 1 else best[0]

def train(algo, seed, decay, slippery=True):
    env, rng = make_env(slippery), np.random.default_rng(seed)
    n = CFG["episodes"]
    Q = [[0.0] * 4 for _ in range(env.observation_space.n)]
    rew, length, hole = np.zeros(n), np.zeros(n), np.zeros(n)
    alpha, gamma, eps = CFG["alpha"], CFG["gamma"], CFG["eps_start"]
    s, _ = env.reset(seed=seed)
    for ep in range(n):
        if ep:
            s, _ = env.reset()
        a = choose(Q, s, eps, rng)
        done = False
        while not done:
            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc

            if algo == "SARSA":
                a2 = choose(Q, s2, eps, rng)
                nxt = 0.0 if term else Q[s2][a2]
            else:
                nxt = 0.0 if term else max(Q[s2])
            Q[s][a] += alpha * (r + gamma * nxt - Q[s][a])
            s = s2
            if not done:
                a = a2 if algo == "SARSA" else choose(Q, s, eps, rng)
            rew[ep] += r
            length[ep] += 1
        hole[ep] = float(term and r == 0)
        eps = max(CFG["eps_min"], eps * decay)
    return np.array(Q), rew, length, hole

def evaluate(Q, seed, slippery=True):
    env = make_env(slippery)
    n = CFG["eval_episodes"]
    s, _ = env.reset(seed=10_000 + seed)
    win = hole = timeout = steps_win = 0
    for ep in range(n):
        if ep:
            s, _ = env.reset()
        k = 0
        while True:
            s, r, term, trunc, _ = env.step(int(np.argmax(Q[s])))
            k += 1
            if term or trunc:
                break
        if r > 0:
            win += 1; steps_win += k
        elif term:
            hole += 1
        else:
            timeout += 1
    return dict(win=win / n, hole=hole / n, timeout=timeout / n,
                steps_win=steps_win / win if win else np.nan)

def run_all(path="../results/tv5_runs.npz"):
    out = dict(np.load(path)) if os.path.exists(path) else {}
    jobs = [(True, d) for d in DECAYS] + [(False, "vua (0.999)")]
    for slip, d in jobs:
        for algo in ALGOS:
            key = f"{algo}|{d}|{int(slip)}"
            if key + "|Q" in out:
                continue
            res = [train(algo, s, DECAYS[d], slip) for s in CFG["seeds"]]
            for name, i in (("Q", 0), ("rew", 1), ("len", 2), ("hole", 3)):
                out[f"{key}|{name}"] = np.stack([x[i] for x in res])
            np.savez_compressed(path, **out)
            print("xong", key, flush=True)
    return out
