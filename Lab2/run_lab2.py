"""Tích hợp Lab 2 (TV1): huấn luyện + đánh giá Q-learning và SARSA.

Giao diện TV2 (q_learning/q_learning.py) và TV3 (sarsa/sarsa.py) phải cung cấp:

    train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, rng)
        -> (Q, rewards)      # Q: (nS, nA); rewards: độ dài n_episodes

Chạy:  python run_lab2.py            (seed mặc định -> results/experiment_results_seed42.csv)
       python run_lab2.py --all-seeds (-> results/experiment_results.csv)
"""
import argparse
import csv
import importlib
from pathlib import Path

import numpy as np

from common import common_config as C

ROOT = Path(__file__).parent
ALGOS = {"q_learning": "q_learning.q_learning", "sarsa": "sarsa.sarsa"}


def load_algorithms():
    found = {}
    for name, module in ALGOS.items():
        try:
            found[name] = importlib.import_module(module).train
        except ModuleNotFoundError as e:
            if e.name not in (module, module.split(".")[0]):
                raise
            print(f"[CHƯA CÓ] {module.replace('.', '/')}.py - bỏ qua")
    return found


def run_one(train, is_slippery, seed):
    env = C.make_env(is_slippery)
    rng = C.set_seed(env, seed)
    Q, rewards = train(env, C.N_EPISODES, C.ALPHA, C.GAMMA,
                       C.EPS_START, C.EPS_MIN, C.EPS_DECAY, rng)
    nS, nA = env.observation_space.n, env.action_space.n
    env.close()
    assert Q.shape == (nS, nA), f"Q phải có kích thước {(nS, nA)}, nhận {Q.shape}"
    assert np.isfinite(Q).all(), "Q chứa NaN/inf"
    assert len(rewards) == C.N_EPISODES, "rewards phải có đủ mỗi episode một giá trị"
    return Q, np.asarray(rewards, dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-seeds", action="store_true")
    seeds = C.SEEDS if parser.parse_args().all_seeds else [C.SEED]

    algos = load_algorithms()
    if not algos:
        print("Chưa có thuật toán nào để chạy.")
        return
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    rows = []
    for exp, slippery in C.EXPERIMENTS.items():
        for name, train in algos.items():
            for seed in seeds:
                Q, rewards = run_one(train, slippery, seed)
                tag = f"{name}_{exp}_seed{seed}"
                np.save(out / f"Q_{tag}.npy", Q)
                np.save(out / f"rewards_{tag}.npy", rewards)
                row = {"algorithm": name, "experiment": exp, "is_slippery": slippery,
                       "seed": seed, "episodes": C.N_EPISODES, "alpha": C.ALPHA,
                       "gamma": C.GAMMA, "eps_start": C.EPS_START, "eps_min": C.EPS_MIN,
                       "eps_decay": C.EPS_DECAY, **C.evaluate_policy(Q, slippery)}
                rows.append(row)
                print(f"{tag}: success_rate={row['success_rate']:.3f}")
    name = "experiment_results.csv" if len(seeds) > 1 else f"experiment_results_seed{seeds[0]}.csv"
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
