# TV5: script chạy thí nghiệm thật -> results/vi_summary.csv,
# results/vi_convergence.png, results/sample_size_study.csv +
# results/sample_size_study.png, results/model_<config>.npz (cho TV6).
#
# Mọi con số trong báo cáo TV5 đều sinh từ lần chạy này, không nhập tay.
# Cách chạy (từ Lab1/model_based):
#   python run_tv5_experiments.py
#   python run_tv5_experiments.py --data data/transitions_mixed.npz --eval-episodes 100

import argparse
import csv
import sys
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "discretization"))
from discretization import load_transitions  # noqa: E402

from model_estimation import estimate_model  # noqa: E402
from value_iteration import DEFAULT_GAMMA, DEFAULT_THETA, value_iteration  # noqa: E402

HERE = Path(__file__).parent
SEED = 42


def evaluate_policy(disc, policy, n_episodes=100, seed0=1000):
    """Chạy policy đã học trên CartPole thật (action = policy[disc(obs)]).

    Dùng seed 1000.. để khác luồng seed 42 đã dùng thu thập dữ liệu của TV4.
    """
    env = gym.make("CartPole-v1")
    lengths = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        done, length = False, 0
        while not done:
            obs, _, terminated, truncated, _ = env.step(int(policy[disc(obs)]))
            done, length = terminated or truncated, length + 1
        lengths.append(length)
    env.close()
    lengths = np.array(lengths)
    return dict(mean=float(lengths.mean()), median=float(np.median(lengths)),
                max=int(lengths.max()), frac500=float(np.mean(lengths == 500)))


def main():
    ap = argparse.ArgumentParser(description="TV5: estimate model + Value Iteration + sample-size study")
    ap.add_argument("--data", default=str(HERE / "data" / "transitions_mixed.npz"))
    ap.add_argument("--configs", nargs="+", default=["A_6x6x6x6", "B_6x6x12x12"])
    ap.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    ap.add_argument("--max-iter", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--sample-config", default="A_6x6x6x6",
                    help="cấu hình dùng cho nghiên cứu cỡ mẫu")
    args = ap.parse_args()

    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)

    summaries, full_models = [], {}
    for cfg in args.configs:
        disc, s, a, r, s2 = load_transitions(args.data, cfg)
        t0 = time.perf_counter()
        model = estimate_model(s, a, r, s2, disc.n_states, disc.n_grid)
        res = value_iteration(model, gamma=args.gamma, theta=args.theta, max_iter=args.max_iter)
        wall = time.perf_counter() - t0

        ev = evaluate_policy(disc, res.policy, args.eval_episodes) if args.eval_episodes > 0 \
            else dict(mean=np.nan, median=np.nan, max=np.nan, frac500=np.nan)
        row = dict(
            config=cfg, bins="x".join(map(str, disc.bins)), n_grid=disc.n_grid,
            n_states=disc.n_states, n_samples=int(len(s)),
            unique_transitions=int(len(model.trans_prob)),
            pct_ge1=round(model.coverage["pct_ge1"], 2),
            pct_ge10=round(model.coverage["pct_ge10"], 2),
            median_samples_per_seen_sa=model.coverage["median_samples_per_seen_sa"],
            n_unseen_states=len(model.unseen_states),
            gamma=args.gamma, theta=args.theta, max_iter=args.max_iter,
            n_iter=res.n_iter, converged=res.converged,
            final_delta=f"{res.final_delta:.3e}", runtime_s=round(res.runtime_s, 3),
            wall_time_s=round(wall, 3),
            V_max=round(float(res.V.max()), 3),
            V_mean_nonterminal=round(float(res.V[:disc.n_grid].mean()), 3),
            policy0_pct=round(float(100 * np.mean(res.policy[:disc.n_grid] == 0)), 2),
            eval_episodes=args.eval_episodes,
            eval_mean_len=round(ev["mean"], 2), eval_median_len=ev["median"],
            eval_max_len=ev["max"], eval_frac500=round(ev["frac500"], 3),
        )
        summaries.append((row, res.delta_history))
        full_models[cfg] = (disc, s, a, r, s2, model, res)
        print(row)
        np.savez_compressed(
            results_dir / f"model_{cfg}.npz",
            V=res.V, policy=res.policy, Q=res.Q,
            trans_sa=model.trans_sa, trans_s_next=model.trans_s_next,
            trans_prob=model.trans_prob, reward_sa=model.reward_sa, seen_sa=model.seen_sa,
            gamma=args.gamma, theta=args.theta, n_states=disc.n_states,
            n_grid=disc.n_grid, terminal=disc.terminal, n_iter=res.n_iter,
            converged=res.converged, runtime_s=res.runtime_s,
        )

    with open(results_dir / "vi_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0][0]))
        w.writeheader()
        for row, _ in summaries:
            w.writerow(row)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row, hist in summaries:
        ax.plot(range(1, len(hist) + 1), hist, label=f"{row['config']} ({row['n_iter']} vòng)")
    ax.axhline(args.theta, color="gray", ls="--", label=f"theta = {args.theta:g}")
    ax.set_yscale("log"); ax.set_xlabel("Vòng lặp Value Iteration")
    ax.set_ylabel("max |V mới - V cũ|"); ax.set_title("Hội tụ của Value Iteration (TV5)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(results_dir / "vi_convergence.png", dpi=150)

    # --- Nghiên cứu cỡ mẫu: cần bao nhiêu samples để ước lượng tốt? ---
    # Lấy mẫu con ngẫu nhiên (seed 42) từ 500k thay vì tiền tố, vì file mixed
    # xếp các episode exploring-starts ở đầu — tiền tố sẽ thiên lệch độ phủ.
    disc, s, a, r, s2, model_full, res_full = full_models[args.sample_config]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(s))
    sizes = [1_000, 5_000, 10_000, 50_000, 100_000, 200_000, 500_000]
    rows = []
    for n in sizes:
        idx = np.sort(order[:n])
        m = estimate_model(s[idx], a[idx], r[idx], s2[idx], disc.n_states, disc.n_grid)
        res = value_iteration(m, gamma=args.gamma, theta=args.theta, max_iter=args.max_iter)
        agree = float(np.mean(res.policy[:disc.n_grid] == res_full.policy[:disc.n_grid]))
        row = dict(
            config=args.sample_config, n_samples=n,
            pct_ge1=round(m.coverage["pct_ge1"], 2),
            pct_ge10=round(m.coverage["pct_ge10"], 2),
            policy_agree_pct=round(100 * agree, 2),
            V_max_abs_diff=round(float(np.abs(res.V - res_full.V).max()), 4),
            V_mean_abs_diff=round(float(np.abs(res.V - res_full.V).mean()), 4),
            n_iter=res.n_iter, converged=res.converged,
            runtime_s=round(res.runtime_s, 3),
        )
        rows.append(row); print(row)

    with open(results_dir / "sample_size_study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    ns = [r["n_samples"] for r in rows]
    axes[0].plot(ns, [r["pct_ge1"] for r in rows], marker="o", label="phủ >=1 mẫu (%)")
    axes[0].plot(ns, [r["pct_ge10"] for r in rows], marker="s", label="phủ >=10 mẫu (%)")
    axes[0].set_xscale("log"); axes[0].set_xlabel("Số samples N")
    axes[0].set_title(f"Độ phủ (s,a) — {args.sample_config}"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(ns, [r["policy_agree_pct"] for r in rows], marker="o", label="policy trùng policy full (%)")
    axes[1].plot(ns, [r["V_mean_abs_diff"] for r in rows], marker="s", color="tab:red",
                 label="|V_N - V_full| trung bình")
    axes[1].set_xscale("log"); axes[1].set_xlabel("Số samples N")
    axes[1].set_title("Độ lệch so với model full 500k"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(results_dir / "sample_size_study.png", dpi=150)
    print(f"Đã ghi kết quả vào {results_dir}")


if __name__ == "__main__":
    main()
