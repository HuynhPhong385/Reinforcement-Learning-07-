"""Chạy lại baseline ngẫu nhiên của TV1, không train Q-learning/SARSA."""
import csv
from pathlib import Path
import sys

import gymnasium
import numpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import common_config as C


def main():
    rows = []
    episodes = 2000
    for name, slippery in C.EXPERIMENTS.items():
        env = C.make_env(slippery)
        wins = 0
        try:
            C.set_seed(env, C.SEED)
            for _ in range(episodes):
                env.reset()
                done = False
                while not done:
                    _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                    done = terminated or truncated
                wins += reward > 0
        finally:
            env.close()
        rows.append(dict(algorithm="random", experiment=name, is_slippery=slippery,
                         env_id=C.ENV_ID, map_name=C.MAP_NAME, max_steps=C.MAX_STEPS,
                         seed=C.SEED, episodes=episodes, wins=wins,
                         success_rate=wins/episodes, gymnasium=gymnasium.__version__,
                         numpy=numpy.__version__))
        print(f"{name}: {wins}/{episodes} = {wins/episodes:.2%}")
    out = ROOT / "results" / "tv6" / "random_baseline_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
