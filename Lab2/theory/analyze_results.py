"""Tổng hợp dữ liệu thật do runner/TV4 tạo, không phát sinh dữ liệu train."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WINDOW = 500
ALGORITHMS = {"q_learning", "sarsa"}


def read_rows(path, decay=False):
    """Kiểm tra trường và miền giá trị; chuẩn hóa schema TV1/TV4."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    rows, seen = [], set()
    for r in raw:
        alg = r["algorithm"].lower().replace("-", "_")
        exp = r.get("experiment") or r["environment"]
        if alg not in ALGORITHMS or exp not in {"deterministic", "slippery"}:
            raise ValueError(f"{path.name}: thuật toán/môi trường không hợp lệ")
        slippery = r["is_slippery"].strip().lower()
        if slippery != str(exp == "slippery").lower():
            raise ValueError(f"{path.name}: is_slippery không khớp environment")
        seed, episodes = int(r["seed"]), int(r["episodes"])
        params = tuple(float(r[k]) for k in ("alpha", "gamma", "eps_start", "eps_min", "eps_decay"))
        if episodes < 1 or not all(math.isfinite(v) for v in params):
            raise ValueError(f"{path.name}: cấu hình không hợp lệ")
        p = "evaluation_" if decay else ""
        success, reward, steps = (float(r[p + k]) for k in ("success_rate", "mean_reward", "mean_steps"))
        if not (0 <= success <= 1 and 0 <= reward <= 1 and math.isclose(success, reward, abs_tol=1e-9) and 1 <= steps <= 100):
            raise ValueError(f"{path.name}: metric không phù hợp FrozenLake mặc định")
        key = (alg, exp, seed, episodes, params)
        if key in seen:
            raise ValueError(f"{path.name}: dòng trùng {key}")
        seen.add(key)
        tag = f"{alg}_{exp}" + (f"_decay{params[-1]}" if decay else "") + f"_seed{seed}"
        arr_path = path.parent / f"rewards_{tag}.npy"
        first = last = None
        if arr_path.exists():
            arr = np.load(arr_path, allow_pickle=False)
            if arr.shape != (episodes,) or not np.isin(arr, [0, 1]).all():
                raise ValueError(f"{arr_path.name}: reward không hợp lệ")
            if episodes >= WINDOW:
                first, last = float(arr[:WINDOW].mean()), float(arr[-WINDOW:].mean())
        rows.append(dict(alg=alg, exp=exp, seed=seed, episodes=episodes,
                         params=params, success=success, steps=steps,
                         first=first, last=last))
    return rows


def fmt(v):
    return "N/A" if v is None else f"{100*v:.2f}%"


def summarize(path, decay=False):
    lines = [f"## {path.relative_to(ROOT).as_posix()}", ""]
    rows = read_rows(path, decay)
    if not rows:
        return lines + ["CHƯA CÓ dữ liệu hoặc CSV rỗng.", ""]
    lines += ["| Thuật toán | Môi trường | Seed | Episodes | α/γ/ε0/εmin/decay | Eval win | Mean steps | Train đầu 500 | Train cuối 500 | Δ train (đpt) |",
              "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    groups = {}
    for r in rows:
        params = "/".join(map(str, r["params"]))
        change = "N/A" if r["first"] is None else f'{100*(r["last"]-r["first"]):+.2f}'
        lines.append(f'| {r["alg"]} | {r["exp"]} | {r["seed"]} | {r["episodes"]} | {params} | {fmt(r["success"])} | {r["steps"]:.2f} | {fmt(r["first"])} | {fmt(r["last"])} | {change} |')
        key = (r["exp"], r["episodes"], r["params"])
        groups.setdefault(key, {}).setdefault(r["alg"], {})[r["seed"]] = r["success"]
    lines += ["", "### So sánh theo seed chung, cùng cấu hình", ""]
    for (exp, n, params), algs in sorted(groups.items()):
        q, s = algs.get("q_learning", {}), algs.get("sarsa", {})
        seeds = sorted(q.keys() & s.keys())
        lines.append(f"- {exp}, {n} episodes, tham số {params}:")
        if not seeds:
            lines.append("  - CHƯA ĐỦ cặp thuật toán cùng seed.")
            continue
        for label, values in (("Q-learning", q), ("SARSA", s)):
            subset = [values[k] for k in seeds]
            sd = "N/A" if len(subset) == 1 else f"{100*stdev(subset):.2f} đpt"
            lines.append(f"  - {label}: mean {fmt(mean(subset))}, sample SD {sd}.")
        diff = mean([s[k]-q[k] for k in seeds])
        lines.append(f"  - Seed chung {seeds}; SARSA − Q-learning: {100*diff:+.2f} đpt; seed không ghép cặp {sorted(q.keys() ^ s.keys())}.")
    return lines + [""]


def main():
    lines = ["# TV6 — Tổng hợp tự động từ dữ liệu thật", "",
             "N/A = thiếu NPY hoặc chưa đủ 500 episode. Không phải dữ liệu giả.",
             "Cần xác nhận map, max steps, eval seed/episodes và phiên bản thư viện từ nhóm; CSV runner không ghi đủ metadata. Không kết luận độ an toàn từ success rate.", ""]
    for path, decay in [
        (RESULTS / "experiment_results_seed42.csv", False),
        (RESULTS / "experiment_results.csv", False),
        (RESULTS / "tv4_epsilon" / "tv4_epsilon_decay_results.csv", True),
    ]:
        lines.extend(summarize(path, decay))
    out = RESULTS / "tv6" / "experiment_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
