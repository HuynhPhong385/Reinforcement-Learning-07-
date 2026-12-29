# TV6 — Tổng hợp tự động từ dữ liệu thật

N/A = thiếu NPY hoặc chưa đủ 500 episode. Không phải dữ liệu giả.
Cần xác nhận map, max steps, eval seed/episodes và phiên bản thư viện từ nhóm; CSV runner không ghi đủ metadata. Không kết luận độ an toàn từ success rate.

## results/experiment_results_seed42.csv

| Thuật toán | Môi trường | Seed | Episodes | α/γ/ε0/εmin/decay | Eval win | Mean steps | Train đầu 500 | Train cuối 500 | Δ train (đpt) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| q_learning | deterministic | 42 | 20000 | 0.1/0.99/1.0/0.01/0.9995 | 100.00% | 6.00 | N/A | N/A | N/A |
| sarsa | deterministic | 42 | 20000 | 0.1/0.99/1.0/0.01/0.9995 | 100.00% | 6.00 | N/A | N/A | N/A |
| q_learning | slippery | 42 | 20000 | 0.1/0.99/1.0/0.01/0.9995 | 76.30% | 46.18 | N/A | N/A | N/A |
| sarsa | slippery | 42 | 20000 | 0.1/0.99/1.0/0.01/0.9995 | 76.80% | 45.19 | N/A | N/A | N/A |

### So sánh theo seed chung, cùng cấu hình

- deterministic, 20000 episodes, tham số (0.1, 0.99, 1.0, 0.01, 0.9995):
  - Q-learning: mean 100.00%, sample SD N/A.
  - SARSA: mean 100.00%, sample SD N/A.
  - Seed chung [42]; SARSA − Q-learning: +0.00 đpt; seed không ghép cặp [].
- slippery, 20000 episodes, tham số (0.1, 0.99, 1.0, 0.01, 0.9995):
  - Q-learning: mean 76.30%, sample SD N/A.
  - SARSA: mean 76.80%, sample SD N/A.
  - Seed chung [42]; SARSA − Q-learning: +0.50 đpt; seed không ghép cặp [].

## results/experiment_results.csv

CHƯA CÓ dữ liệu hoặc CSV rỗng.

## results/tv4_epsilon/tv4_epsilon_decay_results.csv

CHƯA CÓ dữ liệu hoặc CSV rỗng.
