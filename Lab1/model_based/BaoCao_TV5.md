# Lab 1 – TV5: Ước lượng Model-Based MDP và Value Iteration

## 1. Đầu vào từ TV4

- Hàm rời rạc hóa `Discretizer` và `load_transitions(path, config)` trong
  `../discretization/discretization.py` (chép nguyên vẹn từ TV4 vào repo để dùng chung).
- Dữ liệu `data/transitions_mixed.npz`: 500.000 transitions, seed 42, 50% exploring starts.
- Quy ước: `n_states = n_grid + 1` với một trạng thái hấp thụ `terminal = n_grid`
  (TV4 đã gán khi `terminated`); `truncated` (đủ 500 bước) **không** coi là terminal.

## 2. Phương pháp ước lượng (`model_estimation.py`)

Với mỗi cặp `(s,a)` đã quan sát:

- `P̂(s'|s,a) = count(s,a,s') / count(s,a)` — đếm vector hóa bằng `np.unique` trên khóa
  đã mã hóa `((s*2+a)*n_states + s')`.
- `R̂(s,a)` = reward trung bình của các mẫu thuộc `(s,a)` (CartPole luôn +1 nên `R̂ = 1,0`).

Đầu ra giữ đúng contract TV5 → TV6: `P_hat[(s,a)][s_next] = prob`, `R_hat[(s,a)]`,
kèm mảng sparse (`trans_sa`, `trans_s_next`, `trans_prob`, `reward_sa`, `seen_sa`)
để Value Iteration tính bằng `np.bincount`. Kiểm tra nội bộ: `Σ_s' P̂(s'|s,a) = 1`
cho mọi cặp đã thăm (sai số lớn nhất 1,1e-16 trên dữ liệu thật).

### Xử lý cặp `(s,a)` chưa có mẫu

**Không bịa xác suất.** Cặp chưa quan sát vắng mặt trong `P_hat`/`R_hat`; Value Iteration
loại action đó khỏi phép `max` (`Q = -inf`, quy ước "exclude") nên policy không bao giờ
chọn hành động chưa từng thấy. State mà cả hai action đều unseen giữ `V(s) = 0`,
policy mặc định 0, và được liệt kê trong `unseen_states`:

- Cấu hình A: 0 state unseen (phủ 100%).
- Cấu hình B: 2 state unseen hoàn toàn; 49/10.368 cặp (0,47%) chưa có mẫu nào.

### Trạng thái hấp thụ

`V[terminal] ≡ 0` cố định trong mọi vòng lặp. Chuyển tiếp rơi xuống terminal vẫn tính vào
`P̂/R̂` bình thường (reward của bước cuối vẫn +1, `γ·V[terminal] = 0`); terminal không
bao giờ xuất hiện làm state nguồn (module raise `ValueError` nếu có).

## 3. Cài đặt Value Iteration (`value_iteration.py`)

`V_new(s) = max_a Σ_s' P̂(s'|s,a)[R̂(s,a) + γV_old(s')]`, `γ = 0.99`, dừng khi
`max|ΔV| < θ = 1e-4` (chạm `max_iter` thì `converged=False`, báo rõ — không coi là hội tụ).
Bản sparse bằng numpy: chi phí mỗi vòng tỉ lệ số bộ ba `(s,a,s')` khác nhau đã quan sát
(A: 18.870; B: 54.704), không dựng ma trận đặc `|S|²|A|`. Kết quả trả về `V`, `policy`,
`Q`, số vòng lặp, `final_delta`, `runtime_s` đo bằng `time.perf_counter()` để TV6
so sánh với Policy Iteration trên cùng model.

## 4. Kết quả thực nghiệm (số liệu thật từ `run_tv5_experiments.py`)

Nguồn: `results/vi_summary.csv`, chạy trên máy hiện tại với
gymnasium 1.4.0, numpy 2.5.4, matplotlib 3.11.2. Đánh giá policy: 100 episode
CartPole thật, seed 1000–1099.

| Cấu hình | States | Phủ ≥1 | Phủ ≥10 | Median mẫu/(s,a) | Vòng VI | Thời gian VI | V_max | Đánh giá thật (bước/episode) |
|---|---|---|---|---|---|---|---|---|
| A_6x6x6x6 | 1.297 | 100,00% | 98,26% | 79 | 450 | 0,042 s | 56,33 | TB 197,77 · median 191,5 · max 265 |
| B_6x6x12x12 | 5.185 | 99,53% | 74,17% | 19 | 918 | 0,263 s | 99,99 | TB 440,74 · median 481 · max 500 · đạt 500 ở 49% |

Độ phủ khớp đúng số TV4 đã công bố cho bộ `mixed`. Biểu đồ hội tụ: `results/vi_convergence.png`
(delta giảm tuyến tính theo log số vòng, A hội tụ sau 450 vòng, B sau 918 vòng ở cùng `θ`).
Policy của B giữ thăng bằng trung bình 440,74 bước so với Random Agent khoảng 22 bước
(báo cáo TV3) — phần so sánh chính thức thuộc TV6. Model đã nghiệm thu (`V`, `policy`,
mảng sparse) lưu trong `results/model_<config>.npz`.

### Cần bao nhiêu samples? (`results/sample_size_study.csv`)

Mẫu con lấy ngẫu nhiên (seed 42) từ 500k của cấu hình A — không lấy tiền tố, vì file
`mixed` xếp các episode exploring-starts lên đầu nên tiền tố thiên lệch độ phủ:

| N | Phủ ≥1 | Phủ ≥10 | Policy trùng policy full | \|V_N − V_full\| TB |
|---|---|---|---|---|
| 1.000 | 19,71% | 0,62% | 49,15% | 31,31 |
| 5.000 | 54,32% | 2,66% | 50,23% | 41,08 |
| 10.000 | 72,72% | 3,86% | 56,02% | 42,79 |
| 50.000 | 96,14% | 43,21% | 83,18% | 14,39 |
| 100.000 | 99,07% | 68,98% | 91,82% | 3,32 |
| 200.000 | 99,85% | 86,11% | 97,15% | 1,68 |
| 500.000 | 100,00% | 98,26% | 100,00% | 0,00 |

## 5. Trả lời câu hỏi phụ trách

**Cần bao nhiêu samples để ước lượng tốt?**
Dưới ~10.000 mẫu trên cấu hình A, policy trùng policy full chỉ ở mức ~50% (ngang ngẫu nhiên
vì chỉ có 2 action) — chưa đáng tin. Từ 50.000 mẫu (phủ 96,14%) policy trùng 83,18%,
tới 200.000 mẫu là 97,15% và độ lệch V trung bình còn 1,68. Với cấu hình B gấp 4 lần số ô,
cùng 500.000 mẫu mà median chỉ còn 19 mẫu/(s,a) và vẫn còn cặp unseen — số mẫu cần tỉ lệ
với số trạng thái. Đây là kết quả thực nghiệm trên dữ liệu `mixed` của TV4, không phải hằng số phổ quát.

**Model ước lượng có chính xác không?**
Model là xấp xỉ hai lớp: (1) *thống kê* — sai số giảm khi N tăng nhưng không về 0 tuyệt đối
với dữ liệu hữu hạn; (2) *rời rạc hóa* — các state liên tục trong cùng một ô có chuyển tiếp
khác nhau nên `P̂` là trung bình chuyển tiếp trong ô theo phân phối mẫu đã thu, và tính
Markov chỉ còn xấp xỉ. Bằng chứng thực nghiệm: policy suy từ model B đạt trung bình
440,74 bước/episode trên môi trường thật, tức model đủ tốt để ra quyết định —
chứ không khẳng định từng phần tử `P̂` là đúng.

**DP có cần environment model không?**
Có. Value/Policy Iteration lập kế hoạch *trên model*: mọi phép cập nhật đều cần
`P(s'|s,a)` và `R(s,a)` cho mọi `(s,a)`. CartPole thật không có P/R dạng bảng
(state liên tục), nên phải ước lượng `P̂/R̂` từ samples trước — đó là toàn bộ phần việc TV5.
Không có model đã ước lượng thì không áp dụng được DP, chỉ còn phương pháp model-free
(ngoài phạm vi Lab 1).

**Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?**
Vì Bellman backup cần kỳ vọng `Σ_s' P(s'|s,a)[R(s,a) + γV(s')]` cho từng cặp (s,a).
Dữ liệu thô chỉ gồm các mẫu `(s,a,r,s')` riêng lẻ; phải tổng hợp thành `P̂/R̂` đầy đủ
(kèm quyết định tường minh cho cặp unseen) thì phép toán mới thực hiện được, lặp lại
nhiều vòng mà không cần vào lại môi trường, và TV6 dùng lại được cùng một model.

## 6. Hạn chế

- Markov chỉ xấp xỉ sau rời rạc hóa; `P̂` phụ thuộc phân phối lấy mẫu trong ô lưới.
- Cấu hình B còn 2 state unseen hoàn toàn (49 cặp (s,a) chưa mẫu).
- Mới thử một seed thu thập dữ liệu (42); nghiên cứu cỡ mẫu dùng mẫu con từ cùng một bộ dữ liệu.
- Đánh giá policy bằng 100 episode là kiểm tra bổ sung của TV5; so sánh VI/PI/Random đầy đủ thuộc TV6.

## 7. Bàn giao cho TV6 và cách chạy lại

```python
import numpy as np
d = np.load("results/model_B_6x6x12x12.npz")
V, policy = d["V"], d["policy"]          # cùng model với TV5, gamma/theta/terminal đã lưu kèm
```

```bash
# từ thư mục gốc repo
python3 -m venv .venv
.venv/bin/pip install gymnasium==1.4.0 numpy==2.5.4 matplotlib==3.11.2
# đặt transitions_mixed.npz của TV4 vào Lab1/model_based/data/
.venv/bin/python Lab1/model_based/test_tv5.py
.venv/bin/python Lab1/model_based/run_tv5_experiments.py
# mở Lab1/model_based/model_estimation.ipynb và Run All
```
