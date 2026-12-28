# Lab 2 — Single-Agent Reinforcement Learning: Q-learning và SARSA trên FrozenLake

## 1. Giới thiệu dự án

**Lab 2** thực hành Chương 2 về Temporal Difference Learning với môi trường **FrozenLake** của Gymnasium.

- **Bài 1:** Q-learning (Off-policy TD Control).
- **Bài 2:** SARSA (On-policy), so sánh với Q-learning.

**Bài toán:** tìm đường từ START đến GOAL mà không rơi xuống lỗ.

```text
FrozenLake → Q-table = 0 → ε-greedy → (s, a, r, s') → Cập nhật Q
          → Lặp nhiều episode → Đánh giá policy greedy → So sánh
```

---

## 2. Mục tiêu thực hiện

- Biểu diễn bài toán RL bằng Q-table.
- Nắm vững ε-greedy exploration.
- Phân biệt On-policy và Off-policy.
- Hiểu bản chất Temporal Difference Learning.
- Vẽ learning curve, thử epsilon decay và `is_slippery=True`.
- Tạo nền tảng để học Deep Q-Learning.

---

## 3. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình |
| Gymnasium | Môi trường FrozenLake |
| NumPy | Q-table và tính toán |
| Matplotlib | Vẽ learning curve |
| Jupyter Notebook | Thực hành, trình bày |
| Pytest | Kiểm thử |

---

## 4. Môi trường và cấu hình

| Thành phần | Mô tả |
|---|---|
| State space | Rời rạc, 16 ô (map 4x4) |
| Action space | 0 Trái, 1 Xuống, 2 Phải, 3 Lên |
| Reward | +1 khi đến đích, còn lại 0 |
| Tính chất | `is_slippery=True`: ngẫu nhiên; `False`: tất định (dùng làm cơ sở) |

| Tham số (trong `common_config.py`) | Giá trị |
|---|---|
| Max steps / episodes | 100 / 20 000 |
| alpha / gamma | 0.1 / 0.99 |
| epsilon đầu / min / decay | 1.0 / 0.01 / 0.9995 |
| Seed / nhiều seeds | 42 / 0-4 |
| Đánh giá | greedy, 1 000 episodes, seed 10000 |

Ví dụ: state 14, action Phải, không trơn → state 15, reward 1, kết thúc.

---

## 5. Cấu trúc thư mục

Mục có dấu (*) chưa được ghép.

```text
Lab2/
├── common/common_config.py
├── q_learning/        (*) q_learning.py, q_learning.ipynb
├── sarsa/             (*) sarsa.py, sarsa.ipynb
├── experiments/       (*) exploration_, reproducibility_experiments.ipynb
├── evaluation/        (*) comparison_evaluation.ipynb
├── theory/            (*) theory_analysis.md
├── results/           (*) experiment_results.csv
├── tests/test_common.py
├── environment_setup.ipynb
├── run_lab2.py, conftest.py, requirements.txt
└── README.md, REVIEW.md, AI-usage.md
```

Luồng xử lý: `common_config.py` → `q_learning.py`, `sarsa.py` → `run_lab2.py` → `results/`

---

## 6. Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

---

## 7. Hướng dẫn chạy chương trình

Chạy các lệnh từ thư mục `Lab2/`.

```bash
jupyter notebook environment_setup.ipynb   # khảo sát môi trường
python run_lab2.py                         # huấn luyện và đánh giá
python run_lab2.py --all-seeds             # chạy nhiều seeds
python -m pytest -q                        # kiểm thử
```

`run_lab2.py` sẽ bỏ qua thuật toán chưa có file.

- `python run_lab2.py` ghi `results/experiment_results_seed42.csv`.
- `python run_lab2.py --all-seeds` ghi `results/experiment_results.csv`.

**Notebook trong thư mục con** (`q_learning/`, `sarsa/`, `experiments/`, `evaluation/`): thêm vào ô đầu tiên

```python
import sys; sys.path.insert(0, "..")
from common import common_config as C
```

**TV4 thử epsilon decay khác:** `run_lab2.py` chỉ dùng `EPS_DECAY` chung, nên gọi trực tiếp `train(...)` với giá trị `eps_decay` cần thử.

**Quy ước cho TV2, TV3**

```python
train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, rng) -> (Q, rewards)
```

- Trong `train` chỉ gọi `env.reset()`, không truyền seed lại.
- `terminated`: không bootstrap. `truncated`: vẫn bootstrap.
- `rewards`: tổng reward không chiết khấu của mỗi episode.

---

## 8. Ánh xạ nội dung bài thực hành với mã nguồn

| Nội dung | File | Trạng thái |
|---|---|---|
| Khởi tạo môi trường | `environment_setup.ipynb`, `common/common_config.py` | Đã có |
| ε-greedy, đánh giá policy | `common/common_config.py` | Đã có |
| Q-learning | `q_learning/` | Chưa ghép |
| SARSA | `sarsa/` | Chưa ghép |
| Epsilon decay, nhiều seeds | `experiments/` | Chưa ghép |
| Learning curve, so sánh | `evaluation/` | Chưa ghép |
| 5 câu hỏi lý thuyết | `theory/` | Chưa ghép |

---

## 9. Phân công thành viên

| Thành viên | Nhiệm vụ chính |
|---|---|
| TV1 | Môi trường, quy ước chung, tích hợp |
| TV2 | Q-learning |
| TV3 | SARSA |
| TV4 | ε-greedy và epsilon decay |
| TV5 | Đánh giá, learning curve, `is_slippery=True` |
| TV6 | Phân tích TD Learning, báo cáo lý thuyết |
| TV7 | Nhiều seeds, độ ổn định, tính tái lập |

---

## 10. Kế hoạch (phần TV1)

| Module | Mốc | Kiểm tra |
|---|---|---|
| `make_env`, `set_seed` | Môi trường chạy được | notebook, test kích thước |
| `epsilon_greedy`, `decay_epsilon` | Thống nhất chọn action | normal, edge, random, failure |
| `evaluate_policy` | Đánh giá chung | failure test |
| `run_lab2.py` | Ghép TV2, TV3 | integration test (train giả) |

**Rủi ro:** lệch giao diện giữa các phần; reward thưa nên học chậm; `is_slippery=True` làm kết quả dao động; khác phiên bản thư viện.

---

## 11. Kết quả và hạn chế

**Đã có:** agent ngẫu nhiên (2 000 episodes, seed 42) đến đích 1.35% (không trơn), 1.80% (trơn).

**Chưa có:** kết quả Q-learning, SARSA, learning curve.

**Hạn chế:** tham số cần cả nhóm xác nhận; chưa kiểm thử với code thật của TV2, TV3.

**Chỉ số đánh giá:** success rate, mean reward, mean steps. **Cải tiến:** khoá chính xác phiên bản thư viện, thử map 8x8.

### Checklist kiểm thử

- [x] Môi trường: 16 state, 4 action
- [x] Unit test, smoke run, notebook chạy từ đầu
- [ ] Ghép `q_learning.py`, `sarsa.py`
- [ ] `run_lab2.py --all-seeds` sinh CSV
- [ ] Cùng seed cho cùng kết quả

---

## 12. Tài liệu tham khảo

- Đề thực hành Chương 2, PhD Nguyễn Thị Khánh Tiên
- Gymnasium Documentation — FrozenLake
