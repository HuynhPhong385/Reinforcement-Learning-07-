# Lab 2 - FrozenLake (phần TV1)

## Chạy
    pip install -r requirements.txt
    jupyter notebook environment_setup.ipynb
    python run_lab2.py [--all-seeds]

## Cấu hình thí nghiệm (nguồn chuẩn: common/common_config.py)
| Tham số | Giá trị |
|---|---|
| Map | 4x4 |
| is_slippery | False (cơ sở) và True |
| Max steps / episode | 100 |
| Episodes huấn luyện | 20 000 |
| alpha / gamma | 0.1 / 0.99 |
| epsilon: đầu / min / decay | 1.0 / 0.01 / 0.9995 mỗi episode |
| Seed mặc định / nhiều seeds | 42 / 0-4 |
| Đánh giá | greedy, 1 000 episodes, seed 10000 |

Đây là giá trị khởi đầu do TV1 đề xuất, nhóm cần thống nhất trước khi chạy chính thức.

## Quy ước cho TV2, TV3
- Hàm: `train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, rng) -> (Q, rewards)`
- Đặt tại `q_learning/q_learning.py` và `sarsa/sarsa.py`; thư mục chạy là `Lab2/`.
- Dùng `epsilon_greedy` và `decay_epsilon` trong common_config.
- Trong `train` chỉ gọi `env.reset()` (không truyền seed lại).
- `terminated`: không cộng giá trị state kế tiếp. `truncated` (hết bước): vẫn bootstrap.
- `rewards` là tổng reward không chiết khấu của từng episode.

## Checklist kiểm thử
- [x] Môi trường khởi tạo được, 16 state, 4 action
- [x] Reward và xác suất chuyển trạng thái đã kiểm tra trong notebook
- [x] Notebook TV1 chạy lại được từ đầu
- [ ] Có q_learning.py (TV2) đúng giao diện
- [ ] Có sarsa.py (TV3) đúng giao diện
- [ ] `python run_lab2.py --all-seeds` chạy hết, sinh CSV
- [ ] Cùng seed, chạy 2 lần cho cùng kết quả
- [ ] Tích hợp notebook đánh giá (TV4, TV5, TV7)
