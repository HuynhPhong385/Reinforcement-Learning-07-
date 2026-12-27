# Lab 1 – TV4: Rời rạc hóa trạng thái và thu thập transitions

## 1. State của CartPole-v1

| Chiều | Ý nghĩa | Khoảng dùng để chia bins | Cách chọn |
|---|---|---|---|
| x | vị trí xe (m) | [-2.4, 2.4] | ngưỡng kết thúc episode |
| x_dot | vận tốc xe (m/s) | [-3.0, 3.0] | môi trường không chặn, nhóm tự chọn |
| theta | góc cột (rad) | [-0.2095, 0.2095] (±12°) | ngưỡng kết thúc episode |
| theta_dot | vận tốc góc (rad/s) | [-3.5, 3.5] | môi trường không chặn, nhóm tự chọn |

## 2. Phương pháp rời rạc hóa

- Mỗi chiều được chia thành các bins đều nhau, lấy chỉ số bằng `np.digitize`.
- Giá trị ngoài giới hạn được gộp vào bin đầu hoặc bin cuối (clip). NaN/inf sẽ báo lỗi.
- Bốn chỉ số được gộp thành một số nguyên theo thứ tự (x, x_dot, theta, theta_dot): `index = np.ravel_multi_index(...)`.
  Với 10 bins mỗi chiều: `index = i_x*1000 + i_xdot*100 + i_theta*10 + i_thetadot`.
- Thêm **một trạng thái hấp thụ** (`index = n_grid`) cho trường hợp thất bại, nên `n_states = n_grid + 1`.

## 3. Thu thập transitions

Policy ngẫu nhiên, seed = 42, 500.000 transitions cho mỗi bộ:

| Bộ dữ liệu | Trạng thái đầu episode | Số episodes | Độ dài trung bình |
|---|---|---|---|
| `random` | `env.reset()` | 22.343 | 22,38 bước |
| `mixed` | 50% transitions dùng exploring starts, 50% dùng `reset()` | 39.491 | 12,66 bước |

Exploring starts: chọn trạng thái đầu phân bố đều trong các khoảng ở mục 1, gán vào `env.unwrapped.state`.
Cách này chỉ làm được trong mô phỏng. Nó cần thiết vì random policy xuất phát từ `reset()` chỉ quanh quẩn gần vị trí cân bằng.

Reward giữ nguyên mặc định của Gymnasium: +1 mỗi bước, kể cả bước làm cột đổ.

## 4. Cấu hình bins và độ phủ (500.000 transitions)

"Phủ" là tỉ lệ cặp (s,a) có mẫu. Bộ nhớ là của ma trận P dạng đặc (float64).

| Cấu hình | Số ô lưới | P đặc | Phủ ≥1 (random) | Phủ ≥1 (mixed) | Phủ ≥10 (mixed) | Trung vị mẫu/(s,a) đã thăm (mixed) |
|---|---|---|---|---|---|---|
| A: 6×6×6×6 | 1.296 | 26,9 MB | 15,93% | 100% | 98,26% | 79 |
| B: 6×6×12×12 | 5.184 | 430 MB | 10,52% | 99,53% | 74,17% | 19 |
| C: 10×10×10×10 | 10.000 | 1,6 GB | 6,92% | 97,52% | 50,67% | 10 |
| D: 20×20×20×20 | 160.000 | ~410 GB | 2,14% | 46,83% | 0,53% | 1 |

Ghi chú: 10 bins cho 4 chiều là 10⁴ = 10.000 trạng thái (đề ghi "10!" là nhầm).

**Đề xuất:** dùng **B (6×6×12×12) với bộ `mixed`**. Góc và vận tốc góc được chia mịn hơn vì ảnh hưởng trực tiếp đến việc giữ thăng bằng, trong khi độ phủ vẫn cao. Nên giữ A và C để so sánh.

## 5. Trả lời câu hỏi

### Nếu tăng số bins thì điều gì xảy ra?

- Mỗi ô nhỏ hơn, các state trong cùng một ô giống nhau hơn, nên model có thể chính xác hơn.
- Số trạng thái tăng theo tích số bins. Với n bins cho cả 4 chiều là n⁴: tăng gấp đôi bins thì số trạng thái tăng 16 lần.
- Với lượng dữ liệu cố định, mỗi cặp (s,a) nhận ít mẫu hơn. Ở cấu hình D, hơn một nửa số cặp (s,a) không có mẫu nào, nên xác suất ước lượng được rất kém tin cậy.
- Tốn thêm bộ nhớ và thời gian cho mỗi vòng lặp DP.

Vì vậy, nhiều bins hơn **không tự động** cho policy tốt hơn.

### Trade-off giữa độ chính xác và chi phí tính toán là gì?

Bins thô thì tính nhanh, cần ít dữ liệu, nhưng gộp những state cần hành động khác nhau vào một ô. Bins mịn thì giảm sai số rời rạc hóa, nhưng cần nhiều samples, bộ nhớ và thời gian hơn.

Một bước Value Iteration với P đặc tốn O(|S|²|A|). Nếu chỉ lưu các chuyển tiếp đã quan sát (sparse) thì chi phí tỉ lệ với số bộ (s,a,s') khác nhau. Cách dung hòa là chia mịn những chiều quan trọng và chia thô những chiều còn lại.

## 6. Hạn chế

- Sau khi rời rạc hóa, tính Markov chỉ còn là xấp xỉ: hai state trong cùng một ô có thể đi tới các ô khác nhau.
- P̂ phụ thuộc vào cách lấy mẫu (phân bố state bên trong mỗi ô).
- Giới hạn vận tốc là do nhóm chọn. Trong bộ `mixed`, 2,76% mẫu có x_dot và 0,70% mẫu có theta_dot vượt giới hạn và bị clip.
- Mới thử một seed.

## 7. Bàn giao cho TV5, TV6

```python
from discretization import load_transitions
disc, s, a, r, s2 = load_transitions("data/transitions_mixed.npz", "B_6x6x12x12")
# disc.n_states = 5185 ; disc.terminal = 5184 ; a thuộc {0,1}
# Khi chạy policy trên môi trường:  action = policy[disc(obs)]
```

- Mảng P, R, V có kích thước theo `disc.n_states`.
- Giữ `V[disc.terminal] = 0`.
- `truncated` (đủ 500 bước) không được coi là terminal.
- Cặp (s,a) chưa có mẫu do TV5 quyết định cách xử lý và ghi vào báo cáo.
- Nên lưu P dạng sparse.

## 8. Cách chạy lại

```bash
pip install gymnasium numpy matplotlib
python discretization.py
```

Phiên bản đã dùng: gymnasium 1.4.0, numpy 2.5.4, matplotlib 3.11.2.
