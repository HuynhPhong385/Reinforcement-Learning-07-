# TV6 — Checklist rà soát thuật toán TD Learning

**Ngày kiểm tra:** 29/12/2026  
**Git commit của nhóm:** `6a4ae60`  
**Phạm vi:** Q-learning, SARSA, cấu hình chung và kết quả thực nghiệm.

## 1. Quy ước đánh giá

- PASS: Đáp ứng yêu cầu trong phạm vi rà soát hoặc kiểm thử.
- WARNING: Có điểm cần cải thiện nhưng không ảnh hưởng đến cấu hình thực nghiệm hiện tại.
- PENDING: Chưa đủ dữ liệu hoặc chưa nhận sản phẩm từ thành viên phụ trách.

## 2. Kiểm tra cấu hình và hàm dùng chung

| ID | Hạng mục | Kết quả |
|---|---|---|
| C01 | FrozenLake-v1, map 4×4 | PASS |
| C02 | Q-table kích thước 16×4 | PASS |
| C03 | Sử dụng epsilon-greedy chung | PASS |
| C04 | Epsilon decay có giới hạn tối thiểu | PASS |
| C05 | Sử dụng random seed để tái lập | PASS |
| C06 | Đánh giá chính sách greedy | PASS |

## 3. Kiểm tra Q-learning — TV2

Nguồn: `q_learning/q_learning.py`.

| ID | Hạng mục | Bằng chứng mã nguồn | Kết quả |
|---|---|---|---|
| Q01 | Khởi tạo Q-table bằng 0 | `np.zeros()` | PASS |
| Q02 | Kiểu dữ liệu float | `dtype=float` | PASS |
| Q03 | Reset không đặt lại seed | `env.reset()` | PASS |
| Q04 | Lựa chọn hành động | `C.epsilon_greedy()` | PASS |
| Q05 | Off-policy TD target | `gamma * np.max(Q[next_state])` | PASS |
| Q06 | Cập nhật Q-value | `Q[state, action] += alpha * (target - Q[state, action])` | PASS |
| Q07 | Terminal không bootstrap | `if terminated` | PASS |
| Q08 | Truncated vẫn bootstrap | Nhánh `else` | PASS |
| Q09 | Kết thúc episode đúng điều kiện | `terminated or truncated` | PASS |
| Q10 | Giảm epsilon sau episode | `C.decay_epsilon()` | PASS |
| Q11 | Lưu tổng reward | `rewards[episode] = episode_reward` | PASS |
| Q12 | Giao diện trả về | `return Q, rewards` | PASS |
| Q13 | Kiểm tra epsilon decay | `0.0 <= eps_decay <= 1.0` | PASS |

### Công thức cập nhật

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
$$

Mã nguồn sử dụng giá trị Q lớn nhất tại trạng thái tiếp theo để tính TD target. Điều này phù hợp với bản chất Off-policy của Q-learning.

## 4. Kiểm tra SARSA — TV3

Nguồn: `sarsa/sarsa.py`.

| ID | Hạng mục | Bằng chứng mã nguồn | Kết quả |
|---|---|---|---|
| S01 | Khởi tạo Q-table bằng 0 | `np.zeros()` | PASS |
| S02 | Kiểu dữ liệu float | `dtype=float` | PASS |
| S03 | Reset không đặt lại seed | `env.reset()` | PASS |
| S04 | Chọn action đầu tiên | `C.epsilon_greedy()` | PASS |
| S05 | Chọn hành động tiếp theo | `next_action = C.epsilon_greedy(...)` | PASS |
| S06 | On-policy TD target | `gamma * Q[next_state, next_action]` | PASS |
| S07 | Tính TD error | `target - Q[state, action]` | PASS |
| S08 | Cập nhật Q-value | `Q[state, action] += alpha * td_error` | PASS |
| S09 | Terminal không bootstrap | `if terminated` | PASS |
| S10 | Truncated vẫn bootstrap | Nhánh `else` | PASS |
| S11 | Chuyển tiếp trạng thái | `state = next_state` | PASS |
| S12 | Sử dụng lại hành động đã chọn | `action = next_action` | PASS |
| S13 | Kết thúc episode đúng điều kiện | `terminated or truncated` | PASS |
| S14 | Giảm epsilon sau episode | `C.decay_epsilon()` | PASS |
| S15 | Lưu tổng reward | `rewards[episode] = episode_reward` | PASS |
| S16 | Giao diện trả về | `return Q, rewards` | PASS |
| S17 | Kiểm tra epsilon decay đầu vào | Chưa kiểm tra miền giá trị | WARNING |

### Công thức cập nhật

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)]
$$

SARSA sử dụng hành động tiếp theo được chọn theo epsilon-greedy để tính TD target.

Khi episode tiếp tục, hành động `next_action` được chuyển thành `action`, bảo đảm hành động dùng trong mục tiêu cập nhật cũng là hành động được thực hiện tiếp theo. Đây là đặc điểm quan trọng của On-policy TD Learning.

### Đề xuất cải thiện

SARSA nên bổ sung kiểm tra `eps_decay` để nhất quán với Q-learning:

```python
if not 0.0 <= eps_decay <= 1.0:
    raise ValueError("eps_decay phải trong [0, 1]")
```

Đây là đề xuất tăng tính an toàn của giao diện đầu vào, không phải lỗi ảnh hưởng đến kết quả với cấu hình hiện tại.

TV6 chỉ ghi nhận đề xuất, không tự chỉnh sửa mã nguồn của TV3.

## 5. So sánh hai thuật toán

| Tiêu chí | Q-learning | SARSA |
|---|---|---|
| Phương pháp | Off-policy | On-policy |
| Behavior policy | Epsilon-greedy | Epsilon-greedy |
| TD target | Max Q tại trạng thái tiếp theo | Q của hành động được chọn |
| Terminal | Không bootstrap | Không bootstrap |
| Truncated | Vẫn bootstrap | Vẫn bootstrap |
| Chuyển tiếp next_action | Không bắt buộc | Bắt buộc khi episode tiếp tục |
| Evaluation policy | Greedy | Greedy |

Cả hai thuật toán tuân thủ quy ước xử lý terminal và truncation của nhóm.

## 6. Kết quả kiểm thử thực tế

Lệnh kiểm thử:

```bash
python -m pytest -q tests/test_tv6_td.py tests/test_tv6_analysis.py tests/test_common.py -rs
```

Kết quả trên Windows:

```text
35 passed in 4.85s
```

| Chỉ số | Kết quả |
|---|---:|
| Tổng số bài kiểm thử | 35 |
| Passed | 35 |
| Failed | 0 |
| Skipped | 0 |

Toàn bộ 12 bài kiểm thử trước đây bị bỏ qua đã được thực hiện thành công sau khi tích hợp Q-learning và SARSA.

Kết quả xác nhận hai thuật toán đáp ứng các trường hợp kiểm thử đã xây dựng, không có nghĩa là đã chứng minh tính đúng đắn trong mọi trường hợp đầu vào.

## 7. Đối chiếu kết quả thực nghiệm

| Thuật toán | Môi trường | Success rate | Mean steps |
|---|---|---:|---:|
| Q-learning | Deterministic | 100% | 6.000 |
| SARSA | Deterministic | 100% | 6.000 |
| Q-learning | Slippery | 76.30% | 46.182 |
| SARSA | Slippery | 76.80% | 45.189 |

Nguồn: `results/experiment_results_seed42.csv`.

Hai thuật toán đạt tỷ lệ thắng 100% trên môi trường không trơn. Trong môi trường trơn, SARSA có tỷ lệ thắng cao hơn Q-learning 0,5 điểm phần trăm.

Tuy nhiên, kết quả hiện tại chỉ dựa trên một training seed nên chưa đủ để khẳng định SARSA luôn vượt trội hoặc an toàn hơn Q-learning.

## 8. Checklist thực nghiệm

| Hạng mục | Trạng thái |
|---|---|
| Cùng số episode huấn luyện | PASS |
| Cùng alpha và gamma | PASS |
| Cùng epsilon schedule trong CSV seed 42 | PASS |
| Cùng training seed 42 trong CSV | PASS |
| Có kết quả đánh giá hai môi trường | PASS |
| Có reward huấn luyện của hai thuật toán | PASS |
| Xác nhận seed của các file NPY reward | PENDING |
| Đối chiếu learning curve đầy đủ | PENDING |
| So sánh epsilon decay | PENDING |
| Phân tích độ ổn định qua nhiều seed | PENDING |

## 9. Kết luận

Q-learning và SARSA được triển khai phù hợp với công thức Temporal Difference Learning và quy ước huấn luyện của nhóm.

Cả hai thuật toán đều vượt qua toàn bộ các bài kiểm thử hiện tại. Sự khác biệt trọng tâm giữa hai thuật toán nằm ở cách xác định TD target và việc sử dụng hành động tiếp theo.

TV6 đã hoàn thành rà soát mã nguồn TV2 và TV3, kiểm thử thuật toán và phân tích kết quả seed 42. Điểm cần cải thiện là bổ sung kiểm tra miền giá trị epsilon decay trong SARSA.

Các kết quả thực nghiệm nhiều seeds và epsilon decay sẽ được đối chiếu khi có dữ liệu từ các thành viên phụ trách.