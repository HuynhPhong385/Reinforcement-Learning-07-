# Lab 2 — Phân tích Temporal Difference Learning (TV6)

**Nhóm:** 07  
**Thành viên:** 6  
**Phạm vi:** Phân tích lý thuyết, rà soát thuật toán TD Learning, kiểm thử và đối chiếu kết quả thực nghiệm.  
**Nguồn:** Lab2.pdf, tài liệu phân công Lab 2, mã nguồn và kết quả thực nghiệm của nhóm.  
**Git commit được rà soát:** `6a4ae60`.  
**Trạng thái:** Hoàn thành lý thuyết, rà soát Q-learning và SARSA, kiểm thử 35/35, phân tích kết quả thực nghiệm seed 42.

## 1. Mô hình bài toán và cấu hình

FrozenLake-v1 là môi trường học tăng cường được biểu diễn dưới dạng quá trình quyết định Markov (MDP) rời rạc.

- State space: 16 trạng thái trên bản đồ 4×4.
- Action space: 4 hành động (0 = trái, 1 = xuống, 2 = phải, 3 = lên).
- Q-table: kích thước 16×4, khởi tạo bằng 0.
- START: trạng thái 0.
- GOAL: trạng thái 15.
- Các lỗ: trạng thái 5, 7, 11 và 12.
- Reward: +1 khi đến đích, 0 trong các trường hợp còn lại.

Khi `is_slippery=False`, môi trường có tính tất định. Khi `is_slippery=True`, hướng di chuyển thực tế có thể khác hành động mà agent lựa chọn.

Cần phân biệt tính ngẫu nhiên của môi trường với tính ngẫu nhiên trong quá trình khám phá của chính sách epsilon-greedy.

### Cấu hình chung

| Tham số | Giá trị |
|---|---|
| ENV_ID | FrozenLake-v1 |
| MAP_NAME | 4×4 |
| MAX_STEPS | 100 |
| N_EPISODES | 20.000 |
| ALPHA | 0.1 |
| GAMMA | 0.99 |
| EPS_START | 1.0 |
| EPS_MIN | 0.01 |
| EPS_DECAY | 0.9995 |
| SEED | 42 |
| SEEDS | 0, 1, 2, 3, 4 |
| EVAL_EPISODES | 1.000 |
| EVAL_SEED | 10000 |
| MA_WINDOW | 500 |

Nguồn cấu hình: `common/common_config.py`.

## 2. Bản chất Temporal Difference Learning

Temporal Difference Learning (TD Learning) là phương pháp học tăng cường model-free, cho phép cập nhật giá trị dựa trên phần thưởng tức thời và giá trị ước lượng của trạng thái tiếp theo mà không cần chờ toàn bộ episode kết thúc.

Khác với Monte Carlo, TD Learning không cần đợi tổng return thực tế của episode. Khác với Dynamic Programming, TD Learning không yêu cầu biết đầy đủ mô hình chuyển trạng thái của môi trường.

Công thức cập nhật chung:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha\delta
$$

Trong đó:

$$
\delta=y-Q(s,a)
$$

- $\alpha$: learning rate, quyết định mức độ cập nhật Q-value.
- $\gamma$: discount factor, xác định mức độ ảnh hưởng của phần thưởng tương lai.
- $y$: TD target.
- $\delta$: TD error, chênh lệch giữa giá trị mục tiêu và giá trị hiện tại.

### Xử lý kết thúc episode

- `terminated=True`: kết thúc thực sự khi agent đến đích hoặc rơi xuống lỗ. TD target chỉ bằng reward, không bootstrap.
- `truncated=True`: episode bị giới hạn số bước. Nếu không đồng thời terminated, thuật toán vẫn bootstrap theo quy ước của nhóm nhưng kết thúc vòng lặp episode.
- Nếu cả hai điều kiện cùng đúng, ưu tiên xử lý terminated và không bootstrap.

## 3. Trả lời 5 câu hỏi lý thuyết của đề bài

### Câu 1 — Nguyên lý Q-learning và Off-policy

Q-learning học giá trị hành động hướng tới chính sách tối ưu thông qua các mẫu trải nghiệm thu được từ môi trường.

Công thức TD target:

$$
y_Q=r+\gamma\max_bQ(s',b)
$$

Công thức cập nhật:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_bQ(s',b)-Q(s,a)]
$$

Khi trạng thái tiếp theo là terminal, thành phần bootstrap được loại bỏ.

Q-learning được gọi là Off-policy vì chính sách thu thập trải nghiệm (behavior policy) có thể khác với chính sách mục tiêu (target policy).

Agent tương tác với môi trường bằng epsilon-greedy, nhưng sử dụng giá trị Q lớn nhất tại trạng thái tiếp theo làm mục tiêu cập nhật.

Giá trị lớn nhất này thể hiện hành động tốt nhất theo Q-table hiện tại, không nhất thiết là hành động agent sẽ thực hiện tiếp theo.

### Câu 2 — So sánh Q-learning và SARSA

SARSA là viết tắt của State – Action – Reward – State – Action.

Thuật toán lựa chọn hành động hiện tại, tương tác với môi trường, nhận reward và trạng thái tiếp theo, sau đó lựa chọn hành động tiếp theo theo chính sách epsilon-greedy.

TD target của SARSA:

$$
y_S=r+\gamma Q(s',a')
$$

Công thức cập nhật:

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)]
$$

Nếu episode tiếp tục, hành động $a'$ được sử dụng làm hành động thực hiện ở bước kế tiếp.

| Tiêu chí | Q-learning | SARSA |
|---|---|---|
| Phương pháp | Off-policy | On-policy |
| Behavior policy | Epsilon-greedy | Epsilon-greedy |
| TD target | Max Q tại trạng thái tiếp theo | Q của hành động tiếp theo được chọn |
| Chính sách được học | Greedy target | Chính sách đang thực hiện |
| Ảnh hưởng exploration | Không đưa trực tiếp hành động khám phá tiếp theo vào target | Có tính đến hành động khám phá tiếp theo |

#### Ví dụ tính toán

Giả sử:

- $Q(s,a)=0.2$.
- $r=0$.
- $\alpha=0.1$.
- $\gamma=0.99$.
- $Q(s')=[0.2,0.8,0.4,0.1]$.
- SARSA chọn hành động $a'=2$ có Q-value bằng 0.4.

| Đại lượng | Q-learning | SARSA |
|---|---:|---:|
| Giá trị bootstrap | 0.8 | 0.4 |
| TD target | 0.792 | 0.396 |
| TD error | 0.592 | 0.196 |
| Q-value mới | 0.2592 | 0.2196 |

Nếu SARSA chọn hành động có Q-value lớn nhất, hai thuật toán sẽ có cùng kết quả cập nhật với các điều kiện còn lại giống nhau.

Nếu trạng thái tiếp theo là terminal và reward bằng 1, cả hai thuật toán cập nhật Q-value thành 0.28.

Đây là ví dụ tính toán lý thuyết, không phải số liệu huấn luyện thực tế. Các trường hợp tương ứng được kiểm tra trong `tests/test_tv6_td.py`.

### Câu 3 — Vai trò của epsilon-greedy

Epsilon-greedy giúp cân bằng giữa hai quá trình:

- Exploration: khám phá các hành động mới.
- Exploitation: khai thác hành động có giá trị Q cao nhất hiện tại.

Với xác suất epsilon, agent chọn ngẫu nhiên một hành động. Với xác suất 1−epsilon, agent chọn hành động có giá trị Q lớn nhất.

Nếu epsilon quá lớn, agent thường xuyên khám phá nên hiệu suất huấn luyện có thể thấp và dao động mạnh.

Nếu epsilon quá nhỏ ngay từ đầu, agent có thể thiếu trải nghiệm và mắc kẹt trong chính sách chưa tối ưu.

Nhóm áp dụng lịch giảm epsilon sau mỗi episode:

$$
\epsilon_k=\max(0.01,1.0\times0.9995^k)
$$

Sau huấn luyện, agent được đánh giá bằng greedy policy với epsilon bằng 0.

Cần phân biệt reward huấn luyện của epsilon-greedy với reward đánh giá của greedy policy.

### Câu 4 — Thuật toán nào thường an toàn hơn?

Trong môi trường có rủi ro, SARSA có thể học chính sách thận trọng hơn vì TD target tính đến hành động tiếp theo được lựa chọn theo chính sách đang thực hiện, bao gồm cả hành động khám phá.

Ngược lại, Q-learning sử dụng giá trị Q lớn nhất của trạng thái tiếp theo nên không trực tiếp phản ánh lựa chọn khám phá tại bước tiếp theo.

Tuy nhiên, SARSA không phải lúc nào cũng an toàn hơn hoặc có hiệu suất tốt hơn Q-learning.

Kết quả thực nghiệm seed 42 trong môi trường slippery:

- Q-learning: 76,30% tỷ lệ thắng.
- SARSA: 76,80% tỷ lệ thắng.

SARSA cao hơn 0,50 điểm phần trăm, nhưng kết quả của một seed chưa đủ để khẳng định SARSA vượt trội.

Ngoài ra, success rate không phân biệt các trường hợp rơi xuống lỗ và hết thời gian. Vì vậy, cần thống kê riêng những trường hợp này để so sánh độ an toàn.

### Câu 5 — Learning curve dao động mạnh hoặc không tăng (TV6 phụ trách)

#### Nguyên nhân 1: Learning rate không phù hợp

Nếu learning rate quá lớn, Q-value có thể thay đổi mạnh sau mỗi lần cập nhật, khiến quá trình học thiếu ổn định.

Nếu learning rate quá nhỏ, thuật toán cập nhật chậm và cần nhiều episode để cải thiện chính sách.

**Biện pháp:** Thử nghiệm các giá trị alpha như 0.05, 0.1 và 0.2, giữ nguyên các tham số khác và đánh giá trên nhiều seed.

#### Nguyên nhân 2: Epsilon decay không phù hợp

Nếu epsilon duy trì ở mức cao quá lâu, agent tiếp tục khám phá ngay cả khi đã học được chính sách tốt.

Nếu epsilon giảm quá nhanh, agent có thể chưa khám phá đầy đủ môi trường.

**Biện pháp:** Phối hợp TV4 thử các mức epsilon decay 0.9990, 0.9995 và 0.9999. So sánh reward huấn luyện và kết quả đánh giá greedy.

#### Nguyên nhân 3: Reward thưa, môi trường ngẫu nhiên và số episode chưa đủ

FrozenLake chỉ cung cấp reward dương khi agent đến đích. Khi môi trường trơn, hành động thực tế có thể khác hướng mà agent lựa chọn.

Điều này khiến reward có thể dao động mạnh và làm tăng thời gian cần thiết để học được chính sách hiệu quả.

**Biện pháp:**

- Tăng số episode huấn luyện khi cần thiết.
- Sử dụng moving average với cửa sổ 500 episode.
- Thực hiện nhiều lần huấn luyện với các random seed khác nhau.
- Đánh giá chính sách greedy độc lập.
- Kiểm tra môi trường deterministic trước khi đánh giá slippery.

| Nguyên nhân | Giải pháp chính |
|---|---|
| Learning rate không phù hợp | Điều chỉnh alpha |
| Exploration schedule không phù hợp | Điều chỉnh epsilon decay |
| Reward thưa và stochasticity | Tăng episode khi cần, moving average, nhiều seeds |

Moving average chỉ giúp quan sát xu hướng học rõ ràng hơn, không trực tiếp cải thiện thuật toán.

Trong trường hợp reward luôn bằng 0 hoặc Q-table không thay đổi, cần kiểm tra thêm công thức cập nhật, cách ghi reward, xử lý terminal, truncation, epsilon decay và chuyển tiếp hành động của SARSA.

## 4. Đối chiếu với mã nguồn thực tế

TV6 đã rà soát hai module được tích hợp từ TV2 và TV3.

### 4.1. Q-learning

Nguồn: `q_learning/q_learning.py`.

```python
if terminated:
    target = float(reward)
else:
    target = float(reward) + gamma * np.max(Q[next_state])

Q[state, action] += alpha * (target - Q[state, action])
```

Nhận xét:

- Q-table được khởi tạo bằng 0 với kiểu float.
- Hành động được lựa chọn bằng epsilon-greedy.
- TD target sử dụng `np.max(Q[next_state])`.
- Công thức cập nhật đúng với nguyên lý Off-policy TD Learning.
- Không bootstrap khi terminated.
- Vẫn bootstrap khi chỉ truncated.
- Epsilon được giảm sau mỗi episode.

### 4.2. SARSA

Nguồn: `sarsa/sarsa.py`.

```python
if terminated:
    target = float(reward)
    td_error = target - Q[state, action]
else:
    next_action = C.epsilon_greedy(
        Q, next_state, epsilon, rng
    )
    target = float(reward) + gamma * Q[next_state, next_action]
    td_error = target - Q[state, action]

Q[state, action] += alpha * td_error

done = terminated or truncated
state = next_state

if not done:
    action = next_action
```

Nhận xét:

- SARSA sử dụng `Q[next_state, next_action]` để tính TD target.
- `next_action` được lựa chọn bằng epsilon-greedy.
- Nếu episode tiếp tục, thuật toán sử dụng lại hành động đã chọn.
- Quá trình cập nhật phù hợp với nguyên lý On-policy TD Learning.
- Xử lý terminal và truncation phù hợp với quy ước của nhóm.

### 4.3. Điểm cần cải thiện

Q-learning có kiểm tra miền giá trị của `eps_decay`, trong khi SARSA chưa có kiểm tra tương ứng.

TV6 đề xuất TV3 bổ sung:

```python
if not 0.0 <= eps_decay <= 1.0:
    raise ValueError("eps_decay phải trong [0, 1]")
```

Điểm này không ảnh hưởng đến cấu hình thực nghiệm hiện tại vì nhóm sử dụng `eps_decay=0.9995`.

TV6 chỉ ghi nhận đề xuất, không tự chỉnh sửa mã nguồn TV3.

## 5. Đối chiếu kết quả thực nghiệm

### 5.1. Reward trung bình trong quá trình huấn luyện

| Thuật toán | Môi trường | 500 episode đầu | 500 episode cuối | Mức tăng |
|---|---|---:|---:|---:|
| Q-learning | Deterministic | 0.052 | 0.988 | +0.936 |
| SARSA | Deterministic | 0.052 | 0.992 | +0.940 |
| Q-learning | Slippery | 0.016 | 0.682 | +0.666 |
| SARSA | Slippery | 0.012 | 0.688 | +0.676 |

Nguồn: bốn file reward NPY của TV2 và TV3, mỗi file chứa 20.000 episode.

Kết quả cho thấy cả hai thuật toán đều cải thiện reward trung bình giữa giai đoạn đầu và cuối quá trình huấn luyện.

Trong môi trường deterministic, reward trung bình cuối của hai thuật toán gần bằng 1. Trong môi trường slippery, reward thấp hơn, phù hợp với đặc điểm ngẫu nhiên của môi trường.

Các file NPY chưa ghi seed trong tên file, vì vậy cần xác nhận nguồn gốc trước khi ghép chính thức với CSV seed 42.

### 5.2. Kết quả đánh giá greedy

| Thuật toán | Môi trường | Success rate | Mean steps |
|---|---|---:|---:|
| Q-learning | Deterministic | 100% | 6.000 |
| SARSA | Deterministic | 100% | 6.000 |
| Q-learning | Slippery | 76,30% | 46.182 |
| SARSA | Slippery | 76,80% | 45.189 |

Nguồn: `results/experiment_results_seed42.csv`.

Trong môi trường deterministic, cả hai thuật toán đạt tỷ lệ thắng 100%.

Trong môi trường slippery, SARSA đạt tỷ lệ thắng cao hơn Q-learning 0,50 điểm phần trăm.

Kết quả bước đầu phù hợp với lý thuyết TD Learning, nhưng chưa đủ để kết luận SARSA luôn tốt hơn Q-learning hoặc Q-table đã hội tụ.

## 6. Kết quả kiểm thử

Lệnh kiểm thử từ thư mục Lab2:

```bash
python -m pytest -q tests/test_tv6_td.py tests/test_tv6_analysis.py tests/test_common.py -rs
```

Kết quả thực tế trên Windows sau khi tích hợp TV2 và TV3:

```text
35 passed in 4.85s
```

| Chỉ số | Kết quả |
|---|---:|
| Tổng số bài kiểm thử | 35 |
| Passed | 35 |
| Failed | 0 |
| Skipped | 0 |

Các bài kiểm thử bao gồm:

- Công thức cập nhật TD Learning.
- Phân biệt greedy và non-greedy TD target.
- Xử lý terminal và truncation.
- Chuyển tiếp hành động trong SARSA.
- Kiểm tra kích thước Q-table.
- Kiểm tra reward.
- Tính tái lập trong phạm vi smoke test.
- Đọc và kiểm tra dữ liệu CSV/NPY.

Kết quả xác nhận các thuật toán đáp ứng những trường hợp kiểm thử đã xây dựng.

Chi tiết được trình bày trong `TEST_REPORT.md` và `algorithm_checklist.md`.

## 7. Hạn chế và hướng phát triển

- Kết quả đánh giá hiện tại chỉ có training seed 42.
- Chưa có kết quả đầy đủ về ảnh hưởng của epsilon decay.
- Chưa có dữ liệu để phân tích độ ổn định qua nhiều lần huấn luyện.
- Chưa thể xác nhận Q-table đã hội tụ hoàn toàn.
- Chưa đủ thông tin để xác định thuật toán nào có tỷ lệ rơi lỗ thấp hơn.
- Cần phối hợp TV4, TV5 và TV7 để hoàn thiện phần đối chiếu thực nghiệm.

## 8. Kết luận

Q-learning và SARSA đều thuộc nhóm Temporal Difference Learning. Sự khác biệt trọng tâm nằm ở TD target: Q-learning sử dụng giá trị Q lớn nhất tại trạng thái tiếp theo, còn SARSA sử dụng giá trị Q của hành động tiếp theo được lựa chọn theo chính sách đang thực hiện.

Qua rà soát mã nguồn, hai thuật toán được triển khai phù hợp với công thức lý thuyết và quy ước của nhóm. Toàn bộ 35 bài kiểm thử đã thực hiện thành công.

Kết quả thực nghiệm cho thấy cả hai thuật toán cải thiện hiệu suất sau quá trình huấn luyện và đạt tỷ lệ thắng 100% trong môi trường deterministic. Trong môi trường slippery, SARSA có tỷ lệ thắng 76,80%, nhỉnh hơn Q-learning với 76,30%.

Tuy nhiên, cần thực hiện thêm thí nghiệm epsilon decay và nhiều random seeds để đánh giá toàn diện hiệu suất, độ ổn định và khả năng tổng quát hóa của hai thuật toán.