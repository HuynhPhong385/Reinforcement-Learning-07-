# Lab 2 — Single-Agent Reinforcement Learning
## Q-learning và SARSA trên môi trường FrozenLake

## 1. Giới thiệu

Lab 2 thực hành **Temporal Difference Learning** trong Reinforcement Learning thông qua môi trường **FrozenLake** của Gymnasium.

Mục tiêu của Lab là xây dựng và so sánh hai thuật toán:

- **Q-learning** — Off-policy TD Control.
- **SARSA** — On-policy TD Control.

Bài toán đặt ra là tìm đường đi từ **START** đến **GOAL** mà không rơi xuống các ô **Hole**.

Quy trình tổng quát:

```text
FrozenLake
    ↓
Khởi tạo Q-table
    ↓
ε-greedy
    ↓
(s, a, r, s')
    ↓
Cập nhật Q-value
    ↓
Lặp nhiều episode
    ↓
Đánh giá policy greedy
    ↓
So sánh Q-learning và SARSA
```

Lab tập trung vào các kiến thức:

- Biểu diễn bài toán RL bằng Q-table.
- Exploration và exploitation.
- Chính sách ε-greedy.
- Temporal Difference Learning.
- Q-learning và SARSA.
- On-policy và Off-policy.
- Ảnh hưởng của epsilon decay.
- Ảnh hưởng của môi trường `is_slippery=True`.
- Learning curve và đánh giá hiệu quả agent.

Các mục tiêu trên bám theo nội dung Chương 2 trong đề thực hành của giảng viên.

---

# 2. Bài toán FrozenLake

FrozenLake là môi trường RL rời rạc, trong đó agent di chuyển trên một bản đồ gồm các ô:

```text
S = Start
F = Frozen surface
H = Hole
G = Goal
```

Ví dụ bản đồ 4×4:

```text
S F F F
F H F H
F F F H
H F F G
```

Agent bắt đầu tại `S` và cần đến `G` mà không rơi vào `H`.

Theo đề bài, FrozenLake có:

| Thành phần | Mô tả |
|---|---|
| State space | Rời rạc, 16 hoặc 64 state |
| Action space | Rời rạc, 4 hướng di chuyển |
| Reward | +1 khi đến đích |
| Tính chất | Stochastic khi môi trường có tính trượt |



## 2.1. State

Với map 4×4, có tổng cộng:

```text
4 × 4 = 16 states
```

Các state được đánh số:

```text
 0   1   2   3
 4   5   6   7
 8   9  10  11
12  13  14  15
```

## 2.2. Action

FrozenLake sử dụng 4 action:

```text
0 = LEFT
1 = DOWN
2 = RIGHT
3 = UP
```

Agent chọn một action tại mỗi state.

## 2.3. Reward

Reward chính:

```text
Đến Goal → reward = 1
Các bước thông thường → reward = 0
Rơi vào Hole → kết thúc episode
```

Do reward rất thưa, agent cần trải qua nhiều episode để học được đường đi tốt.

## 2.4. `is_slippery`

Hai cấu hình được sử dụng:

```python
is_slippery=False
```

Môi trường gần như tất định: agent di chuyển theo hướng đã chọn.

```python
is_slippery=True
```

Môi trường stochastic: agent có thể bị trượt và không đi đúng hướng mong muốn.

Trong đề, `is_slippery=True` được yêu cầu sử dụng để so sánh hành vi học của Q-learning và SARSA.

---

# 3. Mục tiêu của Lab

Sau khi hoàn thành Lab, nhóm cần đạt được các mục tiêu:

1. Hiểu cách biểu diễn bài toán RL bằng Q-table.
2. Cài đặt được chính sách ε-greedy.
3. Cài đặt Q-learning.
4. Cài đặt SARSA.
5. Phân biệt On-policy và Off-policy.
6. Hiểu Temporal Difference Learning.
7. Theo dõi quá trình học bằng learning curve.
8. Thử nghiệm epsilon decay.
9. So sánh Q-learning và SARSA.
10. Phân tích ảnh hưởng của `is_slippery=True`.
11. Đánh giá policy sau khi huấn luyện.
12. Chuẩn bị nền tảng cho Deep Q-Learning.

---

# 4. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình |
| Gymnasium | Xây dựng môi trường FrozenLake |
| NumPy | Q-table và tính toán số |
| Matplotlib | Vẽ learning curve |
| Jupyter Notebook | Khảo sát và trình bày thí nghiệm |
| Pytest | Kiểm thử chương trình |

---

# 5. Cấu hình thí nghiệm

Các tham số mặc định được sử dụng:

| Tham số | Giá trị |
|---|---:|
| Environment | FrozenLake-v1 |
| Map | 4×4 |
| Max steps / episode | 100 |
| Number of episodes | 20,000 |
| Learning rate `α` | 0.1 |
| Discount factor `γ` | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.01 |
| Epsilon decay | 0.9995 |
| Default seed | 42 |
| Multiple seeds | 0, 1, 2, 3, 4 |
| Evaluation episodes | 1,000 |
| Evaluation seed | 10000 |

Các tham số có thể được thay đổi để thực hiện thí nghiệm về epsilon decay và môi trường `is_slippery=True`.

---

# 6. Q-table

Q-table lưu giá trị của từng cặp:

```text
(state, action)
```

Dạng tổng quát:

```text
Q(s, a)
```

Với FrozenLake 4×4:

```text
16 states × 4 actions
```

nên Q-table có kích thước:

```text
16 × 4
```

Ban đầu:

```python
Q = np.zeros((n_states, n_actions))
```

Ví dụ:

```text
Q[14, 2]
```

biểu diễn giá trị của việc thực hiện action `RIGHT` tại state `14`.

---

# 7. Chính sách ε-greedy

ε-greedy được sử dụng để cân bằng:

```text
Exploration
```

và

```text
Exploitation
```

Nguyên tắc:

```text
Với xác suất ε:
    chọn action ngẫu nhiên

Với xác suất 1 - ε:
    chọn action có Q-value lớn nhất
```

Có thể biểu diễn:

```python
if random_value < epsilon:
    action = random_action
else:
    action = argmax(Q[state])
```

## 7.1. Epsilon lớn

Ví dụ:

```text
ε = 1.0
```

Agent khám phá nhiều.

Ưu điểm:

- Khám phá nhiều action.
- Giảm nguy cơ bỏ qua đường đi tốt.

Nhược điểm:

- Hành vi còn ngẫu nhiên.
- Reward có thể dao động mạnh.

## 7.2. Epsilon nhỏ

Ví dụ:

```text
ε = 0.01
```

Agent chủ yếu khai thác Q-table.

Ưu điểm:

- Tận dụng kiến thức đã học.
- Policy ổn định hơn.

Nhược điểm:

- Có thể khám phá chưa đủ.
- Có nguy cơ mắc kẹt ở policy chưa tối ưu.

Đề yêu cầu phân tích trường hợp ε quá lớn và ε quá nhỏ.

---

# 8. Epsilon decay

Trong quá trình training, epsilon được giảm dần:

```text
ε_start
   ↓
ε giảm theo từng episode
   ↓
ε_min
```

Công thức thường dùng:

```python
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

Với cấu hình mặc định:

```text
epsilon_start = 1.0
epsilon_min   = 0.01
epsilon_decay = 0.9995
```

Ý tưởng:

```text
Đầu training
→ exploration nhiều

Cuối training
→ exploitation nhiều hơn
```

Epsilon decay được sử dụng để phân tích ảnh hưởng của tốc độ khám phá đến quá trình học.

---

# 9. Temporal Difference Learning

Temporal Difference Learning cập nhật giá trị dựa trên:

```text
reward hiện tại
+
ước lượng giá trị ở bước tiếp theo
```

TD error có dạng tổng quát:

```text
TD Error = Target - Current Q-value
```

Q-value được cập nhật bằng:

```text
Q ← Q + α × TD Error
```

Trong Lab, Q-learning và SARSA đều sử dụng tư tưởng TD Learning nhưng khác nhau ở cách xác định giá trị mục tiêu.

---

# 10. Q-learning

## 10.1. Đặc điểm

Q-learning là:

```text
Off-policy TD Control
```

Thuật toán học giá trị Q tối ưu:

```text
Q*(s, a)
```

Đề yêu cầu:

- Cập nhật Q-table.
- Sử dụng ε-greedy.
- Thực hiện Off-policy TD Control.
- Huấn luyện agent trên môi trường RL rời rạc.

## 10.2. Công thức

Công thức cập nhật Q-learning:

\[
Q(s,a)
\leftarrow
Q(s,a)
+
\alpha
[
r+\gamma\max_{a'}Q(s',a')
-
Q(s,a)
]
\]

Trong đó:

| Ký hiệu | Ý nghĩa |
|---|---|
| `s` | State hiện tại |
| `a` | Action hiện tại |
| `r` | Reward |
| `s'` | State tiếp theo |
| `a'` | Action có thể thực hiện ở state tiếp theo |
| `α` | Learning rate |
| `γ` | Discount factor |
| `max Q(s',a')` | Q-value lớn nhất tại state tiếp theo |

## 10.3. Quy trình Q-learning

```text
Initialize Q-table = 0
        ↓
For each episode
        ↓
Reset environment
        ↓
Choose action using ε-greedy
        ↓
Execute action
        ↓
Observe reward and next state
        ↓
Update Q(s,a)
        ↓
Decay epsilon
        ↓
Repeat until episode ends
```

Các bước này tương ứng với quy trình Q-learning trong đề thực hành.

## 10.4. Vì sao Q-learning là Off-policy?

Q-learning được gọi là **Off-policy** vì action thực tế được chọn bằng ε-greedy có thể là action ngẫu nhiên, nhưng công thức cập nhật lại sử dụng:

```text
max Q(s', a')
```

tức là giả định agent sẽ chọn action tốt nhất ở state tiếp theo.

Nói ngắn gọn:

```text
Behavior policy:
    ε-greedy

Target policy:
    greedy
```

---

# 11. SARSA

## 11.1. Đặc điểm

SARSA là:

```text
On-policy TD Control
```

Tên SARSA đến từ chuỗi:

```text
S → A → R → S' → A'
```

Trong đó:

```text
S  = State
A  = Action
R  = Reward
S' = Next State
A' = Next Action
```

## 11.2. Công thức

\[
Q(s,a)
\leftarrow
Q(s,a)
+
\alpha
[
r+\gamma Q(s',a')
-
Q(s,a)
]
\]

Điểm quan trọng:

```text
Q-learning:
r + γ max Q(s',a')

SARSA:
r + γ Q(s',a')
```

## 11.3. Quy trình SARSA

```text
Initialize Q-table = 0
        ↓
For each episode
        ↓
Reset environment
        ↓
Choose a using ε-greedy
        ↓
Take action a
        ↓
Observe r and s'
        ↓
Choose a' using ε-greedy
        ↓
Update Q(s,a)
        ↓
s ← s'
a ← a'
        ↓
Repeat until episode ends
```

Đây là quy trình SARSA được trình bày trong đề, bao gồm việc chọn `a'` theo ε-greedy trước khi cập nhật Q-value.

---

# 12. Q-learning và SARSA

| Tiêu chí | Q-learning | SARSA |
|---|---|---|
| Loại | Off-policy | On-policy |
| TD Target | `r + γ max Q(s',a')` | `r + γQ(s',a')` |
| Action tiếp theo | Không cần dùng action thực tế | Cần chọn `a'` |
| Chính sách behavior | ε-greedy | ε-greedy |
| Policy được học | Greedy / optimal | Policy đang thực thi |
| Exploration ảnh hưởng đến update | Gián tiếp | Trực tiếp |
| Môi trường nguy hiểm | Thường thiên về tối ưu | Thường thận trọng hơn |

## Điểm khác biệt quan trọng nhất

```text
Q-learning:
    nhìn vào action tốt nhất có thể

SARSA:
    nhìn vào action thực tế tiếp theo
```

---

# 13. Tại sao SARSA thường an toàn hơn?

Trong môi trường có nhiều trạng thái nguy hiểm, SARSA thường có xu hướng thận trọng hơn.

Q-learning sử dụng:

\[
\max_{a'} Q(s',a')
\]

Nó giả định rằng tại state tiếp theo agent sẽ luôn chọn action tốt nhất.

SARSA sử dụng:

\[
Q(s',a')
\]

trong đó `a'` là action thực tế được chọn theo policy hiện tại, bao gồm cả khả năng exploration.

Do đó SARSA có thể tính đến rủi ro do exploration trong quá trình học.

Đề yêu cầu trực tiếp giải thích vấn đề này trong môi trường có các trạng thái nguy hiểm.

---

# 14. Learning Curve

Learning curve được sử dụng để quan sát quá trình học.

## Trục X

```text
Episode
```

## Trục Y

```text
Total Reward
```

Ví dụ:

```text
Reward
  |
1 |                    ______
  |                ___/
  |            ___/
0 |___________/
  |
  +----------------------------> Episode
```

Một agent học tốt thường có reward tăng hoặc có xu hướng ổn định hơn theo thời gian.

Tuy nhiên, với môi trường stochastic như `is_slippery=True`, reward có thể dao động mạnh.

Đề yêu cầu vẽ learning curve của Q-learning và SARSA trên cùng biểu đồ.

---

# 15. Đánh giá policy

Sau khi training, agent được đánh giá bằng **greedy policy**.

Thay vì exploration:

```python
epsilon > 0
```

khi đánh giá, agent chọn:

```python
action = argmax(Q[state])
```

Mục đích:

- Đánh giá policy đã học.
- Không để random exploration làm ảnh hưởng kết quả.
- Tính tổng reward.
- Tính success rate.

Ví dụ:

```text
Success Rate
=
Số episode đến Goal
/
Tổng số episode đánh giá
```

Cấu hình mặc định:

```text
Evaluation episodes = 1000
Evaluation seed     = 10000
```

---

# 16. `terminated` và `truncated`

Trong quá trình tương tác với Gymnasium:

```python
next_state, reward, terminated, truncated, info = env.step(action)
```

Cần phân biệt:

### `terminated`

Episode kết thúc do trạng thái terminal của môi trường.

Ví dụ:

```text
Agent đến Goal
Agent rơi vào Hole
```

Khi `terminated=True`, không bootstrap từ state tiếp theo.

### `truncated`

Episode bị dừng do giới hạn thời gian / số bước.

Trong quy ước của Lab:

```text
terminated:
    không bootstrap

truncated:
    vẫn bootstrap
```

---

# 17. Cấu trúc thư mục

```text
Lab2/
│
├── common/
│   └── common_config.py
│
├── q_learning/
│   ├── q_learning.py
│   └── q_learning.ipynb
│
├── sarsa/
│   ├── sarsa.py
│   └── sarsa.ipynb
│
├── experiments/
│   ├── exploration_experiments.ipynb
│   └── reproducibility_experiments.ipynb
│
├── evaluation/
│   └── comparison_evaluation.ipynb
│
├── theory/
│   └── theory_analysis.md
│
├── results/
│   └── experiment_results.csv
│
├── tests/
│   └── test_common.py
│
├── environment_setup.ipynb
├── run_lab2.py
├── conftest.py
├── requirements.txt
├── README.md
├── REVIEW.md
└── AI-usage.md
```

---

# 18. Phân công thành viên

Theo kế hoạch triển khai hiện tại:

| Thành viên | Nhiệm vụ |
|---|---|
| TV1 | Môi trường, quy ước chung, tích hợp |
| TV2 | Q-learning |
| TV3 | SARSA |
| TV4 | ε-greedy và epsilon decay |
| TV5 | Đánh giá, learning curve, `is_slippery=True` |
| TV6 | Phân tích TD Learning, báo cáo lý thuyết |
| TV7 | Nhiều seeds, độ ổn định, tính tái lập |

Các module được thiết kế độc lập nhưng phải thống nhất interface trước khi tích hợp.

---

# 19. Interface thống nhất

TV2 và TV3 sử dụng interface:

```python
train(
    env,
    n_episodes,
    alpha,
    gamma,
    eps_start,
    eps_min,
    eps_decay,
    rng
) -> (Q, rewards)
```

Trong `train`:

- Chỉ gọi `env.reset()`.
- Không truyền seed lại vào `reset()`.
- `terminated`: không bootstrap.
- `truncated`: vẫn bootstrap.
- `rewards`: tổng reward không chiết khấu của từng episode.

Mục đích của interface chung là tránh lỗi khi tích hợp Q-learning và SARSA vào `run_lab2.py`.

---

# 20. Các module

## 20.1. `common/common_config.py`

Chứa các thành phần dùng chung:

```text
make_env
set_seed
epsilon_greedy
decay_epsilon
evaluate_policy
```

Mục tiêu là để Q-learning và SARSA sử dụng cùng cách tạo môi trường, chọn action và đánh giá.

## 20.2. `q_learning/q_learning.py`

Cài đặt:

```text
Q-table
ε-greedy
Q-learning update
epsilon decay
training loop
```

Output:

```text
Q-table
rewards
```

## 20.3. `sarsa/sarsa.py`

Cài đặt:

```text
Q-table
ε-greedy
SARSA update
epsilon decay
training loop
```

Output:

```text
Q-table
rewards
```

## 20.4. `experiments/`

Thực hiện:

```text
epsilon decay experiments
multiple seeds
reproducibility
is_slippery=True
```

## 20.5. `evaluation/`

Thực hiện:

```text
learning curve
Q-learning vs SARSA
greedy evaluation
success rate
reward comparison
```

## 20.6. `theory/`

Trả lời 5 câu hỏi lý thuyết của đề.

---

# 21. Cài đặt môi trường

Từ thư mục `Lab2/`:

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

# 22. Chạy chương trình

## Khảo sát môi trường

```bash
jupyter notebook environment_setup.ipynb
```

Notebook này dùng để kiểm tra:

- State space.
- Action space.
- Reward.
- `is_slippery`.
- Cách `reset()`.
- Cách `step()`.

## Chạy toàn bộ Lab

```bash
python run_lab2.py
```

## Chạy nhiều seeds

```bash
python run_lab2.py --all-seeds
```

## Chạy kiểm thử

```bash
python -m pytest -q
```

`run_lab2.py` có thể bỏ qua thuật toán chưa có file để hỗ trợ quá trình tích hợp từng phần.

---

# 23. Quy trình thực hiện Lab

```text
Bước 1
Khởi tạo FrozenLake
        ↓
Bước 2
Kiểm tra State / Action / Reward
        ↓
Bước 3
Khởi tạo Q-table
        ↓
Bước 4
Cài đặt ε-greedy
        ↓
Bước 5
Cài đặt Q-learning
        ↓
Bước 6
Cài đặt SARSA
        ↓
Bước 7
Training nhiều episode
        ↓
Bước 8
Vẽ learning curve
        ↓
Bước 9
Đánh giá greedy policy
        ↓
Bước 10
Thử epsilon decay
        ↓
Bước 11
Thử is_slippery=True
        ↓
Bước 12
Chạy nhiều seeds
        ↓
Bước 13
So sánh Q-learning và SARSA
        ↓
Bước 14
Phân tích kết quả
```

---

# 24. Các thí nghiệm cần thực hiện

## Experiment 1 — Baseline

Chạy:

```text
FrozenLake
is_slippery=False
```

Mục tiêu:

- Kiểm tra code.
- Kiểm tra Q-table.
- Kiểm tra learning curve.
- Kiểm tra evaluation.

## Experiment 2 — Q-learning vs SARSA

So sánh:

```text
Q-learning
vs
SARSA
```

Trên cùng môi trường và cùng cấu hình training.

## Experiment 3 — `is_slippery=True`

Chuyển:

```python
is_slippery=True
```

Phân tích:

- Reward có dao động không?
- Success rate thay đổi thế nào?
- Q-learning và SARSA khác nhau thế nào?
- Kết quả giữa các seed có ổn định không?

## Experiment 4 — Epsilon decay

Thay đổi:

```text
epsilon_decay
```

và so sánh learning curve.

Mục tiêu:

```text
Decay nhanh
vs
Decay chậm
```

## Experiment 5 — Multiple seeds

Chạy với:

```text
seed = 0
seed = 1
seed = 2
seed = 3
seed = 4
```

Mục tiêu:

- Kiểm tra độ ổn định.
- Kiểm tra tính tái lập.
- Không kết luận dựa trên một seed duy nhất.

---

# 25. Kết quả cần lưu

Các kết quả thực nghiệm được lưu trong:

```text
results/
└── experiment_results.csv
```

Có thể lưu các thông tin:

```text
algorithm
seed
is_slippery
episodes
alpha
gamma
epsilon_start
epsilon_min
epsilon_decay
final_reward
success_rate
```

Learning curve được sử dụng để trực quan hóa quá trình training.

---

# 26. Kiểm thử

Chạy:

```bash
python -m pytest -q
```

Các kiểm thử cần đảm bảo:

### Environment

```text
State space đúng
Action space đúng
Environment khởi tạo được
```

### ε-greedy

```text
epsilon = 1
→ exploration

epsilon gần 0
→ exploitation

action luôn thuộc action space
```

### Q-table

```text
Đúng kích thước
Khởi tạo bằng 0
```

### Training

```text
train() chạy được
Q có đúng shape
rewards có đúng số episode
```

### Evaluation

```text
Policy greedy chạy được
Evaluation không làm thay đổi Q-table
```

---

# 27. Năm câu hỏi lý thuyết

## Câu 1

**Trình bày nguyên lý hoạt động của Q-learning. Vì sao Q-learning được gọi là phương pháp off-policy?**

Cần trình bày:

- Q-table.
- ε-greedy.
- Q-learning update.
- `max Q(s',a')`.
- Off-policy.
- Behavior policy và target policy.

## Câu 2

**So sánh công thức cập nhật Q-value của Q-learning và SARSA. Sự khác biệt này ảnh hưởng như thế nào đến chiến lược học của agent?**

Cần nhớ:

```text
Q-learning:
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]

SARSA:
Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
```

Sau đó giải thích:

```text
Q-learning → tối ưu theo action tốt nhất giả định

SARSA → học theo action thực tế của policy
```

## Câu 3

**Giải thích vai trò của ε-greedy. Điều gì xảy ra nếu ε quá lớn hoặc quá nhỏ?**

Cần trả lời:

```text
ε lớn
→ exploration nhiều

ε nhỏ
→ exploitation nhiều
```

## Câu 4

**Trong môi trường có tính rủi ro cao, Q-learning hay SARSA sẽ học an toàn hơn? Vì sao?**

Trọng tâm:

```text
SARSA
→ sử dụng action thực tế tiếp theo
→ tính đến exploration
→ thường thận trọng hơn
```

## Câu 5

**Nếu đồ thị tổng reward theo episode dao động mạnh hoặc không tăng theo thời gian, hãy nêu ba nguyên nhân và cách khắc phục.**

Có thể phân tích:

| Nguyên nhân | Cách khắc phục |
|---|---|
| ε quá lớn | Giảm epsilon hoặc điều chỉnh decay |
| Learning rate không phù hợp | Điều chỉnh `α` |
| Môi trường stochastic | Tăng số episode, chạy nhiều seeds |
| Số episode quá ít | Tăng số episode |
| Tham số chưa phù hợp | Thử nghiệm và so sánh nhiều cấu hình |

Năm câu hỏi này là phần C của đề thực hành.

---

# 28. Những kiến thức cần nắm khi bảo vệ Lab

Cần giải thích được bằng lời:

```text
1. FrozenLake là gì?
2. State là gì?
3. Action là gì?
4. Reward là gì?
5. Q-table là gì?
6. ε-greedy là gì?
7. Exploration là gì?
8. Exploitation là gì?
9. TD Learning là gì?
10. Q-learning hoạt động như thế nào?
11. Vì sao Q-learning là Off-policy?
12. SARSA hoạt động như thế nào?
13. Vì sao SARSA là On-policy?
14. Q-learning khác SARSA ở đâu?
15. α là gì?
16. γ là gì?
17. ε là gì?
18. Epsilon decay để làm gì?
19. is_slippery=True có ý nghĩa gì?
20. Learning curve dùng để làm gì?
21. Tại sao reward có thể dao động?
22. Vì sao SARSA thường an toàn hơn?
23. Tại sao phải chạy nhiều seeds?
24. Tại sao evaluation dùng greedy policy?
```

---

# 29. Tiêu chí hoàn thành

Lab được xem là hoàn thành khi:

- [ ] FrozenLake chạy được.
- [ ] Q-table được khởi tạo đúng.
- [ ] ε-greedy hoạt động đúng.
- [ ] Q-learning được cài đặt.
- [ ] SARSA được cài đặt.
- [ ] Training chạy đủ episode.
- [ ] Epsilon decay được thực hiện.
- [ ] Learning curve được vẽ.
- [ ] Q-learning và SARSA được so sánh.
- [ ] `is_slippery=True` được thử nghiệm.
- [ ] Multiple seeds được thực hiện.
- [ ] Greedy policy được đánh giá.
- [ ] Kết quả được lưu.
- [ ] Unit test chạy thành công.
- [ ] 5 câu hỏi lý thuyết được trả lời.
- [ ] Các thành viên có thể giải thích phần mình phụ trách.

---

# 30. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Khác interface giữa các module | Thống nhất `train()` từ đầu |
| Reward thưa | Tăng số episode |
| `is_slippery=True` khó học | Chạy nhiều seeds và phân tích trung bình |
| Learning curve dao động | Dùng moving average hoặc trung bình nhiều seeds khi trực quan hóa |
| Kết quả khác nhau giữa các lần chạy | Cố định seed khi kiểm thử |
| Thư viện khác phiên bản | Khóa dependency trong `requirements.txt` |
| Q-table không hội tụ | Kiểm tra α, γ, ε và số episode |
| Evaluation không ổn định | Dùng greedy policy và seed riêng |

---

# 31. Kết luận

Lab 2 xây dựng nền tảng cho việc học **Temporal Difference Learning** thông qua FrozenLake.

Hai thuật toán chính:

```text
Q-learning
    ↓
Off-policy
    ↓
r + γ max Q(s',a')
```

và:

```text
SARSA
    ↓
On-policy
    ↓
r + γ Q(s',a')
```

Sự khác biệt quan trọng nhất nằm ở cách xác định giá trị của state tiếp theo.

```text
Q-learning
→ giả định action tốt nhất

SARSA
→ sử dụng action thực tế tiếp theo
```

Từ đó có thể phân tích sự khác biệt về hành vi của hai thuật toán, đặc biệt trong môi trường stochastic và có rủi ro như `FrozenLake` với `is_slippery=True`.

Lab này tạo nền tảng để tiếp tục nghiên cứu các phương pháp RL nâng cao, đặc biệt là **Deep Q-Learning**.
