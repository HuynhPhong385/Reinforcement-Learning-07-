# Lab 1 — Nền tảng Reinforcement Learning

## 1. Giới thiệu

Lab 1 thực hành các khái niệm nền tảng của Reinforcement Learning (RL) thông qua thư viện Gymnasium.

Lab tập trung vào hai môi trường:

- CartPole
- MountainCar

Các nội dung chính:

- Mô hình Agent–Environment
- State / Observation
- Action
- Reward
- Episode và điều kiện kết thúc
- Random Agent
- Learning curve
- Markov Decision Process (MDP)
- State Discretization
- Model-Based MDP
- Transition Probability
- Reward Model
- Dynamic Programming
- Value Iteration
- Policy Iteration
- Đánh giá và so sánh policy

Luồng tổng quát:

```text
Environment
     ↓
Observation / State
     ↓
Action
     ↓
Reward
     ↓
Episode
     ↓
MDP
     ↓
Discretization
     ↓
Collect Samples
     ↓
Estimate Transition Model
     ↓
Dynamic Programming
     ↓
Value Iteration / Policy Iteration
     ↓
Learned Policy
     ↓
Evaluation
```

---

## 2. Mục tiêu

Sau khi hoàn thành Lab, nhóm cần:

1. Hiểu mô hình Agent–Environment.
2. Làm việc được với Gymnasium.
3. Phân tích Observation Space và Action Space.
4. Hiểu State, Action, Reward và Episode.
5. Xây dựng Random Agent.
6. Chạy Random Agent trên CartPole và MountainCar.
7. Vẽ learning curve.
8. Phân tích hành vi của Random Agent.
9. Mô hình hóa CartPole dưới dạng MDP.
10. Hiểu tại sao CartPole là môi trường continuous.
11. Rời rạc hóa state space.
12. Thu thập samples từ môi trường.
13. Xây dựng Model-Based MDP.
14. Ước lượng transition probability.
15. Ước lượng reward model.
16. Cài đặt Value Iteration.
17. Cài đặt Policy Iteration.
18. So sánh hai phương pháp Dynamic Programming.
19. So sánh policy học được với Random Agent.
20. Hiểu ưu điểm và hạn chế của Model-Based Dynamic Programming.

---

## 3. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình |
| Gymnasium | Môi trường Reinforcement Learning |
| NumPy | Tính toán và xử lý state/value |
| Matplotlib | Vẽ learning curve và trực quan hóa |
| Jupyter Notebook | Khảo sát và trình bày thí nghiệm |
| Pytest | Kiểm thử chương trình |

Cài đặt:

```bash
pip install gymnasium numpy matplotlib
```

---

## 4. Mô hình Agent–Environment

Trong Reinforcement Learning, Agent tương tác với Environment theo chu trình:

```text
        Action
Agent ─────────────→ Environment
  ↑                       │
  │                       │
  └──── State, Reward ────┘
```

Quy trình:

```text
1. Agent nhận observation/state
2. Agent chọn action
3. Environment thực hiện action
4. Environment trả về:
   - next observation
   - reward
   - terminated
   - truncated
5. Agent tiếp tục tương tác
```

Một episode kết thúc khi môi trường đạt điều kiện terminal hoặc bị giới hạn theo quy định của môi trường.

---

## 5. CartPole

### 5.1. Giới thiệu

CartPole là môi trường trong đó agent điều khiển một chiếc xe đẩy để giữ một cây gậy đứng thẳng.

Agent có hai action:

```text
0 = đẩy sang trái
1 = đẩy sang phải
```

### 5.2. Observation Space

Observation của CartPole gồm 4 biến liên tục:

```text
1. Cart position
2. Cart velocity
3. Pole angle
4. Pole angular velocity
```

Có thể biểu diễn:

```text
s = [
    cart_position,
    cart_velocity,
    pole_angle,
    pole_angular_velocity
]
```

State space là continuous.

### 5.3. Action Space

```text
A = {0, 1}
```

Đây là discrete action space.

### 5.4. Reward

Reward được nhận theo từng bước mà agent vẫn duy trì được trạng thái hợp lệ.

Trong cấu hình CartPole thông dụng:

```text
Reward = +1
```

cho mỗi bước chưa kết thúc episode.

### 5.5. Điều kiện kết thúc

Episode kết thúc khi hệ thống đạt điều kiện thất bại hoặc đạt giới hạn episode.

Trong thực hành cần quan sát trực tiếp:

```python
terminated
truncated
```

để xác định nguyên nhân kết thúc episode.

---

## 6. MountainCar

### 6.1. Giới thiệu

MountainCar mô phỏng một chiếc xe cần di chuyển lên đỉnh dốc.

Agent phải học cách sử dụng chuyển động qua lại để tạo đủ động lượng đạt mục tiêu.

### 6.2. Observation

MountainCar có observation gồm:

```text
Position
Velocity
```

State space là continuous.

### 6.3. Action

MountainCar có action rời rạc:

```text
0 = đẩy sang trái
1 = không tác động
2 = đẩy sang phải
```

### 6.4. Reward

Reward được môi trường cung cấp dựa trên trạng thái và hành động của agent.

Trong Lab cần sử dụng chương trình để quan sát reward thực tế.

### 6.5. Episode

Episode kết thúc khi:

```text
Agent đạt mục tiêu
```

hoặc đạt giới hạn số bước của environment.

---

## 7. Khảo sát môi trường

Trước khi xây dựng agent, cần khởi tạo và khảo sát:

```text
CartPole
MountainCar
```

Các thông tin cần in ra:

```text
Observation Space
Action Space
Reward
Termination condition
```

Ví dụ:

```python
import gymnasium as gym

env = gym.make("CartPole-v1")

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
```

Kiểm tra một bước:

```python
obs, info = env.reset()

action = env.action_space.sample()

next_obs, reward, terminated, truncated, info = env.step(action)
```

Ý nghĩa:

```text
obs
→ observation hiện tại

action
→ hành động agent thực hiện

reward
→ phần thưởng

next_obs
→ observation mới

terminated
→ episode kết thúc theo điều kiện terminal

truncated
→ episode bị dừng do giới hạn
```

---

## 8. Random Agent

### 8.1. Khái niệm

Random Agent không học policy.

Tại mỗi bước, agent chọn action ngẫu nhiên:

```python
action = env.action_space.sample()
```

Quy trình:

```text
Reset environment
       ↓
Nhận observation
       ↓
Chọn random action
       ↓
Environment trả reward
       ↓
Tiếp tục
       ↓
Episode kết thúc
       ↓
Lưu total reward
```

### 8.2. Chạy Random Agent

Random Agent cần được chạy trên:

```text
CartPole
MountainCar
```

và ít nhất:

```text
100 episodes
```

### 8.3. Pseudocode

```text
for episode in episodes:

    reset environment

    total_reward = 0

    while episode is not done:

        action = random action

        next_state, reward = environment.step(action)

        total_reward += reward

    save total_reward
```

---

## 9. Learning Curve của Random Agent

Sau khi chạy Random Agent, vẽ:

```text
X-axis: Episode
Y-axis: Reward
```

Có thể sử dụng reward trung bình hoặc moving average để quan sát xu hướng.

Random Agent không học policy nên reward thường không có xu hướng tăng ổn định.

Cần phân tích:

- Reward trung bình là bao nhiêu?
- Có xu hướng tăng theo thời gian không?
- Random Agent có hội tụ không?
- Vì sao cần một policy học được?

---

## 10. Vì sao cần một Policy học được?

Random Agent chỉ chọn action ngẫu nhiên:

```text
State
 ↓
Random Action
 ↓
Reward
```

Nó không sử dụng kinh nghiệm của những episode trước để cải thiện hành động.

Vì vậy:

```text
Random Agent
→ không học
→ không cải thiện policy
→ không đảm bảo reward tăng
```

Một policy học được có thể:

```text
State
 ↓
Learned Policy
 ↓
Action tốt hơn
 ↓
Reward cao hơn
```

---

## 11. MDP — Markov Decision Process

MDP là mô hình toán học dùng để biểu diễn bài toán Reinforcement Learning.

Một MDP có các thành phần:

```text
MDP = (S, A, P, R, γ)
```

Trong đó:

| Thành phần | Ý nghĩa |
|---|---|
| `S` | State space |
| `A` | Action space |
| `P` | Transition probability |
| `R` | Reward |
| `γ` | Discount factor |

---

## 12. Mô hình hóa CartPole thành MDP

### State

```text
S =
(
cart position,
cart velocity,
pole angle,
pole velocity
)
```

Các biến state là liên tục.

### Action

```text
A = {0, 1}
```

### Reward

```text
R = +1
```

cho mỗi bước agent chưa thất bại.

### Terminal Condition

Episode kết thúc khi agent không còn thỏa điều kiện duy trì hệ thống hoặc đạt giới hạn episode.

---

## 13. Vì sao CartPole không phải MDP hữu hạn?

CartPole có state gồm 4 biến liên tục:

```text
cart position
cart velocity
pole angle
pole velocity
```

Mỗi biến có thể nhận rất nhiều giá trị.

Do đó:

```text
S = continuous state space
```

không phải một finite discrete state space.

---

## 14. Vì sao không thể áp dụng trực tiếp Dynamic Programming?

Dynamic Programming cần một MDP rời rạc với model có thể biểu diễn:

```text
P(s' | s, a)
```

và:

```text
R(s, a)
```

Trong CartPole nguyên bản, state space là continuous nên không thể đơn giản tạo bảng cho toàn bộ state space.

Do đó cần:

```text
Continuous State
        ↓
State Discretization
        ↓
Discrete State Space
        ↓
Model-Based MDP
        ↓
Dynamic Programming
```

---

## 15. State Discretization

State continuous được chia thành các khoảng gọi là bins.

Ví dụ mỗi chiều có:

```text
10 bins
```

CartPole có 4 chiều:

```text
Cart position → 10 bins
Cart velocity → 10 bins
Pole angle → 10 bins
Pole velocity → 10 bins
```

Tổng số state:

```text
10 × 10 × 10 × 10
= 10,000 states
```

### 15.1. Quy trình

```text
Continuous observation
        ↓
Normalize / clip
        ↓
Chia mỗi chiều thành bins
        ↓
Xác định bin tương ứng
        ↓
Tạo discrete state
        ↓
State index
```

Ví dụ:

```text
Continuous state:
[0.12, -0.35, 0.04, 0.18]

        ↓

Bin:
[5, 3, 6, 7]

        ↓

Discrete state index
```

### 15.2. Trade-off số lượng bins

Ít bins:

```text
state space nhỏ
→ tính toán nhanh
→ độ phân giải thấp
```

Nhiều bins:

```text
state space lớn
→ độ phân giải cao
→ tốn bộ nhớ và thời gian
```

Ví dụ:

```text
10 bins mỗi chiều
→ 10⁴ = 10,000 states

20 bins mỗi chiều
→ 20⁴ = 160,000 states
```

Cần cân bằng giữa độ chính xác và chi phí tính toán.

---

## 16. Xây dựng Model-Based MDP từ Samples

Sau khi discretize state, thu thập transitions:

```text
(s, a, r, s')
```

Trong đó:

```text
s  = state hiện tại
a  = action
r  = reward
s' = state tiếp theo
```

Quy trình:

```text
Environment
     ↓
Collect transitions
     ↓
(s, a, r, s')
     ↓
Transition Model + Reward Model
     ↓
Model-Based MDP
```

---

## 17. Ước lượng Transition Probability

Từ samples, đếm số lần transition:

```text
(s, a) → s'
```

Sau đó:

\[
\hat{P}(s'|s,a)
=
\frac{count(s,a,s')}
{count(s,a)}
\]

Ví dụ:

```text
State = 10
Action = 1
```

quan sát:

```text
10 → 11: 70 lần
10 → 9 : 20 lần
10 → 10: 10 lần
```

Tổng:

```text
100 samples
```

Khi đó:

```text
P(11 | 10, 1) = 0.70
P(9  | 10, 1) = 0.20
P(10 | 10, 1) = 0.10
```

---

## 18. Ước lượng Reward Model

Bên cạnh transition probability, cần ước lượng:

```text
R(s, a)
```

Có thể lưu reward quan sát được hoặc dùng reward trung bình của các samples tương ứng với `(s,a)`.

Mục tiêu:

```text
Samples
   ↓
Estimate P(s'|s,a)
   ↓
Estimate R(s,a)
   ↓
Model-Based MDP
```

---

## 19. Cần bao nhiêu Samples?

Không có một con số cố định cho mọi trường hợp.

Số lượng samples phụ thuộc vào:

- Số state.
- Số action.
- Độ ngẫu nhiên của environment.
- Mức độ chính xác mong muốn.
- Mức độ bao phủ state-action.

Nếu samples quá ít:

```text
Transition model không đầy đủ
        ↓
P(s'|s,a) không đáng tin cậy
        ↓
Policy từ DP có thể không tốt
```

Nếu samples đủ nhiều:

```text
Transition estimates ổn định hơn
        ↓
Model gần với environment hơn
        ↓
DP cho policy đáng tin cậy hơn
```

---

## 20. Dynamic Programming

Sau khi xây dựng:

```text
P(s'|s,a)
R(s,a)
```

có thể áp dụng Dynamic Programming.

Hai thuật toán chính:

```text
Value Iteration
Policy Iteration
```

---

## 21. Value Iteration

Value Iteration cập nhật giá trị state:

\[
V_{k+1}(s)
=
\max_a
\sum_{s'}
P(s'|s,a)
[
R(s,a)+\gamma V_k(s')
]
\]

Quy trình:

```text
Initialize V(s)
      ↓
For each state s
      ↓
Evaluate every action
      ↓
Choose maximum
      ↓
Update V(s)
      ↓
Repeat until convergence
      ↓
Extract policy
```

Policy sau cùng:

```text
π(s) = argmax_a Q(s,a)
```

---

## 22. Policy Iteration

Policy Iteration gồm hai bước:

```text
Policy Evaluation
        ↓
Policy Improvement
        ↓
Policy Evaluation
        ↓
Policy Improvement
        ↓
...
```

### Policy Evaluation

Tính giá trị của policy hiện tại:

```text
Vπ(s)
```

### Policy Improvement

Chọn action có giá trị tốt hơn:

```text
π_new(s)
=
argmax_a
Qπ(s,a)
```

Nếu policy không còn thay đổi:

```text
Policy converged
```

---

## 23. Value Iteration vs Policy Iteration

| Tiêu chí | Value Iteration | Policy Iteration |
|---|---|---|
| Ý tưởng | Cập nhật value và chọn max | Evaluation + Improvement |
| Policy | Trích xuất sau value update | Có policy ngay từ đầu |
| Mỗi iteration | Value update | Evaluation + Improvement |
| Hội tụ | Qua các value updates | Qua các policy updates |
| Chi phí mỗi vòng | Thường thấp hơn | Evaluation có thể tốn hơn |
| Bộ nhớ | Phụ thuộc state space | Phụ thuộc state và policy |

Không nên kết luận tuyệt đối thuật toán nào luôn nhanh hơn. Kết quả phụ thuộc vào:

```text
State space
Transition model
Discount factor
Convergence threshold
Implementation
```

---

## 24. Đánh giá và so sánh

Sau khi có policy từ Dynamic Programming, so sánh với Random Agent.

Các tiêu chí:

```text
1. Average Reward
2. Convergence Speed
3. Stability
```

### Average Reward

So sánh:

```text
Random Agent
vs
Value Iteration
vs
Policy Iteration
```

### Convergence Speed

Theo dõi:

```text
Iteration
vs
Value change
```

hoặc reward theo episode.

### Stability

Chạy nhiều episode để kiểm tra độ ổn định của policy.

Một policy tốt không chỉ có reward trung bình cao mà còn nên có kết quả tương đối ổn định.

---

## 25. Quy trình tổng thể

```text
                 LAB 1
                   │
        ┌──────────┴──────────┐
        │                     │
    CartPole              MountainCar
        │                     │
        └──────────┬──────────┘
                   │
            Environment
                   │
          Random Agent
                   │
          ≥ 100 Episodes
                   │
          Learning Curve
                   │
             Phân tích
                   │
             CartPole
                   │
                 MDP
                   │
          Continuous State
                   │
          Discretization
                   │
          Discrete State
                   │
         Collect Samples
                   │
       ┌───────────┴───────────┐
       │                       │
 Transition Model        Reward Model
       │                       │
       └───────────┬───────────┘
                   │
            Model-Based MDP
                   │
        ┌──────────┴──────────┐
        │                     │
 Value Iteration       Policy Iteration
        │                     │
        └──────────┬──────────┘
                   │
               Evaluation
                   │
        Compare with Random Agent
```

---

## 26. Cấu trúc thư mục

```text
Lab1/
│
├── common/
│   └── common_config.py
│
├── environments/
│   ├── cartpole_setup.py
│   └── mountaincar_setup.py
│
├── random_agent/
│   ├── random_agent.py
│   └── random_agent.ipynb
│
├── discretization/
│   ├── cartpole_discretizer.py
│   └── discretization.ipynb
│
├── model/
│   ├── transition_model.py
│   ├── reward_model.py
│   └── collect_samples.py
│
├── dynamic_programming/
│   ├── value_iteration.py
│   ├── policy_iteration.py
│   └── dp_comparison.ipynb
│
├── evaluation/
│   └── evaluation.ipynb
│
├── results/
│   ├── random_agent_results.csv
│   ├── transition_model.csv
│   └── dp_results.csv
│
├── tests/
│   └── test_lab1.py
│
├── environment_setup.ipynb
├── run_lab1.py
├── requirements.txt
├── README.md
├── REVIEW.md
└── AI-usage.md
```

---

## 27. Phân công thành viên

| Thành viên | Nhiệm vụ chính |
|---|---|
| TV1 | Environment setup, Gymnasium, CartPole, MountainCar |
| TV2 | Random Agent trên CartPole |
| TV3 | Random Agent trên MountainCar và learning curve |
| TV4 | MDP và State Discretization |
| TV5 | Thu thập samples và xây dựng Model-Based MDP |
| TV6 | Value Iteration |
| TV7 | Policy Iteration, evaluation và comparison |

Các phần được chia độc lập nhưng phải thống nhất format dữ liệu để tích hợp thành toàn bộ Lab.

---

## 28. Interface dữ liệu

### Environment

```python
make_cartpole()
make_mountaincar()
```

### Random Agent

```python
run_random_agent(
    env,
    n_episodes,
    seed
)
```

Output:

```text
rewards
```

### Discretization

```python
discretize_state(
    observation
)
```

Output:

```text
discrete_state
```

### Sample Collection

```python
collect_samples(
    env,
    n_episodes
)
```

Output:

```text
(s, a, r, s')
```

### Transition Model

```python
build_transition_model(
    samples
)
```

Output:

```text
P(s' | s, a)
```

### Reward Model

```python
build_reward_model(
    samples
)
```

Output:

```text
R(s, a)
```

### Value Iteration

```python
value_iteration(
    transition_model,
    reward_model,
    gamma,
    threshold
)
```

Output:

```text
V
policy
```

### Policy Iteration

```python
policy_iteration(
    transition_model,
    reward_model,
    gamma,
    threshold
)
```

Output:

```text
V
policy
```

---

## 29. Cài đặt môi trường

Từ thư mục `Lab1/`.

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

## 30. Chạy chương trình

### Khảo sát environment

```bash
jupyter notebook environment_setup.ipynb
```

### Chạy Random Agent

```bash
python run_lab1.py --random-agent
```

### Chạy Model-Based MDP

```bash
python run_lab1.py --model
```

### Chạy Value Iteration

```bash
python run_lab1.py --value-iteration
```

### Chạy Policy Iteration

```bash
python run_lab1.py --policy-iteration
```

### Chạy toàn bộ Lab

```bash
python run_lab1.py
```

### Chạy tests

```bash
python -m pytest -q
```

---

## 31. Các thí nghiệm cần thực hiện

### Experiment 1 — Environment Exploration

Khảo sát:

```text
CartPole
MountainCar
```

Ghi nhận:

```text
Observation Space
Action Space
Reward
Termination condition
```

### Experiment 2 — Random Agent

Chạy:

```text
≥ 100 episodes
```

trên cả:

```text
CartPole
MountainCar
```

Ghi nhận:

```text
Average Reward
Maximum Reward
Minimum Reward
Learning Curve
```

Phân tích:

```text
Random Agent có học không?
Reward có tăng không?
Có hội tụ không?
```

### Experiment 3 — CartPole MDP

Xác định:

```text
State
Action
Reward
Transition
Terminal condition
```

Giải thích:

```text
Vì sao CartPole là continuous?
Vì sao DP không thể áp dụng trực tiếp?
```

### Experiment 4 — State Discretization

Thử:

```text
5 bins
10 bins
15 bins
20 bins
```

So sánh:

```text
Number of states
Memory
Computation time
Policy quality
```

### Experiment 5 — Model-Based MDP

Thu thập:

```text
(s, a, r, s')
```

và xây dựng:

```text
Transition Model
Reward Model
```

Phân tích ảnh hưởng của số lượng samples.

### Experiment 6 — Value Iteration

Theo dõi:

```text
Iteration
Value change
Convergence
Policy
```

### Experiment 7 — Policy Iteration

Chạy:

```text
Policy Evaluation
↓
Policy Improvement
```

cho đến khi policy hội tụ.

### Experiment 8 — Value Iteration vs Policy Iteration

So sánh:

```text
Convergence speed
Number of iterations
Computation time
Average reward
Policy stability
```

---

## 32. Kết quả cần lưu

Các kết quả thực nghiệm được lưu trong:

```text
results/
```

Ví dụ:

```text
random_agent_results.csv
transition_model.csv
dp_results.csv
```

Có thể lưu:

```text
algorithm
environment
seed
episode
reward
average_reward
num_states
num_bins
iteration
convergence
execution_time
```

---

## 33. Kiểm thử

Chạy:

```bash
python -m pytest -q
```

### Environment

- CartPole khởi tạo được.
- MountainCar khởi tạo được.
- Observation space đúng.
- Action space đúng.

### Random Agent

- Chạy được nhiều episode.
- Reward được lưu đúng.
- Episode kết thúc đúng.

### Discretization

- Continuous state → discrete state.
- State index nằm trong phạm vi.
- Số lượng state đúng.

### Model

- Transition probabilities hợp lệ.
- Tổng xác suất theo `(s,a)` xấp xỉ 1.
- Reward model được tạo đúng.

### Value Iteration

- Value thay đổi theo iteration.
- Có điều kiện convergence.
- Policy có action hợp lệ.

### Policy Iteration

- Policy evaluation chạy được.
- Policy improvement chạy được.
- Policy hội tụ.

---

## 34. Phân tích bản chất thuật toán

### 34.1. Dynamic Programming có cần Environment Model không?

Có.

Dynamic Programming cần biết hoặc ước lượng:

```text
P(s' | s,a)
R(s,a)
```

để tính expected return.

Do đó DP thuộc nhóm model-based.

### 34.2. Vì sao phải ước lượng Transition Probability?

DP cần tính:

\[
\sum_{s'}
P(s'|s,a)
[
R(s,a)+\gamma V(s')
]
\]

Do đó phải biết xác suất chuyển từ `(s,a)` sang `s'`.

### 34.3. Nếu State Space rất lớn thì sao?

Ví dụ:

```text
100,000 states
```

thì việc lưu và tính toán trên toàn bộ state space sẽ tốn nhiều:

```text
Memory
+
Computation
```

Nếu số action và transition cũng lớn, chi phí tiếp tục tăng.

### 34.4. Vì sao DP khó áp dụng trực tiếp cho Continuous Environment?

Continuous environment có số lượng state rất lớn hoặc vô hạn theo mô hình hóa.

Không thể dễ dàng tạo bảng:

```text
V[state]
```

cho mọi state.

Giải pháp trong Lab:

```text
Continuous State
       ↓
Discretization
       ↓
Finite / Discrete State Space
       ↓
Model-Based DP
```

### 34.5. Ưu điểm của Model-Based DP

- Có thể tận dụng transition model.
- Có thể tính policy một cách có hệ thống.
- Không nhất thiết phải trial-and-error trực tiếp trong quá trình DP nếu model đã có.
- Có thể phân tích rõ quá trình hội tụ.

### 34.6. Nhược điểm

- Cần environment model.
- Cần đủ samples để ước lượng model nếu model không biết trước.
- Chi phí tăng mạnh khi state space lớn.
- Khó áp dụng trực tiếp cho continuous state space.

---

## 35. Câu hỏi cần trả lời trong báo cáo

### Phần Environment

1. Observation của CartPole có bao nhiêu chiều?
2. State space là continuous hay discrete?
3. Action space là continuous hay discrete?
4. Reward được tính như thế nào?
5. Khi nào episode kết thúc?

### Phần Random Agent

6. Reward trung bình của Random Agent là bao nhiêu?
7. Reward có xu hướng tăng theo thời gian không?
8. Random Agent có hội tụ không?
9. Vì sao cần một policy học được?

### Phần MDP

10. Vì sao CartPole không phải MDP hữu hạn?
11. Vì sao không thể áp dụng trực tiếp Dynamic Programming?
12. Nếu tăng số bins thì điều gì xảy ra?
13. Trade-off giữa độ chính xác và chi phí tính toán là gì?

### Phần Model-Based MDP

14. Cần bao nhiêu samples để ước lượng transition model tốt?
15. Model ước lượng có chính xác không?
16. Transition probability được ước lượng như thế nào?
17. Reward model được xây dựng như thế nào?

### Phần Dynamic Programming

18. Value Iteration hoạt động như thế nào?
19. Policy Iteration gồm những bước nào?
20. Phương pháp nào hội tụ nhanh hơn?
21. Phương pháp nào tốn tài nguyên hơn?
22. Policy từ DP tốt hơn Random Agent như thế nào?

### Phần bản chất thuật toán

23. Dynamic Programming có cần environment model không?
24. Vì sao cần transition probabilities?
25. Nếu có 100.000 states thì DP còn khả thi không?
26. Vì sao DP khó áp dụng trực tiếp cho continuous environment?
27. Ưu điểm lớn nhất của Model-Based DP là gì?
28. Nhược điểm lớn nhất của Model-Based DP là gì?

---

## 36. Checklist hoàn thành Lab

### Environment

- [ ] Cài đặt Gymnasium.
- [ ] Khởi tạo CartPole.
- [ ] Khởi tạo MountainCar.
- [ ] In Observation Space.
- [ ] In Action Space.
- [ ] Kiểm tra Reward.
- [ ] Kiểm tra termination condition.

### Random Agent

- [ ] Cài đặt Random Agent.
- [ ] Chạy CartPole.
- [ ] Chạy MountainCar.
- [ ] Chạy ít nhất 100 episodes.
- [ ] Tính reward trung bình.
- [ ] Vẽ learning curve.
- [ ] Phân tích khả năng hội tụ.

### MDP

- [ ] Xác định State.
- [ ] Xác định Action.
- [ ] Xác định Reward.
- [ ] Xác định Terminal condition.
- [ ] Giải thích continuous state.

### Discretization

- [ ] Chia state thành bins.
- [ ] Tạo discrete state.
- [ ] Xây dựng state index.
- [ ] Thử nhiều số bins.
- [ ] Phân tích trade-off.

### Model-Based MDP

- [ ] Thu thập `(s,a,r,s')`.
- [ ] Xây dựng transition counts.
- [ ] Tính `P(s'|s,a)`.
- [ ] Xây dựng reward model.
- [ ] Phân tích ảnh hưởng của số samples.

### Dynamic Programming

- [ ] Implement Value Iteration.
- [ ] Implement Policy Iteration.
- [ ] Kiểm tra convergence.
- [ ] So sánh thời gian.
- [ ] So sánh số iteration.
- [ ] So sánh policy.

### Evaluation

- [ ] Đánh giá Random Agent.
- [ ] Đánh giá Value Iteration.
- [ ] Đánh giá Policy Iteration.
- [ ] So sánh average reward.
- [ ] So sánh convergence speed.
- [ ] So sánh stability.

### Báo cáo

- [ ] Trả lời toàn bộ câu hỏi của đề.
- [ ] Có learning curve.
- [ ] Có bảng kết quả.
- [ ] Có phân tích.
- [ ] Có kết luận.
- [ ] Kiểm thử chương trình thành công.

---

## 37. Kết luận

Lab 1 xây dựng nền tảng cho Reinforcement Learning theo quá trình:

```text
Agent – Environment
        ↓
State – Action – Reward
        ↓
Random Agent
        ↓
MDP
        ↓
Continuous State
        ↓
State Discretization
        ↓
Model-Based MDP
        ↓
Transition / Reward Model
        ↓
Dynamic Programming
        ↓
Value Iteration
        +
Policy Iteration
        ↓
Evaluation
        ↓
Comparison
```

Điểm quan trọng nhất của Lab là hiểu được vì sao cần chuyển từ environment continuous sang state space rời rạc và xây dựng environment model trước khi áp dụng Dynamic Programming.

Random Agent giúp làm rõ vấn đề của policy ngẫu nhiên; State Discretization biến bài toán continuous thành dạng có thể biểu diễn bằng bảng; Model-Based MDP cung cấp transition và reward model; cuối cùng Value Iteration và Policy Iteration sử dụng model đó để tìm policy tốt hơn.

Lab 1 là nền tảng để tiếp tục học các phương pháp Reinforcement Learning nâng cao, trong đó có Model-Free RL, Temporal Difference Learning và Q-Learning.
