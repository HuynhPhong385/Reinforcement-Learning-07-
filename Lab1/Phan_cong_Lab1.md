# PHÂN CÔNG CÔNG VIỆC -- LAB 1

## Nền tảng Reinforcement Learning

**Nhóm:** 6 thành viên\
**Nguyên tắc:** Cả 6 thành viên đều tham gia Lab 1. Mỗi người phụ trách
một phần có đầu ra riêng và phối hợp để hoàn thành toàn bộ bài.

## 1. Mục tiêu và phạm vi

Lab 1 yêu cầu nhóm thực hiện:

-   Làm việc với Gymnasium và hai môi trường CartPole, MountainCar.
-   Phân tích Observation/State, Action, Reward và điều kiện kết thúc
    episode.
-   Xây dựng Random Agent, chạy ít nhất 100 episodes và vẽ learning
    curve.
-   Mô hình hóa CartPole dưới dạng MDP.
-   Rời rạc hóa trạng thái CartPole.
-   Thu thập samples để xây dựng Model-Based MDP.
-   Cài đặt Value Iteration và Policy Iteration.
-   Đánh giá, so sánh và trả lời các câu hỏi lý thuyết.

## 2. Phân công cho 6 thành viên

### TV1 -- MDP formulation và tích hợp

**Nhiệm vụ**

1.  Mô hình hóa CartPole dưới dạng MDP:
    -   State: 4 biến liên tục.
    -   Action: `{0, 1}`.
    -   Reward: `+1` mỗi bước nếu chưa thất bại.
    -   Xác định terminal condition.
2.  Viết phần giải thích vì sao CartPole không phải MDP hữu hạn và vì
    sao không thể áp dụng trực tiếp Dynamic Programming trên state space
    liên tục.
3.  Thống nhất giao diện dữ liệu và cách biểu diễn state với TV4, TV5,
    TV6.
4.  Tích hợp các notebook/mã nguồn, kiểm tra khả năng chạy từ đầu đến
    cuối.

**Câu hỏi phụ trách**

-   Vì sao CartPole không phải MDP hữu hạn?
-   Vì sao không thể áp dụng trực tiếp Dynamic Programming?

**Sản phẩm bàn giao**

-   `mdp_formulation.ipynb` hoặc phần tương ứng trong notebook chung.
-   Sơ đồ/bảng mô tả các thành phần MDP.
-   Bản tích hợp cuối cùng và checklist kiểm thử.

### TV2 -- Gymnasium và Environment Analysis

**Nhiệm vụ**

1.  Cài đặt/kiểm tra `gymnasium`, `numpy`, `matplotlib`.
2.  Khởi tạo CartPole và MountainCar.
3.  In và phân tích:
    -   Observation space.
    -   Action space.
    -   Reward.
    -   Điều kiện kết thúc episode.
4.  Thử reset và step để minh họa quy trình Agent--Environment.

**Câu hỏi phụ trách**

-   Observation có bao nhiêu chiều?
-   State space là liên tục hay rời rạc?
-   Action space là rời rạc hay liên tục?
-   Reward được tính như thế nào?
-   Khi nào episode kết thúc?

**Sản phẩm bàn giao**

-   `environment_analysis.ipynb`.
-   Bảng so sánh hai môi trường.
-   Output chạy chương trình và phần trả lời câu hỏi.

### TV3 -- Random Agent và đánh giá cơ sở

**Nhiệm vụ**

1.  Xây dựng Random Agent cho CartPole và MountainCar.
2.  Chạy ít nhất 100 episodes cho mỗi môi trường.
3.  Lưu tổng reward của từng episode.
4.  Tính reward trung bình.
5.  Vẽ learning curve (reward theo episode; có thể thêm moving average).
6.  Cung cấp baseline để nhóm dùng khi đánh giá policy DP.

**Câu hỏi phụ trách**

-   Reward trung bình của Random Agent là bao nhiêu?
-   Reward có xu hướng tăng theo thời gian không?
-   Random Agent có hội tụ không?
-   Vì sao cần một policy học được?

**Sản phẩm bàn giao**

-   `random_agent.ipynb` hoặc mã nguồn tương đương.
-   Hai biểu đồ learning curve.
-   Bảng kết quả và phần nhận xét.

### TV4 -- State Discretization và thu thập transitions

**Nhiệm vụ**

1.  Phối hợp với TV1 xác định 4 chiều state của CartPole.
2.  Chia mỗi chiều thành các bins và xây dựng hàm ánh xạ state liên tục
    sang state index.
3.  Thử ít nhất hai cấu hình số bins; ghi rõ cách chọn giới hạn và xử lý
    giá trị ngoài giới hạn.
4.  Thu thập transitions `(s, a, r, s')` từ CartPole sau khi rời rạc
    hóa.
5.  Bàn giao hàm discretize và dữ liệu transitions cho TV5, TV6.

**Câu hỏi phụ trách**

-   Nếu tăng số bins thì điều gì xảy ra?
-   Trade-off giữa độ chính xác và chi phí tính toán là gì?

**Sản phẩm bàn giao**

-   `discretization.ipynb` hoặc `discretization.py`.
-   Hàm chuyển state thành index.
-   Bảng cấu hình bins và số trạng thái.
-   Dữ liệu transitions hoặc quy trình tạo dữ liệu có thể chạy lại.

### TV5 -- Ước lượng Model-Based MDP và Value Iteration

**Nhiệm vụ**

1.  Nhận dữ liệu transitions và hàm ánh xạ state-index từ TV4.

2.  Ước lượng transition probabilities:

    \[ `\hat `{=tex}P(s'\|s,a)=`\frac{count(s,a,s')}{count(s,a)}`{=tex}
    \]

3.  Ước lượng reward `R̂(s,a)`.

4.  Xử lý các cặp `(s,a)` chưa có mẫu và mô tả rõ cách xử lý trong báo
    cáo.

5.  Cài đặt Value Iteration trên model đã ước lượng.

6.  Ghi nhận số vòng lặp, tiêu chí dừng và thời gian chạy.

**Câu hỏi phụ trách**

-   Cần bao nhiêu samples để ước lượng tốt?
-   Model ước lượng có chính xác không?
-   DP có cần environment model không?
-   Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?

**Sản phẩm bàn giao**

-   `model_estimation.ipynb` hoặc module tương đương.
-   `value_iteration.py`.
-   Bảng/biểu đồ kết quả và phần giải thích.

### TV6 -- Policy Iteration, đánh giá và phân tích DP

**Nhiệm vụ**

1.  Sử dụng cùng model và quy ước state với TV5.
2.  Cài đặt Policy Iteration gồm Policy Evaluation và Policy
    Improvement.
3.  So sánh Value Iteration với Policy Iteration:
    -   Số vòng lặp đến khi dừng.
    -   Thời gian chạy.
    -   Tài nguyên tính toán nếu đo được.
4.  Đánh giá policy DP trên môi trường và so sánh với Random Agent.
5.  Phân tích độ ổn định và các giới hạn của kết quả.

**Câu hỏi phụ trách**

-   Phương pháp nào hội tụ nhanh hơn?
-   Phương pháp nào tốn tài nguyên hơn?
-   Nếu state space rất lớn (ví dụ 100.000 trạng thái), DP còn khả thi
    không?
-   Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?
-   Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?

**Sản phẩm bàn giao**

-   `policy_iteration.py` và notebook đánh giá.
-   Bảng/biểu đồ so sánh VI, PI và Random Agent.
-   Phần trả lời câu hỏi lý thuyết.

## 3. Luồng phối hợp

1.  **TV2** chia sẻ cách khởi tạo, reset/step và thông tin hai môi
    trường cho cả nhóm.
2.  **TV1 + TV4** thống nhất MDP, cách chia bins và giao diện
    state-index.
3.  **TV4 → TV5 + TV6:** bàn giao hàm discretize và model/dữ liệu
    transitions.
4.  **TV5 + TV6:** dùng cùng một model để so sánh Value Iteration và
    Policy Iteration.
5.  **TV3 + TV6:** thống nhất cách đánh giá policy DP với Random Agent.
6.  **TV1:** tích hợp, rà soát và hoàn thiện báo cáo.

## 4. Phần việc chung và tiêu chí hoàn thành

Mỗi thành viên phải:

-   Đọc phần Lab 1 liên quan đến nhiệm vụ của mình.
-   Nộp notebook/mã nguồn chạy được.
-   Ghi lại tham số, số episodes, seed (nếu sử dụng) và cách tính
    metric.
-   Nộp kết quả thực nghiệm thực tế, không tự tạo số liệu.
-   Viết phần giải thích và trả lời câu hỏi được giao.
-   Kiểm tra phần bàn giao có thể chạy và được thành viên tiếp theo sử
    dụng.

**Lưu ý về ký hiệu trong tài liệu:** Với 4 chiều trạng thái, mỗi chiều
có 10 bins thì số trạng thái là `10^4 = 10.000`, không phải `10!`.

## 5. Cấu trúc thư mục gợi ý

``` text
Lab1/
├── environment_analysis/
│   └── environment_analysis.ipynb
├── random_agent/
│   └── random_agent.ipynb
├── mdp_formulation/
│   └── mdp_formulation.ipynb
├── discretization/
│   └── discretization.py
├── model_based/
│   ├── model_estimation.ipynb
│   ├── value_iteration.py
│   └── policy_iteration.py
├── evaluation/
│   └── evaluation.ipynb
└── results/
```
