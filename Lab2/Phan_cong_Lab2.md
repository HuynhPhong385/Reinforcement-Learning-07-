# PHÂN CÔNG CÔNG VIỆC -- LAB 2

## Thực hành Chương 2 -- Single-Agent Reinforcement Learning

**Nhóm:** 6 thành viên\
**Nguyên tắc:** Cả 6 thành viên đều tham gia Lab 2. Mỗi người phụ trách
một phần kỹ thuật hoặc đánh giá riêng; các phần Q-learning và SARSA phải
được tích hợp để so sánh.

## 1. Mục tiêu và phạm vi

Bài toán: tìm đường từ START đến GOAL trên FrozenLake mà không rơi xuống
lỗ.

Các nội dung cần hoàn thành:

-   Khởi tạo và tìm hiểu môi trường FrozenLake.
-   Biểu diễn bài toán bằng Q-table.
-   Cài đặt chính sách ε-greedy.
-   Cài đặt Q-learning (Off-policy TD Control).
-   Cài đặt SARSA.
-   Huấn luyện, đánh giá và vẽ learning curve.
-   Thử nghiệm `is_slippery=True`, thay đổi epsilon decay.
-   So sánh Q-learning và SARSA.
-   Trả lời 5 câu hỏi lý thuyết trong tài liệu.

## 2. Phân công cho 6 thành viên

### TV1 -- Thiết lập môi trường, quy ước chung và tích hợp

**Nhiệm vụ**

1.  Khởi tạo FrozenLake và kiểm tra state space, action space, reward,
    tính stochastic.
2.  Thống nhất cấu hình dùng chung cho nhóm: map, `is_slippery`, số
    episodes, cách reset/step, cách đánh giá.
3.  Tạo phần cấu hình/tham số dùng chung để TV2 và TV3 sử dụng.
4.  Tích hợp code Q-learning, SARSA và phần đánh giá.
5.  Kiểm tra notebook có thể chạy lại từ đầu.

**Câu hỏi phụ trách**

-   Mô tả đặc điểm state space, action space, reward và tính stochastic
    của FrozenLake trong tài liệu.

**Sản phẩm bàn giao**

-   `environment_setup.ipynb` hoặc `common_config.py`.
-   Bảng cấu hình thí nghiệm.
-   Bản tích hợp cuối cùng và checklist kiểm thử.

### TV2 -- Q-learning: cài đặt thuật toán

**Nhiệm vụ**

1.  Khởi tạo Q-table kích thước `|S| × |A|`, ban đầu bằng 0.
2.  Cài đặt chính sách ε-greedy hoặc sử dụng hàm chung đã thống nhất.
3.  Cài đặt vòng lặp huấn luyện Q-learning:
    -   Reset môi trường.
    -   Chọn action theo ε-greedy.
    -   Thực hiện action và nhận reward, state mới.
    -   Cập nhật Q-value theo Q-learning.
    -   Lặp đến khi episode kết thúc.
4.  Lưu Q-table và reward theo episode.
5.  Viết hàm đánh giá policy sau huấn luyện bằng cách chọn action có
    Q-value lớn nhất.

**Câu hỏi phụ trách**

-   Trình bày nguyên lý hoạt động của Q-learning.
-   Vì sao Q-learning được gọi là phương pháp off-policy?

**Sản phẩm bàn giao**

-   `q_learning.py`.
-   `q_learning.ipynb`.
-   Q-table, dữ liệu reward và kết quả đánh giá.
-   Phần giải thích lý thuyết.

### TV3 -- SARSA: cài đặt thuật toán

**Nhiệm vụ**

1.  Khởi tạo Q-table kích thước `|S| × |A|`, ban đầu bằng 0.
2.  Cài đặt SARSA theo quy trình:
    -   Reset môi trường và nhận state ban đầu.
    -   Chọn action theo ε-greedy.
    -   Thực hiện action, nhận reward và state mới.
    -   Chọn action tiếp theo theo ε-greedy.
    -   Cập nhật Q-value theo SARSA.
    -   Cập nhật state và action đến khi episode kết thúc.
3.  Lưu Q-table và reward theo episode.
4.  Viết hàm đánh giá policy sau huấn luyện.

**Câu hỏi phụ trách**

-   Giải thích quy trình cập nhật của SARSA.
-   So sánh công thức cập nhật Q-value của Q-learning và SARSA.
-   Sự khác biệt ảnh hưởng thế nào đến chiến lược học của agent?

**Sản phẩm bàn giao**

-   `sarsa.py`.
-   `sarsa.ipynb`.
-   Q-table, dữ liệu reward và kết quả đánh giá.
-   Phần giải thích lý thuyết.

### TV4 -- ε-greedy và thí nghiệm epsilon decay

**Nhiệm vụ**

1.  Phối hợp TV2 và TV3 để thống nhất cách chọn action ε-greedy.
2.  Cài đặt/kiểm tra lịch giảm epsilon sau mỗi episode.
3.  Thử các cấu hình epsilon decay khác nhau theo kế hoạch chung.
4.  Ghi nhận ảnh hưởng của epsilon decay đến reward, tỷ lệ thắng và mức
    độ ổn định.
5.  Bảo đảm cấu hình thí nghiệm được ghi lại rõ ràng để có thể chạy lại.

**Câu hỏi phụ trách**

-   Vai trò của ε-greedy trong hai thuật toán là gì?
-   Điều gì xảy ra nếu epsilon quá lớn?
-   Điều gì xảy ra nếu epsilon quá nhỏ?

**Sản phẩm bàn giao**

-   `exploration_experiments.ipynb` hoặc module hỗ trợ.
-   Bảng cấu hình epsilon decay.
-   Biểu đồ/bảng kết quả và phần phân tích.

### TV5 -- Đánh giá, learning curve và so sánh thực nghiệm

**Nhiệm vụ**

1.  Nhận dữ liệu reward và policy từ TV2, TV3.
2.  Thống nhất cách đánh giá hai thuật toán, ví dụ tổng reward trung
    bình và tỷ lệ đến đích trong các episode đánh giá.
3.  Vẽ learning curve Q-learning và SARSA trên cùng biểu đồ.
4.  Phối hợp TV4 phân tích ảnh hưởng của epsilon decay.
5.  Thực hiện/thống kê thí nghiệm với `is_slippery=True`.
6.  So sánh hiệu suất, độ ổn định và hành vi của hai thuật toán dựa trên
    kết quả thực tế.

**Câu hỏi phụ trách**

-   Trong môi trường có rủi ro cao, Q-learning hay SARSA thường học an
    toàn hơn? Vì sao? Hãy liên hệ với kết quả thực nghiệm.

**Sản phẩm bàn giao**

-   `comparison_evaluation.ipynb`.
-   Biểu đồ learning curve chung.
-   Bảng metric so sánh.
-   Phần nhận xét dựa trên số liệu.

### TV6 -- Phân tích TD Learning, kiểm tra kết quả và báo cáo lý thuyết

**Nhiệm vụ**

1.  Rà soát tính đúng đắn của luồng cập nhật Q-learning và SARSA cùng
    TV2, TV3.
2.  Giải thích sự khác biệt giữa On-policy và Off-policy, giữa hành động
    thực tế và hành động tối ưu giả định.
3.  Phân tích các trường hợp learning curve dao động mạnh hoặc không
    tăng.
4.  Đề xuất cách khắc phục dựa trên nguyên nhân có thể, sau đó đối chiếu
    với thí nghiệm của nhóm.
5.  Tổng hợp phần lý thuyết và rà soát sự nhất quán giữa giải thích với
    code/kết quả.

**Câu hỏi phụ trách**

-   Nếu đồ thị tổng reward theo episode dao động mạnh hoặc không tăng
    theo thời gian, hãy nêu ba nguyên nhân có thể và cách khắc phục.

**Sản phẩm bàn giao**

-   `theory_analysis.md` hoặc phần tương ứng trong báo cáo.
-   Bảng kiểm tra thuật toán và các trường hợp lỗi.
-   Phần trả lời câu hỏi lý thuyết.

## 3. Quy ước phối hợp để so sánh công bằng

TV1, TV2, TV3, TV4 và TV5 cần thống nhất:

-   Cùng cấu hình FrozenLake khi so sánh hai thuật toán.
-   Thực hiện thí nghiệm `is_slippery=True` theo yêu cầu Lab 2.
-   Cùng số episodes trong các lần so sánh tương ứng.
-   Ghi rõ `alpha`, `gamma`, epsilon ban đầu và lịch epsilon decay.
-   Thống nhất cách tính reward và tỷ lệ thắng.
-   Dùng cùng phương pháp đánh giá policy sau huấn luyện.
-   Ghi seed nếu có sử dụng; không kết luận chỉ từ một lần chạy nếu kết
    quả biến động mạnh.

Có thể khảo sát nhiều cấu hình epsilon decay, nhưng phải ghi rõ cấu hình
nào được dùng trong từng biểu đồ/bảng.

## 4. Quy trình làm việc

1.  **TV1** chốt cấu hình môi trường và chia sẻ cho cả nhóm.
2.  **TV2 + TV3** cài đặt Q-learning và SARSA theo cùng quy ước.
3.  **TV4** chuẩn hóa ε-greedy và tổ chức các thử nghiệm epsilon decay.
4.  **TV5** nhận kết quả, đánh giá và tạo biểu đồ so sánh.
5.  **TV6** rà soát thuật toán, phân tích TD Learning và hoàn thiện phần
    lý thuyết.
6.  **TV1** tích hợp, kiểm thử và tổng hợp báo cáo.

## 5. Tiêu chí bàn giao

Mỗi thành viên cần nộp:

-   Notebook/mã nguồn chạy được.
-   Cấu hình và siêu tham số đã sử dụng.
-   Kết quả thực nghiệm thực tế, không tự tạo số liệu.
-   Biểu đồ/bảng kết quả thuộc phần việc.
-   Phần giải thích lý thuyết được giao.
-   Hướng dẫn ngắn gọn cách chạy và các phụ thuộc cần cài đặt.

**TV1 kiểm tra:** Q-learning và SARSA dùng cấu hình so sánh nhất quán;
learning curve có nhãn và trục rõ ràng; kết luận phù hợp với dữ liệu
thực nghiệm.

## 6. Cấu trúc thư mục gợi ý

``` text
Lab2/
├── common/
│   └── common_config.py
├── q_learning/
│   ├── q_learning.py
│   └── q_learning.ipynb
├── sarsa/
│   ├── sarsa.py
│   └── sarsa.ipynb
├── experiments/
│   └── exploration_experiments.ipynb
├── evaluation/
│   └── comparison_evaluation.ipynb
├── theory/
│   └── theory_analysis.md
└── results/
```
