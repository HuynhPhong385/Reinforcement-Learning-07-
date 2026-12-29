# TV6 — Đối chiếu kết quả và learning curve

## 1. Mục tiêu phân tích

- Đánh giá kết quả huấn luyện của Q-learning và SARSA trên FrozenLake.
- Phân tích sự thay đổi reward trong quá trình huấn luyện.
- So sánh hiệu suất giữa môi trường deterministic và slippery.
- Liên hệ kết quả thực nghiệm với lý thuyết Temporal Difference Learning.
- Đề xuất giải pháp cải thiện quá trình học và đánh giá độ ổn định.

## 2. Kết quả baseline

Nguồn: `environment_setup.ipynb` của TV1 và kết quả tái kiểm tra bằng `check_baseline.py`.

| Môi trường | Seed | Episodes | Số lượt thắng | Tỷ lệ thắng |
|---|---:|---:|---:|---:|
| Deterministic | 42 | 2.000 | 27 | 1,35% |
| Slippery | 42 | 2.000 | 36 | 1,80% |

**Nhận xét:** Agent ngẫu nhiên có tỷ lệ đến đích thấp trong cả hai môi trường. Điều này phù hợp với đặc điểm reward thưa của FrozenLake.

Kết quả baseline được sử dụng làm mốc tham khảo, không phải kết quả huấn luyện Q-learning hoặc SARSA. Hai quy trình đánh giá có số episode và chính sách hành động khác nhau.

## 3. Cấu hình thực nghiệm

| Tham số | Giá trị |
|---|---|
| Môi trường | FrozenLake-v1 |
| Map | 4×4 |
| State space | 16 |
| Action space | 4 |
| Training episodes | 20.000 |
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.99 |
| Epsilon ban đầu | 1.0 |
| Epsilon tối thiểu | 0.01 |
| Epsilon decay | 0.9995 |
| Training seed | 42 |
| Evaluation episodes theo cấu hình chung | 1.000 |
| Evaluation seed theo cấu hình chung | 10000 |
| Moving average window | 500 |
| Max steps theo cấu hình chung | 100 |

Nguồn: `common/common_config.py` và `results/experiment_results_seed42.csv`.

Các thông số đánh giá không được ghi đầy đủ trong CSV nên cần xác nhận với thành viên phụ trách thực nghiệm.

## 4. Phân tích kết quả huấn luyện

### 4.1. So sánh reward trung bình

| Thuật toán | Môi trường | Reward TB 500 episode đầu | Reward TB 500 episode cuối | Mức cải thiện |
|---|---|---:|---:|---:|
| Q-learning | Deterministic | 0.052 | 0.988 | +0.936 |
| SARSA | Deterministic | 0.052 | 0.992 | +0.940 |
| Q-learning | Slippery | 0.016 | 0.682 | +0.666 |
| SARSA | Slippery | 0.012 | 0.688 | +0.676 |

Nguồn dữ liệu:

- `results/q_learning_rewards_deterministic.npy`
- `results/q_learning_rewards_slippery.npy`
- `results/sarsa_rewards_deterministic.npy`
- `results/sarsa_rewards_slippery.npy`

Mỗi file chứa 20.000 giá trị reward. Các giá trị trung bình được tính trực tiếp bằng NumPy.

### 4.2. Môi trường Deterministic

Q-learning có reward trung bình tăng từ 0.052 lên 0.988, tương ứng mức cải thiện 93,6 điểm phần trăm.

SARSA có reward trung bình tăng từ 0.052 lên 0.992, tương ứng mức cải thiện 94,0 điểm phần trăm.

Kết quả cho thấy cả hai thuật toán đều cải thiện đáng kể hiệu suất sau quá trình huấn luyện. Do môi trường tất định, hành động của agent dẫn đến chuyển trạng thái dễ dự đoán hơn.

### 4.3. Môi trường Slippery

Q-learning có reward trung bình tăng từ 0.016 lên 0.682.

SARSA có reward trung bình tăng từ 0.012 lên 0.688.

Cả hai thuật toán đều cải thiện hiệu suất rõ rệt. Tuy nhiên, reward trung bình cuối thấp hơn trong môi trường deterministic do tính ngẫu nhiên của chuyển trạng thái và sự khám phá trong quá trình học.

SARSA đạt reward trung bình cuối cao hơn Q-learning 0,6 điểm phần trăm trong các file reward được cung cấp.

### 4.4. Nhận xét về learning curve

Với reward mặc định của FrozenLake, tổng reward mỗi episode thường bằng 0 hoặc 1. Do đó, đường reward thô có thể dao động mạnh ngay cả khi agent đang cải thiện chính sách.

Trung bình trượt với cửa sổ 500 episode giúp quan sát xu hướng học rõ ràng hơn.

Việc reward trung bình trong 500 episode cuối cao hơn 500 episode đầu cho thấy hiệu suất giữa hai giai đoạn được cải thiện. Tuy nhiên, điều này chưa chứng minh learning curve tăng liên tục hoặc Q-table đã hội tụ.

## 5. Kết quả đánh giá chính sách Greedy

Nguồn: `results/experiment_results_seed42.csv`.

| Thuật toán | Môi trường | Mean reward | Success rate | Mean steps |
|---|---|---:|---:|---:|
| Q-learning | Deterministic | 1.000 | 100% | 6.000 |
| SARSA | Deterministic | 1.000 | 100% | 6.000 |
| Q-learning | Slippery | 0.763 | 76,30% | 46.182 |
| SARSA | Slippery | 0.768 | 76,80% | 45.189 |

### 5.1. So sánh trong môi trường Deterministic

Cả Q-learning và SARSA đều đạt tỷ lệ thắng 100% với số bước trung bình bằng 6. Kết quả này phù hợp với đường đi ngắn nhất trên bản đồ FrozenLake 4×4.

### 5.2. So sánh trong môi trường Slippery

SARSA đạt tỷ lệ thắng 76,80%, cao hơn Q-learning 76,30% khoảng 0,50 điểm phần trăm.

Số bước trung bình của SARSA thấp hơn Q-learning 0,993 bước.

Tuy nhiên, số bước trung bình được tính trên tất cả episode đánh giá, không chỉ các episode thành công. Vì vậy, số bước thấp hơn không nhất thiết đồng nghĩa với chính sách tốt hơn.

Chênh lệch hiệu suất hiện tại tương đối nhỏ và chỉ dựa trên một training seed. Chưa đủ bằng chứng để khẳng định SARSA luôn vượt trội hơn Q-learning.

## 6. Phân tích ảnh hưởng của epsilon decay

Công thức giảm epsilon sau k episode:

$$
\epsilon_k=\max(0.01,d^k)
$$

| Số episode đã decay | d = 0.9990 | d = 0.9995 | d = 0.9999 |
|---:|---:|---:|---:|
| 0 | 1.000000 | 1.000000 | 1.000000 |
| 1000 | 0.367695 | 0.606455 | 0.904833 |
| 5000 | 0.010000 | 0.082034 | 0.606515 |
| 10000 | 0.010000 | 0.010000 | 0.367861 |
| 20000 | 0.010000 | 0.010000 | 0.135322 |

- Decay nhanh giúp agent chuyển sang khai thác sớm hơn nhưng có nguy cơ khám phá chưa đủ.
- Decay chậm giúp duy trì khả năng khám phá nhưng có thể làm reward huấn luyện dao động lâu hơn.
- Cấu hình 0.9995 được sử dụng làm mốc so sánh của nhóm.

Bảng trên được tính từ công thức epsilon decay, không phải kết quả huấn luyện thực tế. Cần nhận thêm kết quả từ TV4 để xác định cấu hình phù hợp.

## 7. Nguyên nhân learning curve dao động và giải pháp

| Nguyên nhân | Ảnh hưởng | Giải pháp |
|---|---|---|
| Learning rate không phù hợp | Q-value cập nhật thiếu ổn định hoặc quá chậm | Thử nghiệm nhiều giá trị alpha |
| Epsilon decay không phù hợp | Khám phá quá nhiều hoặc chưa đủ | Điều chỉnh lịch giảm epsilon |
| Môi trường ngẫu nhiên và reward thưa | Reward dao động, tốc độ học chậm | Tăng episode khi cần, sử dụng moving average và nhiều random seeds |

Trong FrozenLake, reward từng episode không nhất thiết tăng liên tục. Vì vậy, cần kết hợp reward trung bình trượt và kết quả đánh giá greedy để nhận xét chính xác hiệu suất thuật toán.

## 8. Liên hệ với lý thuyết TD Learning

Q-learning thuộc phương pháp Off-policy vì sử dụng giá trị Q lớn nhất tại trạng thái tiếp theo làm mục tiêu cập nhật.

SARSA thuộc phương pháp On-policy vì sử dụng giá trị Q của hành động tiếp theo được chọn theo chính sách đang thực hiện.

Trong môi trường có rủi ro, SARSA có thể học chính sách thận trọng hơn do tính đến ảnh hưởng của các hành động khám phá.

Kết quả thực nghiệm seed 42 cho thấy SARSA có tỷ lệ thắng nhỉnh hơn Q-learning trong môi trường slippery. Tuy nhiên, tỷ lệ thắng chưa đủ để xác định thuật toán nào an toàn hơn. Cần thống kê riêng tỷ lệ rơi lỗ, tỷ lệ timeout và thực hiện nhiều lần chạy.

## 9. Kết quả kiểm thử thuật toán

Sau khi tích hợp Q-learning và SARSA từ TV2 và TV3 ở commit `6a4ae60`, TV6 thực hiện kiểm thử trên Windows:

- Tổng số test: 35.
- Passed: 35.
- Failed: 0.
- Skipped: 0.
- Thời gian thực thi: 4,85 giây.

Các trường hợp kiểm thử bao gồm công thức TD, xử lý terminal và truncation, lựa chọn hành động tiếp theo của SARSA, kiểm tra dữ liệu và tính tái lập trong phạm vi kiểm thử.

Kết quả cho thấy hai thuật toán đáp ứng các trường hợp kiểm thử đã xây dựng.

## 10. Trạng thái thực nghiệm

| Hạng mục | Trạng thái |
|---|---|
| Baseline agent ngẫu nhiên | Hoàn thành |
| Q-learning/SARSA trên deterministic | Đã có kết quả |
| Q-learning/SARSA trên slippery | Đã có kết quả |
| Phân tích reward đầu và cuối | Hoàn thành |
| Kiểm thử TD Learning | 35/35 passed |
| Đối chiếu learning curve đầy đủ của TV5 | Chờ TV5 |
| So sánh epsilon decay | Chờ TV4 |
| Phân tích độ ổn định qua nhiều seed | Chờ TV7 |

## 11. Hạn chế

- Kết quả đánh giá hiện tại chỉ có training seed 42.
- Chưa có đủ dữ liệu để tính độ lệch chuẩn giữa các lần huấn luyện.
- Chưa có kết quả thực nghiệm so sánh các mức epsilon decay.
- Các file NPY reward không ghi seed trong tên file nên cần xác nhận nguồn gốc với TV2 và TV3 trước khi ghép chính thức với CSV seed 42.
- Script tổng hợp tự động chưa nhận diện được quy ước tên file NPY của TV2 và TV3, vì vậy một số cột trong `experiment_summary.md` vẫn hiển thị N/A.
- Chưa thể khẳng định Q-table đã hội tụ hoặc SARSA có độ an toàn cao hơn Q-learning.

## 12. Kết luận

Kết quả thực nghiệm cho thấy Q-learning và SARSA đều cải thiện hiệu suất đáng kể sau quá trình huấn luyện trên FrozenLake.

Trong môi trường deterministic, hai thuật toán đạt tỷ lệ thắng 100%. Trong môi trường slippery, Q-learning đạt 76,30% và SARSA đạt 76,80%.

Bộ kiểm thử sau khi tích hợp hai thuật toán đạt 35/35 trường hợp thành công.

Những kết quả hiện có phù hợp với nguyên lý TD Learning. Tuy nhiên, cần bổ sung thí nghiệm epsilon decay, learning curve đầy đủ và nhiều random seeds để đánh giá toàn diện hơn về hiệu suất và độ ổn định của hai thuật toán.