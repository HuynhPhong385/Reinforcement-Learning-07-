# TV6 — Biên bản kiểm thử Lab 2

**Ngày kiểm thử:** 29/12/2026  
**Phạm vi:** Temporal Difference Learning, Q-learning, SARSA và xử lý dữ liệu thực nghiệm.

## 1. Môi trường thực thi

- Python 3.12.
- Gymnasium 1.4.0.
- NumPy 2.3.5.
- Pytest 9.2.0.
- Hệ điều hành: Linux và Windows.
- Môi trường học tăng cường: FrozenLake-v1.
- Cấu hình dùng chung: `common/common_config.py`.
- Git commit của nhóm tại thời điểm tích hợp: `6a4ae60`.

## 2. Lệnh kiểm thử

Thực hiện từ thư mục Lab2:

```bash
python -m pytest -q tests/test_tv6_td.py tests/test_tv6_analysis.py tests/test_common.py -rs
```

## 3. Kết quả kiểm thử qua các giai đoạn

| Giai đoạn | Passed | Failed | Skipped | Thời gian |
|---|---:|---:|---:|---:|
| Linux – trước tích hợp | 23 | 0 | 12 | 9.51s |
| Windows – trước tích hợp | 23 | 0 | 12 | 6.53s |
| Windows – sau tích hợp | 35 | 0 | 0 | 4.85s |

Trong hai lần kiểm thử đầu tiên, 12 test bị bỏ qua do chưa có module Q-learning và SARSA.

Sau khi cập nhật mã nguồn từ GitHub, cả hai module đã được tích hợp và toàn bộ 35 bài kiểm thử đều thành công.

## 4. Kết quả kiểm thử sau tích hợp

```text
................................... [100%]
35 passed in 4.85s
```

| Nhóm kiểm thử | Passed | Failed | Skipped |
|---|---:|---:|---:|
| tests/test_common.py | 12 | 0 | 0 |
| tests/test_tv6_td.py | 20 | 0 | 0 |
| tests/test_tv6_analysis.py | 3 | 0 | 0 |
| Tổng cộng | 35 | 0 | 0 |

## 5. Nội dung kiểm thử Temporal Difference Learning

| Hạng mục | Kết quả |
|---|---|
| Công thức cập nhật Q-learning | PASS |
| Công thức cập nhật SARSA | PASS |
| So sánh greedy và non-greedy TD target | PASS |
| Xử lý trạng thái terminal | PASS |
| Xử lý trạng thái truncated | PASS |
| Chuyển tiếp action trong SARSA | PASS |
| Kiểm tra lịch epsilon decay | PASS |
| Kiểm tra kích thước Q-table | PASS |
| Kiểm tra reward theo từng episode | PASS |
| Kiểm tra tính tái lập trong smoke test | PASS |
| Kiểm tra đọc file CSV và NPY | PASS |

Các trường hợp kiểm thử sử dụng dữ liệu giả lập có kiểm soát nhằm xác minh tính đúng đắn của công thức và luồng cập nhật. Dữ liệu giả lập chỉ phục vụ unit test, không được sử dụng làm kết quả thực nghiệm.

## 6. Tái kiểm tra baseline của TV1

Lệnh thực thi:

```bash
python theory/check_baseline.py
```

| Môi trường | Seed | Episodes | Số lượt thắng | Success rate |
|---|---:|---:|---:|---:|
| Deterministic | 42 | 2000 | 27 | 1.35% |
| Slippery | 42 | 2000 | 36 | 1.80% |

Kết quả tái chạy trên Linux khớp với kết quả đã lưu trong `environment_setup.ipynb`.

Dữ liệu được lưu tại:

`results/tv6/random_baseline_check.csv`

Đây là kết quả của agent ngẫu nhiên, không phải kết quả huấn luyện Q-learning hoặc SARSA.

## 7. Kiểm tra dữ liệu thực nghiệm

Sau khi tích hợp mã nguồn TV2 và TV3, TV6 thực hiện tổng hợp kết quả từ dữ liệu thực nghiệm của nhóm.

Lệnh thực thi:

```bash
python theory/analyze_results.py
```

File kết quả:

`results/tv6/experiment_summary.md`

### 7.1. Kết quả đánh giá seed 42

| Thuật toán | Môi trường | Success rate | Mean steps |
|---|---|---:|---:|
| Q-learning | Deterministic | 100% | 6.000 |
| SARSA | Deterministic | 100% | 6.000 |
| Q-learning | Slippery | 76.30% | 46.182 |
| SARSA | Slippery | 76.80% | 45.189 |

Nguồn: `results/experiment_results_seed42.csv`.

### 7.2. Kiểm tra reward huấn luyện

| Thuật toán | Môi trường | Số episode | Reward TB 500 đầu | Reward TB 500 cuối |
|---|---|---:|---:|---:|
| Q-learning | Deterministic | 20000 | 0.052 | 0.988 |
| SARSA | Deterministic | 20000 | 0.052 | 0.992 |
| Q-learning | Slippery | 20000 | 0.016 | 0.682 |
| SARSA | Slippery | 20000 | 0.012 | 0.688 |

Các giá trị được tính trực tiếp bằng NumPy từ bốn file reward NPY do TV2 và TV3 cung cấp.

Kết quả cho thấy reward trung bình ở giai đoạn cuối cao hơn giai đoạn đầu đối với cả hai thuật toán.

## 8. Hạn chế

- Bộ kiểm thử hiện tại không chứng minh thuật toán chính xác trong mọi trường hợp có thể xảy ra.
- Chưa có kết quả thực nghiệm đầy đủ trên nhiều training seeds.
- Chưa có dữ liệu so sánh các mức epsilon decay.
- Chưa thể khẳng định Q-table đã hội tụ hoàn toàn.
- Chưa đủ bằng chứng để kết luận SARSA luôn vượt trội hoặc an toàn hơn Q-learning.
- Tên file reward NPY chưa chứa seed nên cần xác nhận nguồn gốc trước khi ghép chính thức với CSV seed 42.
- Script tổng hợp chưa nhận diện quy ước tên file NPY mới, do đó các cột reward huấn luyện trong báo cáo tự động vẫn có thể hiển thị N/A.

## 9. Kết luận

Sau khi tích hợp Q-learning và SARSA, toàn bộ 35 bài kiểm thử đã được thực hiện thành công, không có trường hợp thất bại hoặc bị bỏ qua.

Kết quả xác nhận hai thuật toán đáp ứng các trường hợp kiểm thử TD Learning đã xây dựng, bao gồm TD target, terminal, truncation, chuyển tiếp hành động trong SARSA và tính tái lập trong phạm vi smoke test.

Dữ liệu thực nghiệm cho thấy cả hai thuật toán đều cải thiện hiệu suất sau quá trình huấn luyện trên FrozenLake.

Phần kiểm thử TV6 đã hoàn thành trong phạm vi dữ liệu và mã nguồn hiện có. Các kết quả nhiều seeds và epsilon decay sẽ được bổ sung khi những thành viên phụ trách bàn giao.