# TV6 — Hướng dẫn chạy, kiểm thử và bàn giao Lab 2

**Nhóm:** 07  
**Thành viên:** 6  
**Git commit của nhóm được rà soát:** `6a4ae60`

## 1. Nội dung bàn giao

| STT | File | Nội dung |
|---:|---|---|
| 1 | theory/theory_analysis.md | Báo cáo lý thuyết, trả lời 5 câu hỏi và phân tích TD Learning |
| 2 | theory/algorithm_checklist.md | Rà soát mã nguồn Q-learning và SARSA |
| 3 | theory/experiment_analysis.md | Phân tích baseline, reward và hiệu suất thực nghiệm |
| 4 | theory/check_baseline.py | Tái kiểm tra baseline agent ngẫu nhiên |
| 5 | theory/analyze_results.py | Tổng hợp dữ liệu thực nghiệm CSV/NPY |
| 6 | theory/TEST_REPORT.md | Biên bản kiểm thử |
| 7 | theory/README_TV6.md | Hướng dẫn chạy và bàn giao |
| 8 | tests/test_tv6_td.py | Kiểm thử Temporal Difference Learning |
| 9 | tests/test_tv6_analysis.py | Kiểm thử xử lý dữ liệu CSV/NPY |
| 10 | results/tv6/random_baseline_check.csv | Kết quả tái kiểm tra baseline |
| 11 | results/tv6/experiment_summary.md | Tổng hợp kết quả thực nghiệm tự động |

TV6 không chỉnh sửa mã nguồn Q-learning của TV2 hoặc SARSA của TV3.

## 2. Môi trường thực thi

- Python 3.12.
- NumPy 2.3.5.
- Gymnasium 1.4.0.
- Pytest 9.2.0.
- FrozenLake-v1, map 4×4.

### Cài đặt môi trường

Mở repository của nhóm trong VS Code, mở Terminal PowerShell và chạy từ thư mục gốc:

```powershell
cd Lab2
python -m venv .venv
```

Nếu đã có môi trường Python hoạt động, có thể sử dụng lại mà không cần tạo mới.

Cài đặt các thư viện cần thiết cho TV6:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy==2.3.5 gymnasium==1.4.0 pytest==9.2.0
```

Nếu cần chạy notebook hoặc các chức năng khác của nhóm, cài đặt đầy đủ:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu gặp lỗi Windows Long Path khi cài JupyterLab, sử dụng đường dẫn dự án ngắn hơn. Không cần JupyterLab để chạy các bài kiểm thử TV6.

## 3. Hướng dẫn kiểm thử

Chạy từ thư mục Lab2:

```powershell
python -m pytest -q tests/test_tv6_td.py tests/test_tv6_analysis.py tests/test_common.py -rs
```

Hoặc sử dụng đường dẫn trực tiếp đến Python của môi trường ảo nếu chưa kích hoạt venv.

### Kết quả kiểm thử

| Giai đoạn | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Trước tích hợp TV2/TV3 | 23 | 0 | 12 |
| Sau tích hợp TV2/TV3 | 35 | 0 | 0 |

Kết quả kiểm thử trên Windows sau tích hợp:

```text
35 passed in 4.85s
```

Bộ kiểm thử bao gồm:

- Công thức cập nhật TD.
- Q-learning Off-policy.
- SARSA On-policy.
- Xử lý terminal và truncation.
- Chuyển tiếp hành động trong SARSA.
- Lịch epsilon decay.
- Tính tái lập trong smoke test.
- Kiểm tra dữ liệu CSV và NPY.

Chi tiết được trình bày trong `theory/TEST_REPORT.md`.

## 4. Hướng dẫn chạy phân tích thực nghiệm

### 4.1. Kiểm tra baseline

```powershell
python theory/check_baseline.py
```

Kết quả đã xác minh:

```text
deterministic: 27/2000 = 1.35%
slippery: 36/2000 = 1.80%
```

File đầu ra:

`results/tv6/random_baseline_check.csv`

### 4.2. Tổng hợp kết quả thực nghiệm

```powershell
python theory/analyze_results.py
```

Xem kết quả:

```powershell
Get-Content results/tv6/experiment_summary.md -Encoding UTF8
```

Script chỉ đọc và tổng hợp dữ liệu thực nghiệm, không tự tạo số liệu huấn luyện hoặc ghi đè dữ liệu của thành viên khác.

### 4.3. Kiểm tra reward huấn luyện

```powershell
python -c "import numpy as np; from pathlib import Path; files=sorted(Path('results').glob('*_rewards_*.npy')); [(print(f.name, 'Episodes:', len(r), 'First 500:', r[:500].mean(), 'Last 500:', r[-500:].mean())) for f in files for r in [np.load(f, allow_pickle=False)]]"
```

| Thuật toán | Môi trường | Reward TB 500 đầu | Reward TB 500 cuối |
|---|---|---:|---:|
| Q-learning | Deterministic | 0.052 | 0.988 |
| SARSA | Deterministic | 0.052 | 0.992 |
| Q-learning | Slippery | 0.016 | 0.682 |
| SARSA | Slippery | 0.012 | 0.688 |

Các file reward của TV2 và TV3 sử dụng quy ước đặt tên khác với runner chung. Do đó, script tổng hợp có thể hiển thị N/A ở các cột reward.

Không đổi tên hoặc chỉnh sửa file dữ liệu của các thành viên khác. Cần xác nhận seed của các file NPY trước khi ghép chính thức với CSV seed 42.

## 5. Kết quả thực nghiệm hiện tại

| Thuật toán | Môi trường | Success rate | Mean steps |
|---|---|---:|---:|
| Q-learning | Deterministic | 100% | 6.000 |
| SARSA | Deterministic | 100% | 6.000 |
| Q-learning | Slippery | 76.30% | 46.182 |
| SARSA | Slippery | 76.80% | 45.189 |

Nguồn: `results/experiment_results_seed42.csv`.

Cả hai thuật toán đều cải thiện hiệu suất sau huấn luyện. SARSA đạt tỷ lệ thắng cao hơn Q-learning 0,50 điểm phần trăm trong môi trường slippery.

Tuy nhiên, chưa đủ dữ liệu nhiều seeds và số liệu rơi lỗ riêng biệt để khẳng định SARSA luôn tốt hơn hoặc an toàn hơn.

## 6. Hướng dẫn đưa riêng TV6 lên GitHub

Sử dụng repository Git thật đã clone của nhóm, không khởi tạo Git bên trong ZIP.

Từ thư mục gốc repository:

```powershell
git status
git remote -v
git branch --show-current
```

Cập nhật repository trước khi sao chép file nếu working tree sạch:

```powershell
git pull --ff-only origin main
```

Chỉ đưa đúng 11 file thuộc nhiệm vụ TV6 vào staging:

```powershell
git add Lab2/theory/theory_analysis.md
git add Lab2/theory/algorithm_checklist.md
git add Lab2/theory/experiment_analysis.md
git add Lab2/theory/check_baseline.py
git add Lab2/theory/analyze_results.py
git add Lab2/theory/TEST_REPORT.md
git add Lab2/theory/README_TV6.md
git add Lab2/tests/test_tv6_td.py
git add Lab2/tests/test_tv6_analysis.py
git add Lab2/results/tv6/random_baseline_check.csv
git add Lab2/results/tv6/experiment_summary.md
```

Kiểm tra trước khi commit:

```powershell
git diff --cached --stat
git diff --cached --name-only
```

Đảm bảo danh sách staged chỉ chứa đúng 11 file TV6.

```powershell
git commit -m "Lab2: Complete TV6 TD Learning analysis and validation"
git pull --rebase origin main
git push origin main
git status
```

Nếu xảy ra conflict, dừng lại và phối hợp với nhóm để xử lý. Không sử dụng `git push --force`.

Không commit `.venv`, `__pycache__`, `.pytest_cache` hoặc các file không thuộc nhiệm vụ TV6.

## 7. Checklist bàn giao

- [x] Hoàn thành báo cáo lý thuyết.
- [x] Trả lời đầy đủ 5 câu hỏi đề bài.
- [x] Phân tích On-policy và Off-policy.
- [x] Rà soát mã nguồn Q-learning.
- [x] Rà soát mã nguồn SARSA.
- [x] Tái kiểm tra baseline.
- [x] Kiểm thử 35/35 thành công.
- [x] Phân tích reward huấn luyện.
- [x] Phân tích kết quả đánh giá seed 42.
- [x] Hoàn thiện biên bản kiểm thử.
- [ ] Xác nhận nguồn gốc seed của file NPY.
- [ ] Đối chiếu learning curve đầy đủ với TV5.
- [ ] Bổ sung kết quả epsilon decay từ TV4.
- [ ] Bổ sung kết quả nhiều random seeds từ TV7.
- [ ] Commit và push riêng các file TV6.

## 8. Kết luận

TV6 đã hoàn thành các nội dung lý thuyết, rà soát thuật toán, kiểm thử và phân tích thực nghiệm trong phạm vi mã nguồn và dữ liệu hiện có.

Toàn bộ 35 bài kiểm thử đều thành công sau khi tích hợp Q-learning và SARSA.

Các kết quả thực nghiệm bổ sung từ TV4, TV5 và TV7 sẽ tiếp tục được đối chiếu khi các thành viên phụ trách hoàn thành.