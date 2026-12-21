# Báo cáo Tiến độ & Bàn giao Chính thức — Thành viên 1 (Dữ liệu, Preprocessing & Chống Data Leakage)

## 1. Bảng Theo dõi Tiến độ theo Tiêu chí Hoàn thành

| ID | Công việc | Trạng thái | Bằng chứng | Kết quả | Việc còn lại |
|---|---|---|---|---|---|
| M1-01 | Kiểm toán hiện trạng v1 (`50.000` mẫu, 39 đặc trưng) & phát hiện rò rỉ `float32` | **DONE** | `artifacts/member1_data_upgrade_v1/eda/leakage_audit_baseline.json` | Xác minh 3 dòng DoS trùng `float32` và 1 vector cắt ngang `train ↔ test` | Không |
| M1-02 | EDA chuyên sâu (phân bố lớp/25 nhãn con, outlier, tương quan, PCA, DoS/DDoS, dịch chuyển task) | **DONE** | `artifacts/member1_data_upgrade_v1/eda/eda_and_leakage_report.md` + 6 PNG | Phân biệt rõ EDA khám phá vs thống kê Train-T1; xác minh `Number` (`z=952,69`, AUC `0,9997`) | Không |
| M1-03 | Phân tích & Ablation đặc trưng `Number` (kèm đối chiếu đánh đổi Macro-F1 / DDoS / Forgetting) | **EXPERIMENTALLY VERIFIED** | `artifacts/member1_data_upgrade_v1/experiments/member1_experiments_summary.md`, `artifacts/member3_eval_xai_v1/permutation_importance.json` | Bỏ `Number` tăng Macro-F1 (`0,8032 → 0,8210`) & Recall DDoS (`59,1% → 66,8%`) nhưng tăng Forgetting (`0,043 → 0,096`); Permutation Importance của `Number` đạt `0,3303` | Không (đã ghi rõ lý do không kết luận `Number` là leakage khi chưa kiểm chứng mã nguồn tạo CIC-IoT2023) |
| M1-04 | Nâng cấp Preprocessing linh hoạt chỉ fit trên Train-T1 & thí nghiệm đối chứng 11 cấu hình | **DONE** | `src/preprocessing.py`, `artifacts/member1_data_upgrade_v1/experiments/preprocessing_and_ablation_split2026.csv` | `v2_robust` (`0,8234`), `v2_no_number_corr95` (`0,8164`, chọn theo Val `0,8255`); loại bỏ `PCA95` khỏi bộ chính thức do phát sinh 6 overlap `float32` | Không |
| M1-05 | Chốt & kiểm định 3 cấu hình dataset chính thức (split `2026` & xác nhận `2029`, đủ 7 file/thư mục) | **DONE** | `artifacts/member1_handover_v2_final/handover_registry.json`, `tests/test_member1_handover.py` | 6/6 dataset đạt `leakage_passed=true` (`0` overlap `float64`/`float32`/post-transform), khớp SHA-256, khớp `sample_ids` & chỉ mục `train/val/test`, tái tạo transform chuẩn `atol=1e-6` | Không |
| M1-06 | Kiểm toán giao nhau giữa Development split (`2026`) và Confirmation split (`2029`) | **DONE** | `artifacts/member1_handover_v2_final/split_2026_vs_2029_overlap.json` | Ghi nhận minh bạch `1.121` mẫu test giao nhau và `5.266` mẫu `train2026 ∩ test2029` (không gọi split 2029 là tập độc lập hoàn toàn) | Không |
| M1-07 | Kiểm thử tự động (Unit test + Handover verification test) | **DONE** | `tests/test_member1_data.py`, `tests/test_member1_handover.py` | Toàn bộ **34/34 unit test** pass | Không |
| M1-08 | Hierarchical Stratified Sampling & Group/Time-based Split trên dữ liệu CIC-IoT2023 thật | **BLOCKED** | `src/sampling.py`, `scripts/run_hierarchical_and_group_split.py`, `tests/test_member1_data.py` | Đã viết code, đóng gói CLI và pass unit test (`TESTED`), nhưng **chưa thể chạy trên CIC-IoT2023 thật** | Cần bổ sung 299 CSV gốc / `clean.csv` (nhãn con từng dòng) và cột `session_id`/`device_id`/`timestamp` từ PCAP gốc |

---

## 2. Bộ Dataset Chính thức Bàn giao cho Thành viên 2 & 3 (`artifacts/member1_handover_v2_final/`)

Mỗi thư mục chứa đầy đủ **7 file chuẩn**: `dataset.npz`, `pipeline.joblib`, `metadata.json`, `label_mapping.json`, `split_manifest.csv`, `leakage_audit.json`, `data_provenance.json`.

| Dataset | Vai trò | Seed | Dim | Số mẫu | `dataset_id` (SHA-256 rút gọn) | Leakage Audit |
|---|---|---:|---:|---:|---|---|
| `v2_clean_standard_s2026` | Development (đối chứng sạch) | 2026 | 39 | 49.997 | `630b0d597aa5307b...` | PASS (0 overlap) |
| **`v2_robust_s2026`** | **Development (đề xuất chính — giữ 39 đặc trưng)** | 2026 | 39 | 49.997 | `bd83bed1c3275f71...` | PASS (0 overlap) |
| **`v2_no_number_corr95_s2026`** | **Development (đề xuất gọn — 29 đặc trưng, bỏ `Number`)** | 2026 | 29 | 49.997 | `ce1b274aefc91207...` | PASS (0 overlap) |
| `v2_clean_standard_s2029` | Confirmation resample | 2029 | 39 | 49.997 | `c8e0949e7782ee1d...` | PASS (0 overlap) |
| `v2_robust_s2029` | Confirmation resample | 2029 | 39 | 49.997 | `5f58da7c1cc0a035...` | PASS (0 overlap) |
| `v2_no_number_corr95_s2029` | Confirmation resample | 2029 | 29 | 49.997 | `e78f793555356d97...` | PASS (0 overlap) |

## 3. Phân tích Chốt về Đặc trưng `Number` & Hạn chế Chưa thể Xử lý
- **Tại sao bỏ `Number` tăng Macro-F1 & Recall DDoS nhưng lại tăng Forgetting?**
  - Dưới `StandardScaler` fit trên Train T1, `Number` (`10` ở T1 vs `100` ở T2–T4) bùng nổ lên `z = 952,69`, chi phối mạnh các trọng số lớp đầu tiên: giúp mô hình tách rất dễ nhóm T1 (`Benign+Recon`) khỏi nhóm T2–T4 (`DoS+DDoS+Mirai`) (nên Forgetting trên T1 thấp), nhưng đồng thời làm mờ các đặc trưng giao thức tinh để phân biệt `DoS` với `DDoS` (cả hai cùng có `Number = 100`). Khi loại bỏ `Number`, mô hình buộc học ranh giới thực theo giao thức → tách `DoS/DDoS` tốt hơn nhiều (`+8` điểm % Recall DDoS), nhưng ranh giới giữa T1 và T2–T4 trở nên khó hơn nên Forgetting tăng từ `~0,043` lên `~0,096`.
- **Hạn chế chưa thể xử lý trong phạm vi repo hiện tại:**
  1. Chưa kiểm chứng được tương quan theo phiên/thiết bị (`session_id`/`device_id`) do thiếu PCAP/CSV gốc → không tuyên bố đã loại bỏ 100% mọi dạng Data Leakage.
  2. Split `2026` và `2029` đều lấy mẫu lại từ cùng nguồn `49.997` mẫu (có `1.121` mẫu test giao nhau và `5.266` mẫu `train2026 ∩ test2029`), nên chỉ kiểm tra độ nhạy phép chia, không thay thế được một tập dữ liệu ngoài hoàn toàn độc lập.
