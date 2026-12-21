# Quy định Phối hợp & Hướng dẫn Tích hợp Hệ thống (Explainable-CL-IoT-IDS)

## 1. Phân quyền Phạm vi Mã nguồn (3 Thành viên)

| Thành viên | Phạm vi phụ trách | Các file/module chính sở hữu |
|---|---|---|
| **Thành viên 1** (Nguyễn Minh Hoàng) | Dữ liệu, Sampling, Preprocessing, Feature Selection, Chống Data Leakage | `src/protocol.py`, `src/data.py`, `src/preprocessing.py`, `src/leakage.py`, `src/sampling.py`, `src/eda.py`, `scripts/sample_raw.py`, `scripts/curate_candidates.py`, `scripts/inspect_csv.py`, `scripts/run_member1_experiments.py` |
| **Thành viên 2** (Phạm Văn Minh) | Model, Continual Learning, Replay Buffer, Training | `src/model.py`, `src/replay.py`, `src/train.py`, `scripts/evaluate_pair_specialist.py`, `scripts/evaluate_buffer_classifier.py` |
| **Thành viên 3** (Nguyễn Xuân Bách) | Evaluation, Explainable AI (SHAP), Calibration, Dashboard, Reporting | `src/report.py`, `src/explain.py`, `src/explain_drift.py`, `src/calibration.py`, `scripts/compare_explanations.py`, `scripts/validate_run.py`, `scripts/build_documents.py` |

> **Nguyên tắc biên giới:** Không tự ý sửa code thuộc phạm vi thành viên khác khi chưa thống nhất interface. Không ghi đè dataset, checkpoint hay artifact của các giai đoạn trước.

---

## 2. Chuẩn Giao tiếp Dữ liệu (Interface Contracts)

### 2.1. Đầu ra Thành viên 1 → Thành viên 2 (`<dataset_dir>/`)
Đường dẫn bàn giao chính thức đã xác minh: `explainablelot/artifacts/member1_handover_v2_final/` (gồm 3 cấu hình `v2_clean_standard`, `v2_robust`, `v2_no_number_corr95` cho cả split `2026` dev và `2029` confirmation; đã loại bỏ `PCA95`). Mỗi thư mục dataset chứa đầy đủ **7 file**:
- `dataset.npz`: mảng `x` (`float32`, đã chuẩn hóa T1-only), `y` (`int64`, nhãn `0..4`), `ids` (`str`), `train`, `val`, `test`, `background` (chỉ gồm chỉ số `train` thuộc lớp `0, 1`), `raw` (`float64`).
- `pipeline.joblib`: chứa `features`, `medians`, `scaler`, `method`, `dataset_id` (SHA-256 của `dataset.npz`).
- `metadata.json`, `label_mapping.json`, `split_manifest.csv`, `leakage_audit.json` (`passed: true`, `0` overlap mọi tầng), `data_provenance.json`.

### 2.2. Đầu ra Thành viên 2 → Thành viên 3 (`<run_dir>/`)
Đường dẫn bàn giao chính thức đã kiểm định: `explainablelot/artifacts/member2_handover_v2_final/` (gồm `stageA_dev2026_benchmark/`, `stageB_forgetting_opt/`, `stageC_strict_val_audit/`, `stageD_confirm2029/`, và 3 mô hình Pareto chốt tại `BAO_CAO_TIEN_DO_TV2.md`). Mỗi thư mục chạy đều chứa `experiment_manifest.json`, `config.json`, `environment.json`, `source_hashes.json`, `T1.pt..T4.pt` (hoặc `T4.pt` cho `joint`), `metrics.json`, `forgetting.json`, `confusion_T*.json`, `history_T*.json`, `buffer_T*.npz`.
Mỗi checkpoint `T{1..4}.pt` bắt buộc lưu:
- `state_dict`, `features`, `hidden`, `seen`, `seen_classes`, `method`, `seed`, `capacity`, `dataset_id`, `synthetic`, `task`.
- Thành viên 3 khi chạy `calibration.py`, `explain.py`, `explain_drift.py` bắt buộc đối chiếu `checkpoint["dataset_id"] == pipeline["dataset_id"]` và `checkpoint["features"] == pipeline["features"]`.

### 2.3. Chuẩn Manifest cho mọi Experiment (12 trường bắt buộc)
Mỗi thư mục thực nghiệm từ Giai đoạn 3 trở đi cần lưu `experiment_manifest.json` (hoặc tương đương trong `config.json` + `environment.json` + `metrics.json`) gồm đủ 12 thông tin:
1. `experiment_id`
2. `dataset_id` (SHA-256)
3. `source_code_version` (git commit hash + `source_hashes.json`)
4. `model_configuration` (`hidden`, `lr`, `batch_size`, `epochs`, `patience`)
5. `training_seed` (`[42, 43, 44]`)
6. `split_seed` (ví dụ `2026`, xác nhận trên `2029`)
7. `task_order` (mặc định `[[0,1],[2],[3],[4]]`)
8. `replay_strategy` (`finetune`, `er`, `er_balanced`, `er_class_balanced`, `derpp`, `joint`)
9. `buffer_capacity` (`0`, `500`, `2000`, `5000`)
10. `metrics` (`macro_f1`, `forgetting`, `benign_false_alarm_rate`, `recall_*`, `ece`, `drift_*`)
11. `checkpoint_paths` (`T1.pt..T4.pt`)
12. `environment_metadata` (Python, OS, CPU/GPU, phiên bản thư viện)

---

## 3. Trạng thái Quy trình Tích hợp 4 Giai đoạn

- [x] **Giai đoạn 1 — Đóng băng Baseline:** Hoàn tất (`real_20261114_170843_824653`, `robustness_2027_2028`, `robustness_confirm_2029`, commit `80f7fa1`).
- [x] **Giai đoạn 2 — Cải tiến Độc lập:**
  - Thành viên 1: Hoàn tất EDA, sửa `float32` leakage, 11 cấu hình preprocessing/ablation (`artifacts/member1_data_upgrade_v1/`).
  - Thành viên 2 & 3: Hoàn tất `DER++`, `er_class_balanced`, `Temperature Scaling`, định lượng `SHAP drift`, kiểm tra thứ tự task và `strict_buffer` trên baseline đóng băng (`artifacts/improvements_real/`).
- [x] **Giai đoạn 3 — Tích hợp Dữ liệu v2 + Thuật toán Cải tiến:**
  - Hoàn tất tích hợp dataset sạch v2 (`v2_robust` và `v2_no_number_corr95`) với `ER-2000` vs `DER++` + `Temperature Scaling` + ngưỡng cảnh báo + `SHAP/IG` + `BWT/AIA` (`artifacts/member2_cl_upgrade_v1/integration_member1_v2/` & `artifacts/member3_eval_xai_v1/`).
- [x] **Giai đoạn 4 — Xác nhận Held-out, Dashboard & Kiểm định Hệ thống:**
  - Đã xác nhận độc lập trên split bảo vệ `2029` (TV1), hoàn thiện **Streamlit Dashboard 8 trang** (`explainablelot/dashboard/app.py`), benchmarking `psutil` và vượt qua **33/33 unit test**. (Còn lại bước cập nhật chữ/bảng mới vào `main.tex` khi nhóm chốt bản nộp cuối).

---

## 4. Danh sách Vấn đề còn Tồn tại (Open Issues)
1. **Thiếu CSV gốc & Provenance trong repo:** Chưa có 299 CSV thô, `clean.csv`, `*_provenance.csv` (nhãn con từng dòng) và không có cột `session_id` / `device_id` / `timestamp` → chưa thể chạy thực nghiệm `Hierarchical Sampling` và `Group/Time-based Split` trên CIC-IoT2023 thật.
2. **Đánh đổi Forgetting khi loại bỏ `Number`:** Bỏ `Number` giúp tăng Macro-F1 (+1,5–1,8 điểm %) và Recall DDoS (+8 điểm %), nhưng làm tăng Forgetting (`0,043 → 0,096`) với ER thuần — cần kiểm chứng ở Giai đoạn 3 xem `DER++` có khắc phục được phần forgetting này hay không.
3. **FAR Benign còn cao trong bối cảnh mất cân bằng 80/20:** Ở tỷ lệ 80% Benign / 20% Attack, FAR ~20% khiến Attack Precision chỉ đạt ~53–54%. Cần kết hợp hiệu chuẩn nhiệt độ + ngưỡng cảnh báo ở Giai đoạn 3.
4. **Đã khắc phục phụ thuộc gói `shap` & `pdflatex`:** Đã cài `shap 0.51.0` (**38/38 unit test passed, 0 skipped, 0 failed**) và cài MiKTeX 25.12 (`pdflatex`) biên dịch thành công `Report_v2.pdf` (20 trang, `0` lỗi). Chỉ còn 1 hạng mục bị chặn bởi dữ liệu bên ngoài (`M1-08`: thiếu 299 CSV gốc & PCAP để chạy Hierarchical Sampling / Group-based Split trên dữ liệu thô CIC-IoT2023) và 3 chỗ điền MSSV trên trang bìa `main.tex`.
