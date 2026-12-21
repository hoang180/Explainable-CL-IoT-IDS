# CHANGELOG — Explainable-CL-IoT-IDS

Mọi thay đổi tuân thủ **15 Quy định Phối hợp** và **Quy trình Tích hợp 4 Giai đoạn** (xem [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)). Không ghi đè dataset hay artifact của các giai đoạn trước.

---

## [Giai đoạn 2] — Cải tiến Độc lập theo Phân công (Base commit: `80f7fa1`)

### Thành viên 1 — Dữ liệu, Preprocessing, Feature Selection & Chống Data Leakage
- **Mã nguồn mới/cập nhật:**
  - `explainablelot/src/leakage.py`: Kiểm toán rò rỉ đa tầng (`raw float64`, `raw float32`, `transformed float32`, xung đột nhãn, chồng lấn `train/val/test`, kiểm tra `background` T1) với cơ chế `fail-fast`.
  - `explainablelot/src/preprocessing.py`: Hỗ trợ cấu hình linh hoạt chỉ fit trên Train T1 (`standard`, `minmax`, `robust`, `log_standard`, `standard_clip`, `corr_threshold`, `drop_features`, `pca_variance`) kèm kiểm tra schema.
  - `explainablelot/src/data.py`: Bổ sung khử trùng `float32` trước chia tập và kiểm toán `fail-fast` tự động (giữ tương thích ngược 100% với CLI cũ).
  - `explainablelot/src/sampling.py`: Bổ sung `hierarchical_stratified_indices`, `group_stratified_split`, `time_based_split`.
  - `explainablelot/src/eda.py` & `explainablelot/scripts/run_member1_experiments.py`.
  - `explainablelot/tests/test_member1_data.py`: Bổ sung 3 nhóm unit test cho `leakage`, `preprocessing` T1-only và `sampling`.
- **Thực nghiệm & Artifact (`explainablelot/artifacts/member1_data_upgrade_v1/`):**
  - Xác minh bản gốc `real_20261114_170843_824653` có 3 dòng DoS trùng ở `float32` và 1 vector trùng `train ↔ test`.
  - Xác minh đặc trưng `Number` đạt `z = 952,69` sau T1-`StandardScaler` và có ROC-AUC = `0,9997` tách T1 vs T2–T4.
  - Đóng gói dataset sạch `v2_clean_float32` (49.997 mẫu, 0 overlap `raw float32`), chọn `v2_no_number_corr95` theo Validation Macro-F1 (`0,8255`), xác nhận độc lập trên split `2029` (`0,8151 ± 0,0049` vs `0,7987 ± 0,0056` baseline).
  - Ghi nhận trung thực đánh đổi: bỏ `Number` tăng Macro-F1 và Recall DDoS (+8 điểm %), nhưng tăng Forgetting (`0,043 → 0,096`); `PCA-95%` làm giảm Recall DDoS (`49,84%`) và phát sinh 6 overlap `float32`.

### Thành viên 2 — Kiến trúc Mô hình, Thuật toán CL & Chiến lược Replay Buffer
- **Mã nguồn mới/cập nhật:**
  - `explainablelot/src/cl_methods.py`: Cài đặt `EWCState` (Fisher Information Matrix đường chéo), `freeze_teacher` & `kd_loss` (LwF / ER+KD) và `estimate_memory_bytes` (đo chi phí bộ nhớ minh bạch theo KB).
  - `explainablelot/src/model.py`: Bổ sung `DeepMLP`, `ResidualMLP`, `build_model`, `count_parameters` và mở rộng `SeenProbabilities` hỗ trợ thứ tự lớp bất kỳ (`seen_classes`).
  - `explainablelot/src/replay.py`: Bổ sung đầy đủ 6 chiến lược buffer (`random_balanced`, `reservoir`, `herding`, `kmeans`, `diversity`, `uncertainty`) và `update_derpp_buffer`.
  - `explainablelot/src/train.py`: Tích hợp `ewc`, `lwf`, `er_kd`, `derpp`, `er_class_balanced`, 4 thứ tự task A/B/C/D, kiến trúc tùy chọn và regularizers (`weight_decay`, `grad_clip`, `use_cosine_lr`, `dropout`).
  - `explainablelot/scripts/run_member2_experiments.py` & `explainablelot/tests/test_member2_cl.py`.
- **Thực nghiệm & Artifact (`explainablelot/artifacts/member2_cl_upgrade_v1/`, manifest 12 trường):**
  - Đối chứng tái lập `ER-2000` trên baseline đóng băng: `0,8029` vs v1 `0,8067` (chênh `0,0038` do khác phiên bản PyTorch/NumPy).
  - So sánh 7 thuật toán CL (cùng MLP 13.701 tham số): `EWC` (`0,1351`) và `LwF` (`0,0729`) quên nặng trong CIL không Task-ID; **`ER+KD`** giảm quên thấp nhất (`0,0509`), **`DER++-2000`** đạt Macro-F1 cao nhất (`0,8098 ± 0,0022`, FAR `18,58%`, 422,7 KB), và **`DER++-500`** (`0,7971`, quên `0,0653`, chỉ `145,8 KB`) phù hợp nhất cho IoT giới hạn bộ nhớ.
  - So sánh 6 chiến lược buffer: `random_balanced` (`0,8029`) & `reservoir` (`0,8007`, quên thấp nhất `0,0477`) hiệu quả nhất; `uncertainty` kém nhất (`0,7274`).
  - 4 thứ tự task A/B/C/D: `DER++` vượt trội `ER` ở thứ tự B (`0,8032` vs `0,7325`) và C (`0,7664` vs `0,7337`).
  - Kiến trúc & tối ưu: `DeepMLP` (`0,8114`) tăng quên gấp đôi (`0,1394`); `ResMLP` (`0,8067`) và `mlp_opt_reg` (`0,7919`) không vượt `MLP` gốc (`0,8098`, quên `0,0682`).
  - **Tích hợp có kiểm soát với dataset v2 của Thành viên 1:** `v2_robust + DER++-2000` đạt **`0,8242 ± 0,0020`** (vượt cả Joint v1 `0,8204`); `v2_no_number_corr95 (29 đặc trưng) + DER++-2000` đạt `0,8180 ± 0,0050` (Recall DDoS `68,36%`).

### Thành viên 3 — Đánh giá Toàn diện (BWT/AIA), XAI Fidelity, Calibration, Benchmarking & Dashboard
- **Mã nguồn mới/cập nhật:**
  - `explainablelot/src/evaluation.py`: Hệ thống chỉ số đầy đủ Classification + IDS (`FPR/FAR`, `FNR`, `ADR`, `Attack Precision`, `PR-AUC`, `ROC-AUC`, `FA/10k Benign`) + Continual Learning (`Forgetting`, `BWT`, `AIA`, `Stability`, `Plasticity`), chọn ngưỡng cảnh báo đã hiệu chuẩn trên validation và kiểm định thống kê cặp (`paired_comparison_stats` với bootstrap 95% CI, Cohen's $d$, paired $t$-test).
  - `explainablelot/src/explain_drift.py`: Mở rộng thêm `integrated_gradients`, `permutation_importance`, `RawLogitOutput` (so sánh drift trên cả Softmax và Raw Logit qua T1→T4) và `evaluate_fidelity` (Top-$k$ feature removal thay bằng median Train-T1).
  - `explainablelot/dashboard/app.py`: Ứng dụng **Streamlit Dashboard 8 trang** (`Overview`, `Dataset Analysis`, `Experiment Comparison`, `Continual Learning`, `Traffic Detection`, `Explainability`, `Alert Analysis`, `Benchmark`) chỉ tải artifact đáng tin cậy, kiểm tra động `dataset_id` và feature schema.
  - `explainablelot/scripts/run_member3_evaluation.py` & `explainablelot/tests/test_member3_eval.py`.
- **Thực nghiệm & Artifact (`explainablelot/artifacts/member3_eval_xai_v1/`):**
  - **Đánh giá tích hợp Giai đoạn 3:** `v2_robust + DER++-2000` đạt Macro-F1 **`0,8242 ± 0,0020`** (PR-AUC `0,9929`, ADR `94,90%`, vượt `er2000_v1` +2,13 điểm %, $p = 0,0028$, Cohen's $d = 10,96$); sau Temperature Scaling + ngưỡng validation, FAR giảm từ `19,89% → 16,67%` (Macro-F1 vẫn `0,8231`, ECE giảm `0,0249 → 0,0192`).
  - `v2_no_number_corr95 + DER++-2000` (29 đặc trưng) đạt ECE tốt nhất (`0,0187 → 0,0118`), loại bỏ hoàn toàn sự lệ thuộc shortcut `Number` (Permutation Importance của `Number` trên bản 39 đặc trưng lên tới `0,3303`, gấp 3,5 lần đặc trưng đứng thứ 2).
  - **Phát hiện XAI quan trọng:** `EWC` có SHAP Cosine T1→T4 rất cao (`0,9890`) nhưng `Pred Consistency = 0,1500` và `BWT = -0,8984` → chứng minh **SHAP drift thấp không đồng nghĩa không quên** nếu không đối chiếu với Recall/BWT.
  - **Benchmarking (`psutil`):** Độ trễ suy luận đơn mẫu (batch=1) chỉ `0,023–0,025 ms`, SHAP Expected Gradients `0,50–0,61 ms/mẫu`, nhưng tiền xử lý qua pandas DataFrame tốn `3,7–5,8 ms/mẫu` (~150× chậm hơn model inference).

### Hoàn thiện & Bàn giao Chính thức Thành viên 1 (`member1_handover_v2_final`)
- Tạo script `explainablelot/scripts/finalize_member1_handover.py` và bộ test kiểm định `explainablelot/tests/test_member1_handover.py`.
- Đóng gói và xác minh **6 dataset chính thức** (3 cấu hình `v2_clean_standard`, `v2_robust`, `v2_no_number_corr95` × 2 split `2026` dev & `2029` confirmation; loại bỏ `PCA95` do phát sinh 6 overlap `float32`).
- Mỗi thư mục dataset có đủ 7 file bàn giao chuẩn (`dataset.npz`, `pipeline.joblib`, `metadata.json`, `label_mapping.json`, `split_manifest.csv`, `leakage_audit.json`, `data_provenance.json`), đạt `0` overlap ở `raw float64`, `raw float32` và `transformed float32`, khớp SHA-256 và tái tạo transform `atol=1e-6`.
- Kiểm toán và công khai độ giao nhau giữa split `2026` và `2029` (`split_2026_vs_2029_overlap.json`: `1.121` mẫu test giao nhau, `5.266` mẫu `train2026 ∩ test2029`).
- Xuất báo cáo tiến độ chuẩn 6 trạng thái tại `explainablelot/artifacts/member1_handover_v2_final/BAO_CAO_TIEN_DO_TV1.md`.

### Hoàn thiện & Bàn giao Chính thức Thành viên 2 (`member2_handover_v2_final`)
- Tạo script `explainablelot/scripts/run_member2_final_handover.py` và bộ test kiểm định `explainablelot/tests/test_member2_handover.py`.
- Thực hiện đối chứng công bằng trên 3 dataset v2 chính thức của TV1 (bổ sung mốc `Joint` v2 còn thiếu: `v2_robust_joint = 0,8311`, `v2_no_number_corr95_joint = 0,8319`).
- Tối ưu Catastrophic Forgetting bằng lưới có kiểm soát theo quy tắc đa tiêu chí công bố trước (chỉ dùng Validation): `v2_robust_er_class_balanced` đứng #1 Validation (`0,8613`), hạ Forgetting xuống `0,0501` (dev 2026) và **`0,0468`** (confirm 2029) / **`0,0494`** trên `v2_no_number_corr95_s2029`; `v2_robust_derpp_a05_b15` đạt Test Macro-F1 cao nhất (`0,8269`, Forgetting `0,0620`, FAR `18,82%`).
- So sánh `all_seen` vs `strict_buffer`, xác nhận đóng băng trên split `2029`, và kiểm định tự động 100% checkpoint & buffer kèm báo cáo tiến độ `BAO_CAO_TIEN_DO_TV2.md`.

### Hoàn thiện & Xác minh Cuối cùng Thành viên 3 (`member3_handover_v2_final`)
- Tạo `explainablelot/scripts/run_member3_final_handover.py` và `explainablelot/tests/test_member3_handover.py`.
- Xác minh lại toàn bộ metrics từ checkpoint của 3 mô hình Pareto TV2 + baseline v1 (khớp `atol=1e-5`), xuất 24 file `calibration.json` (kèm `checkpoint_sha256`, `temperature`, `alert_threshold`) và 4 trường hợp giải thích cục bộ (`benign_correct`, `attack_correct`, `false_alarm`, `missed_attack`).
- Nâng cấp giao diện Dashboard: xây dựng ứng dụng web hiện đại **Aurora IDS** (`explainablelot/dashboard/web_server.py` + `explainablelot/dashboard/static/index.html`, FastAPI + Chart.js + Liquid Glass + Light/Dark Mode toggle) và nâng cấp `explainablelot/dashboard/app.py` (Streamlit dự phòng) tự động nạp & kiểm tra SHA-256 `calibration.json`, hiển thị xác suất hiệu chuẩn vs chưa hiệu chuẩn, cảnh báo khi chỉnh ngưỡng thủ công, xuất file CSV dự đoán và chạy SHAP cục bộ trên dòng upload.
- Cập nhật `explainablelot/requirements.txt` (`scipy`, `streamlit`, `fastapi`, `uvicorn`, `python-multipart`, `psutil`, `shap>=0.48,<1`), đồng bộ `main.tex` & `Bao_cao_Overleaf_v2.zip`, cài **MiKTeX 25.12 (`pdflatex`)** và biên dịch thành công **`Report_v2.pdf`** (20 trang, `1.032.665` bytes, `0` lỗi, giữ nguyên `Report.pdf` v1).

### Kiểm thử & Tài liệu
- Đã cài `shap 0.51.0` và chạy lại toàn bộ bộ kiểm thử `python -m unittest discover -s tests -v`: **38/38 passed, 0 skipped, 0 failed** (bao gồm `AppTest` cả 8 trang Dashboard và luồng end-to-end CSV → Calibration → Prediction → SHAP).
- Cập nhật `README.md`, `CHIA_VIEC_NHOM.md`, `INTEGRATION_GUIDE.md` và `CHANGELOG.md`.

---

## [Giai đoạn 1] — Đóng băng Baseline (Commit: `80f7fa1`)
- **Dataset đóng băng:** `explainablelot/artifacts/real_20261114_170843_824653/processed/dataset.npz`
  - `dataset_id` (SHA-256): `7042ad2d69c0494efd283e9aaeeae49a6835e6cf5d3ca65d3ba1e3eeeed4df11`
  - 50.000 mẫu CIC-IoT2023 (5 lớp cân bằng, 39 đặc trưng, split seed `2026`, 70/15/15).
- **Kết quả baseline đóng băng (3 seed `42, 43, 44`):**
  - Fine-tuning: Macro-F1 `0,0868 ± 0,0345` | Forgetting `0,8854` | FAR `100,0%`
  - ER-2000: Macro-F1 `0,8067 ± 0,0019` | Forgetting `0,0558` | FAR `19,69%`
  - Joint (offline): Macro-F1 `0,8204 ± 0,0027` | FAR `17,07%`
- **Kiểm tra độ ổn định & hậu xử lý cây:** `robustness_2027_2028`, `robustness_confirm_2029`.
