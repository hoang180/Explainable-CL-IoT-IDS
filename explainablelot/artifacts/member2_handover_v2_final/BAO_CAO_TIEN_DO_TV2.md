# Báo cáo Tiến độ & Bàn giao Chính thức — Thành viên 2 (Continual Learning trên Dataset v2)

## 1. Bảng Theo dõi Tiến độ theo Tiêu chí Hoàn thành

| ID | Công việc | Trạng thái | Bằng chứng | Kết quả | Việc còn lại |
|---|---|---|---|---|---|
| M2-01 | Xác minh hiện trạng & tiếp nhận 6 dataset v2 chính thức từ TV1 (SHA-256, schema, leakage) | **DONE** | `scripts/run_member2_final_handover.py` | 6/6 dataset v2 khớp checksum, schema và `leakage_passed=true` | Không |
| M2-02 | Đối chứng công bằng `Fine-tuning`, `Joint`, `ER`, `DER++`, `ER+KD`, `ER+Reservoir` trên 3 dataset v2 (split `2026`, MLP 128-64, 3 seed) | **DONE** | `artifacts/member2_handover_v2_final/stageA_dev2026_benchmark.csv` | Thiết lập mốc `Joint` v2 (`v2_robust`: `0,8311`, `v2_no_number_corr95`: `0,8319`); `v2_robust + ER+KD` đạt `0,8257`, `DER++` `0,8242`, `ER` `0,8234` | Không |
| M2-03 | Tối ưu Catastrophic Forgetting trên `v2_robust_s2026` theo quy tắc đa tiêu chí công bố trước (chỉ dùng Validation) | **EXPERIMENTALLY VERIFIED** | `artifacts/member2_handover_v2_final/stageB_forgetting_optimization.csv` | Validation chọn #1 `v2_robust_er_class_balanced` (score `0,8613`, Forgetting giảm `0,0907 → 0,0501`) và #2 `v2_robust_derpp_a05_b15` (score `0,8612`, Test F1 **`0,8269`**, Forgetting `0,0620`, FAR `18,82%`) | Không |
| M2-04 | Kiểm định giao thức Validation (`all_seen` vs `strict_buffer`) | **DONE** | `artifacts/member2_handover_v2_final/stageC_validation_protocol.csv` | Dưới `strict_buffer`, `DER++` (`0,8193`, Fgt `0,1085`) giữ ổn định hơn `ER` (`0,8157`, Fgt `0,1213`); ghi rõ `all_seen` không phải strict memory-bounded | Không |
| M2-05 | Đánh giá xác nhận tham số đóng băng trên Confirmation Split `2029` (`v2_robust` & `v2_no_number_corr95`) | **EXPERIMENTALLY VERIFIED** | `artifacts/member2_handover_v2_final/stageD_confirm2029.csv` | `er_class_balanced` cắt Forgetting **giảm hơn một nửa** trên cả 2 dataset (`0,0922 → 0,0468` ở `v2_robust` và `0,1131 → 0,0494` ở `v2_no_number_corr95`); `ER+KD` đạt Macro-F1 confirm cao nhất (`0,8200`) | Không (ghi rõ split 2029 là kiểm tra độ nhạy phép chia, không phải nguồn độc lập) |
| M2-06 | Kiểm định tự động toàn bộ Checkpoint (`weights_only=True`, khớp test Macro-F1) & Buffer + Manifest 12 trường | **DONE** | `artifacts/member2_handover_v2_final/handover_summary.json`, `tests/test_member2_handover.py` | 100% checkpoint & buffer hợp lệ, đủ `experiment_manifest.json`, `config.json`, `environment.json`, `source_hashes.json`; **35/35 unit test** pass | Không |

---

## 2. Lựa chọn Mô hình Cuối cùng theo Pareto Trade-off (3 Vai trò)

Không có một cấu hình duy nhất đứng đầu trên mọi tiêu chí; dựa trên quy tắc đa tiêu chí và xác nhận trên split `2029`, Thành viên 2 chốt **3 mô hình chính thức** bàn giao cho Thành viên 3:

| Vai trò | Cấu hình chốt | Đường dẫn Checkpoint chính thức (`artifacts/member2_handover_v2_final/`) | Macro-F1 (2026 / 2029) | Forgetting (2026 / 2029) | FAR Benign (2026) | Bộ nhớ (KB) |
|---|---|---|---:|---:|---:|---:|
| **1. Cân bằng chung (Balanced)** | `v2_robust` + `DER++` ($\alpha=0,5, \beta=1,5$) / hoặc `ER+KD` ($\lambda=0,5$) | `stageB_forgetting_opt/v2_robust_derpp_a05_b15_s{42,43,44}/` & `stageA_dev2026_benchmark/v2_robust_erkd2000_s*/` | **`0,8269`** / `0,8200` (ER+KD) | `0,0620` / `0,0752` | **`18,82%`** | `422,7` / `427,4` |
| **2. Ưu tiên Giảm Forgetting (Validation #1)** | `v2_robust` + `ER Class-Balanced` (2.000) | `stageB_forgetting_opt/v2_robust_er_class_balanced_s{42,43,44}/` (confirm: `stageD_confirm2029/v2_robust_c2029_val_selected_s*/`) | `0,8237` / `0,8152` | **`0,0501` / `0,0468`** | `20,64%` | **`373,8`** |
| **3. Tài nguyên Hạn chế IoT (Edge)** | `v2_robust` + `DER++-500` (hoặc `v2_no_number_corr95` + `ER Class-Balanced`) | `stageA_dev2026_benchmark/v2_robust_derpp500_iot_s{42,43,44}/` | `0,8107` | `0,0963` | `22,69%` | **`145,8`** |

## 3. Cấu hình nào Cải thiện và Cấu hình nào Không Cải thiện
- **Cải thiện rõ rệt:**
  - `er_class_balanced` trên `v2_robust` và `v2_no_number_corr95` giải quyết triệt để vấn đề tăng Forgetting (giảm từ `0,091–0,113` xuống `0,047–0,050`, tức **giảm >50% mức quên**) mà **không tốn thêm bộ nhớ teacher/logits**.
  - `derpp_a05_b15` ($\alpha=0,5, \beta=1,5$) cải thiện đồng thời cả 3 chỉ số so với `derpp` mặc định ($\alpha=0,2, \beta=1,0$): Macro-F1 `0,8242 → 0,8269`, Forgetting `0,0907 → 0,0620`, FAR `19,89% → 18,82%`.
  - `v2_robust_erkd2000` giữ Macro-F1 xác nhận cao nhất trên split `2029` (`0,8200`) và Recall DDoS cao nhất (`71,36%` trên 2026).
- **Không cải thiện / Kém hơn kỳ vọng:**
  - `er_reservoir2000` trên `v2_robust` (`0,8190`, Fgt `0,0857`) kém hơn `random_balanced` (`0,8234`, Fgt `0,0687`).
  - `derpp_a10_b10` (tăng $\alpha$ quá cao lên `1,0`) không vượt `derpp_a05_b15` (`0,8236`, Fgt `0,0808`).
