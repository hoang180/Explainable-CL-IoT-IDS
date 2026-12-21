# Báo cáo Thay đổi Trước/Sau Cải tiến & Bàn giao Pipeline Dữ liệu (Thành viên 1)

## 1. Tóm tắt Hiện trạng & Những gì đã Cải tiến

| Hạng mục | Trước cải tiến (`v1`) | Sau cải tiến (`v2`) | File mã nguồn |
|---|---|---|---|
| **Khử trùng & Chống rò rỉ** | Chỉ khử trùng `float64` (SQLite); vẫn lọt **3 dòng DoS trùng `float32`** và **1 vector trùng `train ↔ test`** | Khử trùng cả `float64` lẫn `float32` trước khi chia tập + kiểm toán đa tầng tự động `fail-fast` | `src/leakage.py`, `src/data.py` |
| **Tiền xử lý (Preprocessing)** | Cố định `StandardScaler` fit trên Train T1 (khiến `Number` vọt lên `z = 952,69`) | Hỗ trợ linh hoạt `standard`, `minmax`, `robust`, `log_standard`, `standard_clip`, `corr_threshold`, `drop_features`, `pca_variance` — **100% chỉ fit trên Train T1** | `src/preprocessing.py`, `src/data.py` |
| **EDA & Kiểm toán `Number`** | Chưa có module EDA chuyên sâu; chưa kiểm định tác động của `Number` | Module EDA xuất 6 biểu đồ PNG, CSV/JSON thống kê, phân tích DoS/DDoS, dịch chuyển task và Ablation `Number` | `src/eda.py`, `artifacts/member1_data_upgrade_v1/eda/` |
| **Lấy mẫu & Chia tập nâng cao** | Chỉ có bottom-k cấp lớp (mất cân bằng nhãn con mạnh: `20` vs `5.361`) và random stratified split | Bổ sung `hierarchical_stratified_indices` (bảo đảm bao phủ tối thiểu nhãn con), `group_stratified_split` (0 chồng lấn nhóm), `time_based_split` | `src/sampling.py` |
| **Kiểm thử tự động** | 20 unit test | **27 unit test** (thêm unit test cho rò rỉ `float32`, bất biến T1-only của 5 scaler/PCA/pruning, hierarchical/group/time split) | `tests/test_member1_data.py` |

## 2. Dữ liệu còn thiếu & Hướng dẫn cho Phần bị chặn
Các thành phần sau **không có trong repository hiện tại** (tuyệt đối không giả lập):
1. **299 file CSV thô CIC-IoT2023** (`C:\IoT\explainablelot\data\...`), `sample.csv`, `clean.csv` và các file `*_provenance.csv` chứa nhãn con từng dòng.
2. **Cột metadata `session_id` / `device_id` / `timestamp`**: Bộ CSV đặc trưng 39 cột của CIC-IoT2023 chỉ chứa đặc trưng thống kê gói tin dạng số, không có địa chỉ IP, session ID hay timestamp.

**Cách chạy khi có đủ dữ liệu gốc:**
- Khi có `clean.csv` (có cột nhãn con `label`) → gọi `src.sampling.hierarchical_stratified_indices(classes, subclasses, per_class=10000, min_subclass_coverage=100, seed=2026)` để tạo tập dữ liệu cân bằng nhãn con tốt hơn.
- Khi trích xuất lại từ PCAP gốc (có `device_id`/`session_id` hoặc `timestamp`) → gọi `src.sampling.group_stratified_split(y, groups)` hoặc `src.sampling.time_based_split(y, timestamps)`.

## 3. Đầu ra Bàn giao cho Thành viên 2 (Huấn luyện CL & Mô hình)
Thành viên 2 có thể nạp trực tiếp các bộ dữ liệu đã quản lý phiên bản (kèm checksum SHA-256 `dataset_id`, `pipeline.joblib`, `metadata.json` và `leakage_audit` đạt `0` overlap `raw float32`):
1. **Bản sạch chuẩn hóa mặc định (tương thích 100% báo cáo gốc, 39 đặc trưng):**  
   `explainablelot/artifacts/member1_data_upgrade_v1/experiments/datasets/v2_clean_standard_s2026/`
2. **Bản tối ưu theo Validation (29 đặc trưng: bỏ `Number` + lọc tương quan `|r_T1| > 0,95`, Macro-F1 `0,8164` trên 2026 và `0,8151` trên 2029):**  
   `explainablelot/artifacts/member1_data_upgrade_v1/experiments/datasets/v2_no_number_corr95_s2026/`
3. **Bản `RobustScaler` (39 đặc trưng, Macro-F1 cao nhất `0,8234`, FAR Benign thấp nhất `18,91%`):**  
   `explainablelot/artifacts/member1_data_upgrade_v1/experiments/datasets/v2_robust_s2026/`
4. **Bản bỏ `Number` + `StandardScaler` (38 đặc trưng, Macro-F1 `0,8210` trên 2026 và `0,8142` trên 2029):**  
   `explainablelot/artifacts/member1_data_upgrade_v1/experiments/datasets/v2_no_number_standard_s2026/`

> Lưu ý cho Thành viên 2: Khi load checkpoint hoặc chạy SHAP, dùng `pipeline.joblib` đi kèm đúng thư mục dataset và kiểm tra khớp `dataset_id` + `features` (số chiều đầu vào `data["x"].shape[1]` là `39`, `38` hoặc `29` tùy cấu hình).

## 4. Hướng dẫn Chạy lại
Chạy từ thư mục `explainablelot/`:
```powershell
# 1. Chạy toàn bộ 27 unit test
python -m unittest discover -s tests -v

# 2. Chạy EDA chuyên sâu & kiểm toán Data Leakage
python -c "from src.eda import run_eda; run_eda('artifacts/real_20261114_170843_824653/processed', 'artifacts/member1_data_upgrade_v1/eda')"

# 3. Chạy chuỗi thực nghiệm đối chứng (11 cấu hình preprocessing/ablation + split 2029 + imbalanced + size sensitivity)
python -m scripts.run_member1_experiments --source-data artifacts/real_20261114_170843_824653/processed --baseline-runs artifacts/real_20261114_170843_824653/runs --out artifacts/member1_data_upgrade_v1/experiments
```
