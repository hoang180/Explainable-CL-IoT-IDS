# Báo cáo Tiến độ & Xác minh Cuối cùng — Thành viên 3 (Evaluation, Calibration, XAI & Dashboard)

## 1. Bảng Theo dõi Tiến độ theo Tiêu chí Hoàn thành

| ID | Công việc | Trạng thái | Bằng chứng | Kết quả | Việc còn lại |
|---|---|---|---|---|---|
| M3-01 | Xác minh độc lập metrics của các mô hình Pareto TV2 từ checkpoint (`weights_only=True`, khớp `dataset_id`/`features`) | **DONE** | `artifacts/member3_handover_v2_final/final_verified_metrics.csv` | Khớp 100% (`atol=1e-5`) với `metrics.json` của TV2; tính đầy đủ `Macro-F1`, `BWT`, `Forgetting`, `AIA`, `PR-AUC`, `FAR`, `ADR`, `FNR` | Không (`FWT` chưa định nghĩa trong masked-head CIL) |
| M3-02 | Fit Temperature Scaling & chọn ngưỡng cảnh báo trên Validation, lưu `calibration.json` riêng cho từng checkpoint | **DONE** | `artifacts/member3_handover_v2_final/calibrations/*_calibration.json` | 24 file `calibration.json` (8 mô hình × 3 seed) đầy đủ checksum; `v2_robust_derpp_a05_b15` hạ FAR **`18,82% → 15,91%`**, ECE `0,0219 → 0,0190`; `v2_robust_er_class_balanced` hạ ECE **`0,0477 → 0,0265`**, FAR `20,64% → 17,56%` | Không |
| M3-03 | Tích hợp `calibration.json`, hiển thị xác suất hiệu chuẩn vs chưa hiệu chuẩn, cảnh báo manual override & xuất CSV vào Dashboard | **DONE** | `dashboard/web_server.py`, `dashboard/static/index.html`, `dashboard/app.py` | Đã xây dựng giao diện web hiện đại **Aurora IDS** (FastAPI + Liquid Glass + Light/Dark Mode) và giữ nguyên Streamlit dự phòng; tự động load & kiểm tra SHA-256 `calibration.json`, hỗ trợ 29f & 39f, tải kết quả CSV và chạy SHAP cục bộ trên dòng upload | Không |
| M3-04 | Hoàn thiện XAI (4 trường hợp đúng/sai/FA/bỏ sót, Drift T1→T4 trên Prob vs Raw Logit, EG vs IG, Top-$k$ Fidelity) | **DONE** | `artifacts/member3_handover_v2_final/local_explanations_cases.json`, `final_xai_drift.csv`, `final_xai_fidelity.csv` | Có đủ 4 ca giải thích cục bộ cho từng mô hình Pareto, Fidelity dương rõ rệt (`+0,15` đến `+0,19`), khẳng định không đồng nhất SHAP drift với Forgetting | Không |
| M3-05 | Kiểm thử end-to-end chức năng Dashboard (8 trang `AppTest`, chuyển bundle, CSV hợp lệ/thiếu cột/sai kiểu/`NaN`/`Inf`, calibration, SHAP, mismatch `dataset_id`) | **DONE** | `tests/test_member3_handover.py` | Toàn bộ luồng CSV → Preprocessing → Calibration → Prediction → SHAP & tất cả 8 trang `AppTest` pass | Không |
| M3-06 | Cập nhật `requirements.txt` & kiểm thử toàn bộ hệ thống | **DONE** | `requirements.txt`, `python -m unittest discover -s tests -v` | Bổ sung `scipy`, `streamlit`, `fastapi`, `uvicorn`, `python-multipart`, `psutil`, cài `shap 0.51.0`; kết quả test **38/38 passed, 0 skipped, 0 failed** (`27,7s`) | Không |
| M3-07 | Cập nhật báo cáo LaTeX (`main.tex` + `Bao_cao_Overleaf_v2.zip`) và biên dịch PDF mới | **DONE** | `report/overleaf/main.tex`, `report/Bao_cao_Overleaf_v2.zip`, `Report_v2.pdf` | Cài MiKTeX 25.12 (`pdflatex`), biên dịch 2 lượt sạch (`0` lỗi, `0` undefined ref, đủ 12 hình) ra **`Report_v2.pdf` (20 trang, 1.032.665 bytes)**; giữ nguyên `Report.pdf` v1 | Điền 3 MSSV ở trang bìa `main.tex` trước khi nộp chính thức |

## 2. Hướng dẫn Chạy & Demo Cuối
```powershell
cd explainablelot
# 1. Chạy toàn bộ kiểm thử (38/38 passed)
python -m unittest discover -s tests -v

# 2. Chạy Dashboard Web hiện đại Aurora IDS (FastAPI + Liquid Glass + Light/Dark Mode):
python -m uvicorn dashboard.web_server:app --host 127.0.0.1 --port 8501

# Hoặc chạy giao diện Streamlit dự phòng:
python -m streamlit run dashboard/app.py --server.port 8501
```
Mở trình duyệt tại `http://127.0.0.1:8501`: chọn mô hình Pareto ở thanh bên → chuyển đổi Light/Dark mode ở góc trên phải → kiểm tra trang `Overview` / `Experiments` / `Alert & Calibration` → vào `Traffic Detection` để chạy demo 50 luồng thật hoặc tải CSV, kiểm tra schema, xem xác suất đã hiệu chuẩn, cảnh báo theo ngưỡng validation, tải file kết quả CSV và chạy giải thích SHAP cục bộ.
