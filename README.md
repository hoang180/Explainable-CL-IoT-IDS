# Explainable Continual Learning for Adaptive Intrusion Detection in Evolving IoT Networks

Nghiên cứu thực nghiệm ứng dụng **Class-Incremental Continual Learning (Experience Replay)** kết hợp **XAI (SHAP GradientExplainer)** cho bài toán phát hiện xâm nhập thích ứng trong mạng IoT trên bộ dữ liệu **CIC-IoT2023**.

## Nhóm thực hiện
- **Nguyễn Minh Hoàng** (Nhóm trưởng)
- **Phạm Văn Minh**
- **Nguyễn Xuân Bách**

## Cấu trúc thư mục
- `Report.pdf`: Báo cáo nghiên cứu khoa học hoàn chỉnh (Giai đoạn 1 — baseline đóng băng).
- `CHIA_VIEC_NHOM.md`: Phân công nhiệm vụ, lộ trình thuyết trình và hướng dẫn bảo vệ 3 thành viên.
- `INTEGRATION_GUIDE.md`: Quy định phối hợp 15 điều, chuẩn giao tiếp giữa 3 thành viên, quy trình tích hợp 4 giai đoạn và danh sách vấn đề còn tồn tại.
- `CHANGELOG.md`: Nhật ký thay đổi theo từng giai đoạn phát triển.
- `ke_hoach_de_tai/`: Tài liệu đề cương kế hoạch ban đầu.
- `explainablelot/`: Mã nguồn chính, kịch bản thực nghiệm, kiểm thử và kết quả:
  - `src/`: Xử lý dữ liệu (`data.py`, `preprocessing.py`, `leakage.py`, `sampling.py`, `eda.py`), mô hình MLP (`model.py`), Experience Replay & DER++ (`replay.py`, `train.py`), hiệu chuẩn & SHAP (`calibration.py`, `explain.py`, `explain_drift.py`) và báo cáo (`report.py`).
  - `scripts/`: Tự động hóa pipeline, kiểm tra độ ổn định (`check_robustness.py`), hậu xử lý mô hình cây (`evaluate_pair_specialist.py`, `evaluate_buffer_classifier.py`), thực nghiệm nâng cấp (`run_member1_experiments.py`, `run_improvements.py`) và kiểm định (`validate_run.py`).
  - `tests/`: Bộ 27 unit test kiểm tra giao thức chống rò rỉ dữ liệu (`float64`/`float32`), preprocessing T1-only, sampling, replay/DER++, calibration và SHAP drift.
  - `artifacts/`: Kết quả baseline đóng băng (`real_20261114_170843_824653`), kiểm tra độ ổn định (`robustness_2027_2028`, `robustness_confirm_2029`), nâng cấp dữ liệu TV1 (`member1_data_upgrade_v1`) và cải tiến thuật toán/XAI (`improvements_real`).
  - `report/`: Mã nguồn LaTeX Overleaf (`overleaf/main.tex`), gói zip (`Bao_cao_Overleaf.zip`) và tài liệu hướng dẫn bảo vệ đề tài.

## Kết quả thực nghiệm chính (3 seed, CIC-IoT2023)
| Giai đoạn / Phương pháp | Dataset | Buffer | Macro-F1 cuối | Mức độ quên | FAR Benign |
|---|---|---:|---:|---:|---:|
| Baseline v1 — Fine-tuning | v1 (50.000) | 0 | 0.0868 ± 0.0345 | 0.8854 ± 0.0246 | 100.0% |
| Baseline v1 — ER-2000 | v1 (50.000) | 2.000 | 0.8067 ± 0.0019 | 0.0558 ± 0.0283 | 19.69% ± 1.35% |
| **v2 Pareto Balanced — DER++ (α=0.5, β=1.5)** | **v2 RobustScaler (49.997)** | **2.000** | **0.8269 ± 0.0038** | **0.0620 ± 0.0091** | **18.82% → 15.91% (Cal)** |
| **v2 Pareto Low-Forgetting — ER Class-Balanced** | **v2 RobustScaler (49.997)** | **2.000** | **0.8237 ± 0.0046** | **0.0501 ± 0.0067** | **18.51% → 16.59% (Cal)** |
| **v2 Pareto IoT Edge — DER++-500** | **v2 RobustScaler (49.997)** | **500** | **0.8107 ± 0.0056** | **0.0725 ± 0.0094** | **20.89% → 17.56% (Cal)** |
| v2 Joint Training (Offline Upper Bound) | v2 RobustScaler (49.997) | Toàn bộ | 0.8359 ± 0.0041 | — | 16.05% |

## Chạy Dashboard Demo (Aurora IDS — Offline CSV Simulation)
Cài đặt thư viện trong `explainablelot/requirements.txt`, sau đó chạy từ thư mục `explainablelot/`:

```powershell
cd explainablelot
# Giao diện Web hiện đại Aurora IDS (FastAPI + Liquid Glass + Light/Dark Mode):
python -m uvicorn dashboard.web_server:app --host 127.0.0.1 --port 8501
# Mở trình duyệt tại: http://127.0.0.1:8501

# Hoặc giao diện Streamlit dự phòng:
python -m streamlit run dashboard/app.py
```

Xem hướng dẫn chi tiết cách cài đặt và chạy lại pipeline tại [explainablelot/README.md](explainablelot/README.md).
