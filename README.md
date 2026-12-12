# Explainable Continual Learning for Adaptive Intrusion Detection in Evolving IoT Networks

Nghiên cứu thực nghiệm ứng dụng **Class-Incremental Continual Learning (Experience Replay)** kết hợp **XAI (SHAP GradientExplainer)** cho bài toán phát hiện xâm nhập thích ứng trong mạng IoT trên bộ dữ liệu **CIC-IoT2023**.

## Nhóm thực hiện
- **Nguyễn Minh Hoàng** (Nhóm trưởng)
- **Phạm Văn Minh**
- **Nguyễn Xuân Bách**

## Cấu trúc thư mục
- `Report.pdf`: Báo cáo nghiên cứu khoa học hoàn chỉnh.
- `ke_hoach_de_tai/`: Tài liệu đề cương kế hoạch ban đầu.
- `explainablelot/`: Mã nguồn chính, kịch bản thực nghiệm, kiểm thử và kết quả:
  - `src/`: Xử lý dữ liệu, mô hình MLP (`39 -> 128 -> 64 -> 5`), Experience Replay, huấn luyện, SHAP và xuất báo cáo.
  - `scripts/`: Các script tự động hóa pipeline, kiểm tra độ ổn định (`check_robustness.py`), hậu xử lý mô hình cây (`evaluate_pair_specialist.py`, `evaluate_buffer_classifier.py`) và kiểm định kết quả (`validate_run.py`).
  - `tests/`: Bộ unit test kiểm tra giao thức chống rò rỉ dữ liệu, khử trùng vector và logic replay.
  - `artifacts/`: Toàn bộ kết quả chạy thực nghiệm thật trên 50.000 mẫu CIC-IoT2023 (`real_20261114_170843_824653`), kiểm tra độ ổn định đa phép chia (`robustness_2027_2028`, `robustness_confirm_2029`) và smoke test.
  - `report/`: Mã nguồn LaTeX Overleaf (`overleaf/main.tex`), gói zip (`Bao_cao_Overleaf.zip`) và tài liệu hướng dẫn bảo vệ đề tài.

## Kết quả thực nghiệm chính (3 seed, CIC-IoT2023)
| Phương pháp | Buffer | Macro-F1 cuối | Mức độ quên | FAR Benign |
|---|---:|---:|---:|---:|
| Fine-tuning | 0 | 0.0868 ± 0.0345 | 0.8854 ± 0.0246 | 100.0% |
| **ER-2000** | **2.000** | **0.8067 ± 0.0019** | **0.0558 ± 0.0283** | **19.69% ± 1.35%** |
| Joint Training (Offline) | Toàn bộ | 0.8204 ± 0.0027 | — | 17.07% ± 2.14% |

Xem hướng dẫn chi tiết cách cài đặt và chạy lại pipeline tại [explainablelot/README.md](explainablelot/README.md).
