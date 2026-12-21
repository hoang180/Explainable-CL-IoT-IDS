# Báo cáo EDA Chuyên sâu & Kiểm toán Data Leakage (CIC-IoT2023)

> **Phân biệt phạm vi dữ liệu:**
> - *EDA khám phá (toàn bộ 50.000 mẫu trong `dataset.npz`)*: dùng để hiểu bản chất dữ liệu, sự chồng lấn DoS/DDoS và dịch chuyển phân bố giữa các task.
> - *Thống kê được phép dùng để chọn cấu hình/lọc đặc trưng*: **chỉ tính trên tập Train T1** (`14.000` mẫu Benign + Recon).

## 1. Phân bố 5 lớp chính & 25 nhãn con
- Tổng số mẫu sạch: `50,000` (Benign: 10,000, Recon: 10,000, DoS: 10,000, DDoS: 10,000, Mirai: 10,000).
- Số nhãn con giữ lại: `25`. Mất cân bằng nội bộ rất mạnh: `VulnerabilityScan` (`5.361`), `DoS-UDP_Flood` (`4.389`) so với `DDoS-SlowLoris` (`20`), `DDoS-HTTP_Flood` (`25`), `Recon-PingSweep` (`30`).
- **Nguyên nhân:** Lấy mẫu bottom-k cấp lớp (`sample_raw.py` + `curate_candidates.py`) không bảo đảm độ bao phủ tối thiểu cho các nhãn con hiếm.

## 2. Missing Values, NaN, Inf & Thống kê Bùng nổ Thang đo sau T1-StandardScaler
- Tổng giá trị `NaN` trong raw: `0`, tổng `Inf`: `0`.
- **Top 8 đặc trưng có `max(|z|)` lớn nhất sau khi fit `StandardScaler` trên Train T1:**
| Đặc trưng | Mean Train-T1 | Std Train-T1 | Raw Max | Scaled `max(|z|)` | Tỷ lệ Outlier (IQR) |
|---|---:|---:|---:|---:|---:|
| `Number` | 9.9981 | 0.0945 | 100.0000 | **952.69** | 0.0% |
| `fin_count` | 0.2521 | 0.6011 | 100.0000 | **165.95** | 12.7% |
| `SMTP` | 0.0002 | 0.0070 | 0.5000 | **71.22** | 0.1% |
| `IAT` | 0.0127 | 0.0890 | 6.0880 | **68.27** | 13.3% |
| `rst_count` | 0.4073 | 1.4899 | 100.0000 | **66.84** | 10.3% |
| `Telnet` | 0.0001 | 0.0035 | 0.2000 | **57.39** | 0.1% |
| `syn_count` | 0.8131 | 1.8281 | 100.0000 | **54.26** | 14.0% |
| `cwr_flag_number` | 0.0001 | 0.0038 | 0.2000 | **52.92** | 0.1% |

## 3. Xác minh Chuyên sâu Đặc trưng `Number`
- Trên Train T1: `mean = 9.9981`, `std = 0.0945`.
- Sau `StandardScaler` fit trên Train T1: giá trị chuẩn hóa đạt tối đa **`952.69`** (xác minh khớp với mốc ~`952,69` đã quan sát).
- Khả năng tách riêng của `Number`: ROC-AUC tách **T1 (Benign+Recon) vs Future Tasks (DoS+DDoS+Mirai)** = **`0.9997`**; ROC-AUC tách Benign vs Attack = `0.8748`.
| Lớp | Raw Q25 | Raw Median | Raw Q75 | Raw Max | Scaled Median | Scaled Max |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 10.00 | 10.00 | 10.00 | 10.00 | 0.02 | 0.02 |
| Recon | 10.00 | 10.00 | 10.00 | 10.00 | 0.02 | 0.02 |
| DoS | 100.00 | 100.00 | 100.00 | 100.00 | 952.69 | 952.69 |
| DDoS | 100.00 | 100.00 | 100.00 | 100.00 | 952.69 | 952.69 |
| Mirai | 100.00 | 100.00 | 100.00 | 100.00 | 952.69 | 952.69 |
- **Ý nghĩa trong CIC-IoT2023:** Theo bài báo gốc Neto et al. (Sensors 2023), `Number` là **số gói tin được gom trong một cửa sổ thống kê (packet aggregation window)** — tập CIC-IoT2023 cấu hình cửa sổ 10 gói cho các luồng lưu lượng thấp (`Benign`, `Recon`) và 100 gói cho các luồng tấn công flood (`DoS`, `DDoS`, `Mirai`).
- **Đánh giá nguy cơ Shortcut Learning:** Vì `Number` phản ánh tham số gom cửa sổ lúc trích xuất dataset nhiều hơn là bản chất giao thức, nó tạo ra tín hiệu tách cực mạnh giữa nhóm T1 (`10`) và nhóm T2–T4 (`100`), đồng thời gây bùng nổ z-score lên `952,69` do `std` trên Train T1 rất nhỏ. Tuy nhiên, **không tự động kết luận `Number` là data leakage** mà cần kiểm chứng bằng Ablation Study (giữ vs loại bỏ `Number`).

## 4. Tương quan Đặc trưng (Train T1) & Sự tương đồng DoS vs DDoS
- Phát hiện **`13`** cặp đặc trưng có $|r| \ge 0,90$ (tính trên Train T1 hoặc EDA toàn tập); chi tiết tại `high_correlation_pairs.csv`.
- **Phân tích DoS vs DDoS:** Đa số đặc trưng đơn biến có khả năng tách DoS và DDoS khá hạn chế (đây là nguyên nhân chính khiến recall DDoS của MLP chỉ ~60%). Top 8 đặc trưng tách DoS/DDoS tốt nhất:
| Đặc trưng | DoS Median | DDoS Median | KS-stat | Univariate AUC |
|---|---:|---:|---:|---:|
| `Protocol Type` | 6.0000 | 6.0000 | 0.2542 | 0.6823 |
| `UDP` | 0.0100 | 0.0000 | 0.2755 | 0.6322 |
| `Tot size` | 60.2400 | 60.0200 | 0.1583 | 0.5868 |
| `AVG` | 60.2400 | 60.0200 | 0.1583 | 0.5868 |
| `Tot sum` | 6024.0000 | 6002.0000 | 0.1583 | 0.5868 |
| `Rate` | 15342.1146 | 18830.9159 | 0.1708 | 0.5716 |
| `IAT` | 0.0001 | 0.0001 | 0.1701 | 0.5706 |
| `Time_To_Live` | 64.0000 | 64.0000 | 0.1027 | 0.5691 |

## 5. Kiểm toán Data Leakage trên Dataset Baseline (`real_20261114_170843_824653`)
- Trùng vector `raw float64`: `0` dòng dư, `0` xung đột nhãn.
- Trùng vector `raw float32`: **`3` dòng dư** (thuộc lớp: `{2: 3}`), `0` xung đột.
- Trùng vector **sau preprocessing (`x` float32)**: **`3` dòng dư**.
- Chồng lấn chéo tập (`train ↔ test` ở `float32`): **raw = `1`**, **sau preprocessing = `1`**; `train ↔ val` = `0`, `val ↔ test` = `0`.
- Trạng thái kiểm toán: **FAIL** — Vi phạm: `["Raw float32 cross-split overlap: {'dtype': 'float32', 'train_val': 0, 'train_test': 1, 'val_test': 0, 'total_cross_split': 1}", "Post-preprocessing float32 cross-split overlap: {'dtype': 'float32', 'train_val': 0, 'train_test': 1, 'val_test': 0, 'total_cross_split': 1}"]`.
