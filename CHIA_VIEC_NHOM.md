# Giới thiệu Đề tài & Phân công Nhóm (3 Thành viên)

**Tên đề tài:** *Explainable Continual Learning for Adaptive Intrusion Detection in Evolving IoT Networks*  
*(Học liên tục có khả năng giải thích cho hệ thống phát hiện xâm nhập thích ứng trong mạng IoT biến đổi)*

**Nhóm thực hiện:**
- **Nguyễn Minh Hoàng** (Nhóm trưởng) — Phụ trách **Phần 1**: Bài toán IoT IDS, Dữ liệu CIC-IoT2023 & Tiền xử lý Chống rò rỉ
- **Phạm Văn Minh** — Phụ trách **Phần 2**: Mô hình MLP, Học liên tục (CL), Experience Replay & Hậu xử lý Mô hình cây
- **Nguyễn Xuân Bách** — Phụ trách **Phần 3**: Đánh giá Thực nghiệm, Kiểm tra Độ ổn định, Giải thích SHAP & Demo Pipeline

---

## 1. Giới thiệu về Chủ đề Nghiên cứu

### 1.1. Bối cảnh và Động lực
Các hệ thống phát hiện xâm nhập (**IDS**) truyền thống thường được huấn luyện một lần trên tập dữ liệu tĩnh. Tuy nhiên, môi trường **IoT** liên tục xuất hiện các thiết bị, giao thức và nhóm tấn công mới. Nếu huấn luyện lại mô hình từ đầu mỗi khi có tấn công mới sẽ tốn kém tài nguyên và dữ liệu; ngược lại, nếu chỉ cập nhật mô hình trên dữ liệu mới (**Fine-tuning**), mạng nơ-ron sẽ gặp hiện tượng **quên thảm khốc (Catastrophic Forgetting)** — mất khả năng nhận diện các lớp tấn công đã học trước đó.

Bên cạnh đó, trong an ninh mạng, người vận hành cần hiểu *vì sao* mô hình đưa ra cảnh báo để kiểm chứng độ tin cậy, tránh "hộp đen".

### 1.2. Mục tiêu và Phạm vi Đề tài
Đề tài mô phỏng ngoại tuyến một hệ thống IoT IDS học tăng dần theo lớp (**Class-Incremental Learning**, không dùng Task-ID lúc suy luận) trên dữ liệu thực tế **CIC-IoT2023**, với 4 trụ cột chính:
1. **Đánh giá hiện tượng quên:** So sánh **Fine-tuning** (baseline), **Experience Replay (ER)** với các mức bộ nhớ đệm `500 / 2.000 / 5.000` mẫu (và biến thể tái cân bằng loss `er_balanced`), và **Joint training** (mốc tham chiếu offline học đồng thời 5 lớp).
2. **Kiểm soát chặt chẽ chống rò rỉ dữ liệu:** Chuẩn hóa dữ liệu (`median`, lọc cột rỗng, `StandardScaler`) chỉ fit trên tập train của task đầu tiên (T1) rồi đóng băng; khử trùng vector đặc trưng trước khi chia tập.
3. **Kiểm chứng độ ổn định & cải thiện quyết định cuối T4:** Lặp lại thực nghiệm trên 3 phép chia mới (`seed 2027, 2028, 2029`) và đánh giá hai hướng hậu xử lý chỉ dùng dữ liệu trong replay buffer cuối T4: (a) **ngưỡng cảnh báo (*alert margin*) + cây phụ DoS/DDoS**, và (b) **tổ hợp MLP + cây 5 lớp** (`HistGradientBoosting`).
4. **Giải thích mô hình bằng SHAP:** Sử dụng **SHAP GradientExplainer (Expected Gradients)** với tập background cố định từ train T1 để quan sát đóng góp từng đặc trưng lưu lượng và theo dõi sự dịch chuyển giải thích (*explanation drift*) qua các giai đoạn học.

> **Lưu ý phạm vi:** Đây là nghiên cứu mô phỏng ngoại tuyến trên dữ liệu đặc trưng dạng bảng (CSV), chưa triển khai bắt gói tin trực tiếp trên mạng thật và chưa phải hệ thống IPS tự động chặn kết nối.

### 1.3. Tóm tắt Thực nghiệm & Kết quả Chính

#### A. Thí nghiệm chính (Split seed `2026`, 50.000 mẫu sạch, 3 seed huấn luyện `42, 43, 44`)
- **Dữ liệu:** Từ 299 file CSV (~46,25 triệu dòng thô, 39 đặc trưng) thuộc CIC-IoT2023 → lọc pool 20.000/lớp → khử trùng SHA-256 & loại 733 vector mâu thuẫn nhãn → còn **50.000 mẫu sạch** (10.000 mẫu/lớp cho 5 lớp: `Benign`, `Recon`, `DoS`, `DDoS`, `Mirai`), chia tỷ lệ cố định `70% train / 15% validation / 15% test`.
- **Lộ trình 4 Task:** `T1: Benign + Recon` (2 lớp) → `T2: + DoS` (3 lớp) → `T3: + DDoS` (4 lớp) → `T4: + Mirai` (5 lớp).
- **Kiến trúc:** MLP `39 → 128 → 64 → 5` (ReLU, 13.701 tham số), Adam (`lr = 0,001`), tối đa 40 epoch, early stopping `patience = 6` theo Macro-F1 validation các lớp đã gặp.
- **Kết quả cuối T4 (mean ± std):**
  | Phương pháp | Buffer | Macro-F1 cuối | Forgetting (recall lớp cũ) | FAR Benign |
  |---|---:|---:|---:|---:|
  | Fine-tuning | 0 | `0,0868 ± 0,0345` | `0,8854 ± 0,0246` | `100,0%` |
  | ER-500 | 500 | `0,7883 ± 0,0108` | — | — |
  | **ER-2000** | **2.000** | **`0,8067 ± 0,0019`** | **`0,0558 ± 0,0283`** | **`19,69% ± 1,35%`** |
  | ER-5000 | 5.000 | `0,8000 ± 0,0028` | — | — |
  | Joint training (offline) | Toàn bộ | `0,8204 ± 0,0027` | — | `17,07% ± 2,14%` |

#### B. Thí nghiệm bổ sung: Kiểm tra độ ổn định & Hậu xử lý cuối T4 (Mục 6.7 trong `Report.pdf`)
- Dùng **49.997 mẫu** (loại thêm 3 dòng DoS trùng vector ở `float32`), lặp trên 3 phép chia mới (`2027, 2028, 2029`), mỗi phép chia chạy 3 seed (`42, 43, 44`):
  - **ER-2000 giữ vững hiệu quả:** Macro-F1 đạt `0,7940` (2027), `0,8022` (2028), `0,8019` (2029); giảm quên từ `87–89%` xuống còn `5,8–8,3%`.
  - **Tái cân bằng loss (`er_balanced`):** Macro-F1 gộp 2027–2028 nhích từ `0,7981` lên `0,8010`, nhưng recall DDoS giảm (`57,42% → 54,43%`) và FAR gần như không đổi → giữ `ER-2000` làm cấu hình CL chính.
  - **Ngưỡng cảnh báo + cây phụ DoS/DDoS (`HistGradientBoosting` trên 400+400 mẫu buffer):** Hạ **FAR Benign từ `18,58% → 16,37%`** (2027–2028) và **`20,09% → 17,40%`** (2029), nâng Macro-F1 lên `0,8091` (2027–2028) nhờ cải thiện recall DoS (`85,28% → 90,17%`), đánh đổi nhẹ recall Recon (`77,81% → 75,37%`).
  - **Tổ hợp `MLP + cây 5 lớp` trên toàn bộ 2.000 mẫu buffer:** Đẩy **Macro-F1 lên `0,8227`** (2027–2028) và **`0,8193`** (2029), tăng mạnh recall DDoS (`~57,5% → ~66%`), nhưng FAR Benign vẫn quanh `18,28–21,22%` và cần lưu thêm mô hình cây.

#### C. Thí nghiệm mở rộng 4 mục cải tiến kỹ thuật (`artifacts/improvements_real/summary.md`, split `2026`, 3 seed `42, 43, 44`, buffer `2.000`)
- **DER++ & Class-Balanced Replay (`src/replay.py`, `src/train.py`):**
  - `DER++` (lưu thêm teacher logits + MSE distillation $\alpha=0,2, \beta=1,0$) nâng Macro-F1 từ `0,8067 → 0,8098 ± 0,0022`, giảm **FAR Benign từ `19,69% → 18,58% ± 0,34%`**, và giảm độ lệch chuẩn recall DoS/DDoS tới 3–4 lần (`±2,5%` so với `±7,5–9,9%`).
  - `ER Class-Balanced` đạt mức forgetting thấp nhất (`0,0398 ± 0,0084`).
- **Hiệu chuẩn xác suất Temperature Scaling (`src/calibration.py`):** Giảm ECE & NLL trên tập test cho tất cả cấu hình CL (`ER`: ECE `0,0395 → 0,0352`; `ER Class-Balanced`: `0,0508 → 0,0425`); `DER++` vốn đã hiệu chuẩn tự nhiên tốt hơn (`T = 1,04`, ECE `0,0386 → 0,0374`).
- **Định lượng SHAP Explanation Drift (`src/explain_drift.py`, 100 mẫu test Benign+Recon, T1 → T4):**
  - `Fine-tuning`: Global Cosine `0,8499`, Spearman $\rho = 0,7618$, Sample Cosine `0,6225` (Benign) — dịch chuyển giải thích mạnh.
  - `ER-2000`: Global Cosine `0,9166`, Spearman $\rho = 0,8805$, Sample Cosine `0,8311`.
  - **`DER++`**: **Global Cosine `0,9694`**, **Spearman $\rho = 0,9262$**, **TVD Shift `0,1179`**, **Sample Cosine `0,9059`** — giữ ổn định logic giải thích tốt nhất.
- **Độ nhạy thứ tự Task & Ablation Strict-CL Validation (`scripts/run_improvements.py`):**
  - Đổi thứ tự học (`mirai_first`: `Benign+Recon → Mirai → DoS → DDoS`): `ER-2000` tụt mạnh còn **`0,7325 ± 0,0764`** (forgetting `0,1726`), trong khi **`DER++` giữ vững `0,8032 ± 0,0107`** (forgetting `0,0821`).
  - Chọn checkpoint không dùng tập validation lớp cũ (`strict_buffer`, chỉ dùng validation task mới + 15% buffer): Macro-F1 chỉ giảm nhẹ (`ER`: `0,8067 → 0,8004`; `DER++`: `0,8098 → 0,7950`) và FAR Benign còn giảm nhẹ (`18,84%` / `17,31%`).

---

## 2. Phân công Học tập, Thuyết trình & Trả lời Bảo vệ (3 Thành viên)

### Phần 1 — Nguyễn Minh Hoàng (Nhóm trưởng): Bài toán IoT IDS, Dữ liệu CIC-IoT2023 & Chống rò rỉ
**Vai trò thuyết trình:** Mở đầu (câu giới thiệu 30 giây), động lực nghiên cứu, tổng quan dữ liệu & giao thức chống rò rỉ (~4 phút) + điều phối Q&A.

- **File code & tài liệu cần đọc kỹ:**
  - `explainablelot/src/protocol.py` (ánh xạ 34 nhãn gốc về 5 lớp, loại 9 nhãn ngoài phạm vi, định nghĩa 4 task, hàm kiểm toán `audit_splits`)
  - `explainablelot/src/data.py` (xử lý `NaN`/`inf`, chia tập 70/15/15, fit median và `StandardScaler` chỉ trên train T1)
  - `explainablelot/scripts/sample_raw.py` & `explainablelot/scripts/curate_candidates.py` (lấy mẫu 2 bước & provenance từ 46,25 triệu dòng thô)
- **Kiến thức cốt lõi cần nắm:**
  1. Khái niệm IDS (phát hiện & cảnh báo) vs Firewall/IPS (chặn); đặc trưng và sự chồng lấn của 5 lớp (`Benign`, `Recon`, `DoS`, `DDoS`, `Mirai`).
  2. Quy trình lọc dữ liệu: 46,25 triệu dòng thô (299 CSV, nhãn suy từ thư mục qua ánh xạ tường minh) → pool 20.000/lớp → khử trùng SHA-256 & loại 733 vector mâu thuẫn nhãn → 50.000 mẫu sạch (và bản kiểm tra độ ổn định 49.997 mẫu sau khi loại 3 dòng DoS trùng ở `float32`).
  3. **Chống rò rỉ dữ liệu (Data Leakage):** Vì sao `median`, lọc cột rỗng và `StandardScaler` chỉ fit trên **train T1** rồi đóng băng, không fit trên validation/test hay T2–T4.
- **Câu hỏi hội đồng hay hỏi & hướng trả lời:**
  - *Tại sao tập test lại cân bằng 10.000 mẫu/lớp, thực tế có cân bằng không?* → Đây là benchmark có kiểm soát để đo công bằng khả năng nhận diện và mức độ quên trên từng lớp, không đại diện tần suất tấn công tự nhiên ngoài thực tế.
  - *Khử trùng theo dòng có đảm bảo không rò rỉ giữa train và test chưa?* → Đã loại được các vector số trùng hệt nhau (kể cả sau chuẩn hóa ở `float32`), nhưng chưa chia theo session/thiết bị nên vẫn có thể còn tương quan giữa các flow gần nhau (thừa nhận rõ là giới hạn).

---

### Phần 2 — Phạm Văn Minh: Mô hình MLP, Học liên tục (CL), Experience Replay & Hậu xử lý Cây
**Vai trò thuyết trình:** Kiến trúc MLP, kịch bản Class-Incremental Learning, cơ chế Experience Replay, `er_balanced` và các cấu hình kết hợp mô hình cây cuối T4 (~4–5 phút).

- **File code & tài liệu cần đọc kỹ:**
  - `explainablelot/src/model.py` (kiến trúc MLP `39 → 128 → 64 → 5`, lớp `SeenProbabilities`)
  - `explainablelot/src/replay.py` (cơ chế bộ nhớ đệm ER & chia quota gần đều theo lớp đã gặp)
  - `explainablelot/src/train.py` (vòng lặp train T1–T4, `er_balanced`, early stopping, lưu checkpoint tốt nhất)
  - `explainablelot/scripts/evaluate_pair_specialist.py` & `explainablelot/scripts/evaluate_buffer_classifier.py` (bộ phân loại phụ DoS/DDoS và tổ hợp MLP + cây 5 lớp trên replay buffer cuối T4)
- **Kiến thức cốt lõi cần nắm:**
  1. **Class-Incremental Learning (không có Task-ID):** Sau mỗi task, số lớp đầu ra hợp lệ tăng dần (`2 → 3 → 4 → 5`); lúc suy luận không biết mẫu thuộc task nào.
  2. **Catastrophic Forgetting:** Giải thích vì sao Fine-tuning tụt Macro-F1 xuống `0,0868` (gradient từ dữ liệu mới ghi đè ranh giới phân loại của lớp cũ, làm mô hình dự đoán gần như toàn bộ sang lớp mới).
  3. **Experience Replay (ER), `er_balanced` & Joint:**
     - Buffer `500 / 2.000 / 5.000` là **tổng dung lượng mẫu**, chia quota gần đều cho các lớp đã gặp; không nạp lại từ kho train cũ khi quota giảm; mỗi bước ghép tối đa 128 mẫu mới + tối đa 128 mẫu replay.
     - Giải thích vì sao nhóm thử `er_balanced` (cân bằng trọng số loss `1 / seen` cho lớp mới) nhưng cuối cùng vẫn giữ ER-2000 làm cấu hình chính (recall DDoS giảm nhẹ, FAR không giảm).
     - **Joint training** là mốc tham chiếu offline, không phải "cận trên toán học".
  4. **Hậu xử lý trên buffer cuối T4:** Chỉ huấn luyện `HistGradientBoosting` trên đúng 2.000 mẫu còn trong buffer cuối T4 (không vi phạm ràng buộc dữ liệu cũ); phân biệt **cây phụ DoS/DDoS** (chỉ được đổi nhãn giữa DoS và DDoS) với **tổ hợp MLP + cây 5 lớp** (trộn xác suất chọn trọng số trên validation).
- **Câu hỏi hội đồng hay hỏi & hướng trả lời:**
  - *Tại sao ER-2000 (`0,8067`) lại nhỉnh hơn ER-5000 (`0,8000`)?* → Replay batch mỗi bước giữ nguyên tối đa 128 nên tăng dung lượng buffer không làm tăng số mẫu cũ trong mỗi bước cập nhật; hiệu năng còn phụ thuộc độ đại diện mẫu và biến thiên seed.
  - *Dùng thêm `HistGradientBoosting` ở cuối T4 có vi phạm Continual Learning không?* → Không vi phạm quyền truy cập dữ liệu vì cây chỉ học từ đúng 2.000 mẫu trong replay buffer đang giữ ở T4; tuy nhiên nhóm tách bạch rõ đây là **bước cải tiến quyết định cuối T4** (chỉ số forgetting qua 4 task và SHAP vẫn đánh giá trên MLP).

---

### Phần 3 — Nguyễn Xuân Bách: Đánh giá Thực nghiệm, Độ ổn định, Giải thích SHAP & Pipeline/Demo
**Vai trò thuyết trình:** Trình bày bảng kết quả chính & kiểm tra độ ổn định `2027–2029`, phân tích biểu đồ + SHAP, giới hạn/hướng phát triển và vận hành demo/kiểm định (~4–5 phút).

- **File code & tài liệu cần đọc kỹ:**
  - `explainablelot/src/report.py` (tính các chỉ số, vẽ biểu đồ, xuất báo cáo)
  - `explainablelot/src/explain.py` & `explainablelot/scripts/compare_explanations.py` (SHAP Expected Gradients, tập background từ train T1, so sánh T1 vs T4 trên cùng 20 mẫu)
  - `explainablelot/scripts/check_robustness.py` (kiểm tra độ ổn định đa phép chia `2027–2029` và chọn ngưỡng cảnh báo *alert margin* trên validation)
  - `explainablelot/scripts/run_pipeline.py`, `explainablelot/scripts/validate_run.py` & `explainablelot/tests/` (luồng chạy tự động, kiểm định độc lập 78 checkpoint, bộ unit test)
- **Kiến thức cốt lõi cần nắm:**
  1. **Các chỉ số đánh giá (Metrics):**
     - `Macro-F1`: Trung bình không trọng số F1 của các lớp đã gặp; giải thích vì sao ngay cả khi tập test đã cân bằng, chỉ nhìn Accuracy vẫn không thấy rõ lớp nào đang bị quên.
     - `FAR trên Benign` = `1 - recall Benign`: Ở ER-2000 thuần còn cao (`19,69%`), nhưng khi áp dụng **ngưỡng cảnh báo (*alert margin*)** chọn trên validation (với ràng buộc giảm tối đa 1 điểm % tỷ lệ gắn cờ tấn công và 3 điểm % recall Recon), FAR giảm xuống `16,37%` (2027–2028) và `17,40%` (2029).
     - `Forgetting`: Trung bình độ tụt recall của 4 lớp cũ (`Benign, Recon, DoS, DDoS`) tại T4 so với mức tốt nhất trước T4 (phân biệt với BWT là bài chưa tính).
  2. **Cách đọc 3 loại biểu đồ chính:** Đường Macro-F1 theo task (kèm std), Heatmap recall theo task (đọc dọc theo từng cột lớp), và Confusion Matrix (hàng = nhãn thật, cột = nhãn dự đoán).
  3. **Explainable AI (SHAP):** Dùng **GradientExplainer (Expected Gradients)** trên đầu ra softmax đã che lớp chưa học (`SeenProbabilities`, lưu ý xác suất chưa hiệu chuẩn) với nền cố định 100 mẫu từ **train T1**; theo dõi *explanation drift* giữa T1 và T4 trên cùng tập mẫu test.
- **Câu hỏi hội đồng hay hỏi & hướng trả lời:**
  - *SHAP giúp ích gì cho bài toán IDS và tại sao không dùng SHAP cho tổ hợp MLP + cây?* → SHAP kiểm chứng mô hình dựa vào các đặc trưng lưu lượng hợp lý và cho thấy ER giữ logic giải thích ổn định hơn Fine-tuning. Hình SHAP trong báo cáo dùng `GradientExplainer` dành riêng cho mạng khả vi (MLP) xuyên suốt T1–T4; nếu giải thích cho mô hình cây cần kết hợp thêm `TreeSHAP` (nêu rõ là hướng mở rộng).
  - *Hệ thống này đã đưa vào chạy thực tế được chưa?* → Chưa, đây là mô phỏng ngoại tuyến trên CSV đặc trưng; dù đã thử hạ FAR Benign xuống ~16,4% bằng ngưỡng cảnh báo, mức này vẫn cần giảm thêm trước khi triển khai trên mạng IoT thật.

---

## 3. Lộ trình Thuyết trình Đề xuất (12–15 phút)

| Thứ tự | Người trình bày | Nội dung chính | Thời lượng |
|---:|---|---|---:|
| 1 | **Nguyễn Minh Hoàng** | Đặt vấn đề IoT IDS, nguồn dữ liệu CIC-IoT2023, lọc 50.000 mẫu & chống rò rỉ T1-only | ~4 phút |
| 2 | **Phạm Văn Minh** | Kịch bản Class-Incremental (T1–T4), kiến trúc MLP, ER vs Fine-tuning vs Joint, `er_balanced` & hậu xử lý cây trên buffer | ~4–5 phút |
| 3 | **Nguyễn Xuân Bách** | Kết quả chính, kiểm tra độ ổn định `2027–2029`, đánh đổi FAR/Recall, phân tích SHAP, demo artifact & kết luận/hạn chế | ~4–5 phút |

---

## 4. Tài liệu Ôn tập Chuẩn trong Repo & Nguyên tắc Chung

- **Tài liệu bắt buộc cả 3 thành viên cùng đọc:**
  1. `Report.pdf` (hoặc nguồn LaTeX `explainablelot/report/overleaf/main.tex`) — bản báo cáo chính thức nộp hội đồng.
  2. `explainablelot/report/Huong_dan_hieu_va_bao_ve_de_tai.md` — nắm chắc **Mục 1** (câu giới thiệu 30 giây, 3 mức kiến thức) và **Mục 15** (10 điều cần nhớ & những câu không nên nói).
  3. `explainablelot/report/Bo_sung_thuc_nghiem.md` — tóm tắt gọn toàn bộ thí nghiệm bổ sung `2027–2029`, ngưỡng cảnh báo và mô hình cây cuối T4.
  4. `explainablelot/VALIDATION.md` — cách kiểm chứng độc lập bằng `validate_run.py` và bộ unit test.
  > *Lưu ý:* File `Noi_dung_huong_dan_thuyet_trinh.md` là bản rút gọn của `Huong_dan_hieu_va_bao_ve_de_tai.md`, không phải kịch bản slide tách riêng.
- **Nguyên tắc khi trả lời hội đồng/giảng viên:**
  1. Phân biệt rõ 3 nhóm phát biểu: *điều đã triển khai trong code*, *số liệu thực tế quan sát được*, và *hướng mở rộng chưa làm*.
  2. Không nhận vơ các kỹ thuật chưa có trong báo cáo nộp (như BWT, bắt gói tin real-time, chia theo session/thiết bị).
  3. Thừa nhận trung thực các giới hạn (FAR Benign còn cao, tập validation lớp cũ vẫn dùng cho early stopping, xác suất softmax chưa hiệu chuẩn, chưa đánh giá trên thiết bị thật).
