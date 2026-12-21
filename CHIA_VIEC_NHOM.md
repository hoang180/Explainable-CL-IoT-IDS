# Giới thiệu Đề tài & Phân công Nhóm (3 Thành viên)

**Tên đề tài:** *Explainable Continual Learning for Adaptive Intrusion Detection in Evolving IoT Networks*  
*(Học liên tục có khả năng giải thích cho hệ thống phát hiện xâm nhập thích ứng trong mạng IoT biến đổi)*

---

## 1. Giới thiệu về Chủ đề Nghiên cứu

### 1.1. Bối cảnh và Động lực
Các hệ thống phát hiện xâm nhập (**IDS**) truyền thống thường được huấn luyện một lần trên tập dữ liệu tĩnh. Tuy nhiên, môi trường **IoT** liên tục xuất hiện các thiết bị, giao thức và nhóm tấn công mới. Nếu huấn luyện lại mô hình từ đầu mỗi khi có tấn công mới sẽ tốn kém tài nguyên và dữ liệu; ngược lại, nếu chỉ cập nhật mô hình trên dữ liệu mới (**Fine-tuning**), mạng nơ-ron sẽ gặp hiện tượng **quên thảm khốc (Catastrophic Forgetting)** — mất khả năng nhận diện các lớp tấn công đã học trước đó.

Bên cạnh đó, trong an ninh mạng, người vận hành cần hiểu *vì sao* mô hình đưa ra cảnh báo để kiểm chứng độ tin cậy, tránh "hộp đen".

### 1.2. Mục tiêu và Phạm vi Đề tài
Đề tài mô phỏng ngoại tuyến một hệ thống IoT IDS học tăng dần theo lớp (**Class-Incremental Learning**, không dùng Task-ID lúc suy luận) trên dữ liệu thực tế **CIC-IoT2023**, với 3 mục tiêu chính:
1. **Đánh giá hiện tượng quên:** So sánh **Fine-tuning** (baseline), **Experience Replay (ER)** với các mức bộ nhớ đệm `500 / 2.000 / 5.000` mẫu, và **Joint training** (mốc tham chiếu offline học đồng thời 5 lớp).
2. **Kiểm soát chặt chẽ chống rò rỉ dữ liệu:** Chuẩn hóa dữ liệu chỉ fit trên tập train của task đầu tiên (T1), khử trùng vector đặc trưng trước khi chia tập.
3. **Giải thích mô hình bằng SHAP:** Sử dụng **SHAP Expected Gradients** để quan sát mức độ đóng góp của từng đặc trưng lưu lượng và theo dõi sự dịch chuyển giải thích (*explanation drift*) qua các giai đoạn học.

> **Lưu ý phạm vi:** Đây là nghiên cứu mô phỏng ngoại tuyến trên dữ liệu đặc trưng dạng bảng (CSV), chưa triển khai bắt gói tin trực tiếp trên mạng thật và chưa phải hệ thống IPS tự động chặn kết nối.

### 1.3. Tóm tắt Thực nghiệm & Kết quả Chính
- **Dữ liệu:** Từ 299 file CSV (~46,25 triệu dòng thô, 39 đặc trưng) thuộc CIC-IoT2023 → lọc còn **50.000 mẫu sạch** (10.000 mẫu/lớp cho 5 lớp: `Benign`, `Recon`, `DoS`, `DDoS`, `Mirai`), chia tỷ lệ cố định `70% train / 15% validation / 15% test`.
- **Lộ trình 4 Task:**
  - `T1`: `Benign + Recon` (2 lớp)
  - `T2`: thêm `DoS` (3 lớp)
  - `T3`: thêm `DDoS` (4 lớp)
  - `T4`: thêm `Mirai` (đủ 5 lớp)
- **Kiến trúc:** MLP `39 → 128 → 64 → 5` (ReLU, 13.701 tham số), chạy lặp lại với 3 seed (`42, 43, 44`).
- **Kết quả Macro-F1 cuối (mean ± std):**
  - Fine-tuning: `0,0868 ± 0,0345` (quên gần như toàn bộ lớp cũ)
  - ER-500: `0,7883 ± 0,0108`
  - **ER-2000: `0,8067 ± 0,0019`** (tốt nhất trong nhóm ER, nhưng vẫn còn FAR Benign `19,69%`)
  - ER-5000: `0,8000 ± 0,0028`
  - Joint training (offline): `0,8204 ± 0,0027`

---

## 2. Phân công Học tập & Trả lời Bảo vệ (3 Thành viên)

### Thành viên 1: Dữ liệu CIC-IoT2023, Bài toán IoT IDS & Tiền xử lý Chống rò rỉ
**Phạm vi phụ trách:** Toàn bộ khâu hiểu bài toán, nguồn dữ liệu, lấy mẫu, làm sạch và chia tập.

- **File code cần đọc kỹ:**
  - `explainablelot/src/protocol.py` (ánh xạ 34 nhãn gốc về 5 lớp, loại 9 nhãn ngoài phạm vi, định nghĩa 4 task)
  - `explainablelot/src/data.py` (xử lý `NaN`/`inf`, chia tập 70/15/15, fit median và `StandardScaler`)
  - `explainablelot/scripts/sample_raw.py` & `explainablelot/scripts/curate_candidates.py` (lấy mẫu 2 bước từ dữ liệu thô)
- **Kiến thức cốt lõi cần nắm:**
  1. Khái niệm IDS (cảnh báo) vs Firewall/IPS (chặn); đặc trưng của 5 lớp (`Benign`, `Recon`, `DoS`, `DDoS`, `Mirai`).
  2. Quy trình lọc dữ liệu: từ 46,25 triệu dòng thô → lấy pool 20.000/lớp → khử trùng theo SHA-256 và loại 733 vector mâu thuẫn nhãn → còn 50.000 mẫu sạch.
  3. **Chống rò rỉ dữ liệu (Data Leakage):** Giải thích được vì sao `median`, bỏ cột thiếu và `StandardScaler` chỉ được fit trên **train T1** rồi đóng băng, không fit trên validation/test hay các task sau.
- **Câu hỏi thầy hay hỏi & hướng trả lời:**
  - *Tại sao tập test lại cân bằng 10.000 mẫu/lớp, thực tế có cân bằng không?* → Đây là benchmark có kiểm soát để đo công bằng khả năng nhận diện và mức độ quên trên từng lớp, không đại diện tần suất tấn công tự nhiên ngoài thực tế.
  - *Khử trùng theo dòng có đảm bảo không rò rỉ giữa train và test chưa?* → Đã loại được các vector số trùng hệt nhau, nhưng chưa chia theo session/thiết bị nên vẫn có thể còn tương quan giữa các dòng gần nhau (nêu rõ đây là giới hạn của bài).

---

### Thành viên 2: Mô hình MLP, Học liên tục (CL) & Cơ chế Experience Replay
**Phạm vi phụ trách:** Kiến trúc mạng nơ-ron, thiết lập kịch bản học liên tục và các phương pháp đối sánh.

- **File code cần đọc kỹ:**
  - `explainablelot/src/model.py` (kiến trúc MLP `39 → 128 → 64 → 5`)
  - `explainablelot/src/replay.py` (cơ chế bộ nhớ đệm Experience Replay & chia quota theo lớp)
  - `explainablelot/src/train.py` (vòng lặp train qua T1–T4, early stopping, lưu checkpoint tốt nhất)
- **Kiến thức cốt lõi cần nắm:**
  1. **Class-Incremental Learning (không có Task-ID):** Sau mỗi task, số lớp phải phân biệt tăng lên; khi dự đoán, mô hình không được biết mẫu đầu vào thuộc task nào.
  2. **Catastrophic Forgetting:** Giải thích vì sao Fine-tuning tụt Macro-F1 xuống `0,0868` (gradient từ dữ liệu mới làm dịch chuyển mạnh ranh giới phân loại của các lớp cũ).
  3. **Experience Replay (ER) & Joint:**
     - Buffer `500 / 2.000 / 5.000` là **tổng dung lượng mẫu**, được chia quota gần đều cho các lớp đã gặp; mỗi bước ghép minibatch mới (tối đa 128) với minibatch replay (tối đa 128).
     - **Joint training** là mốc tham chiếu offline (học cả 5 lớp cùng lúc), không phải "cận trên toán học".
  4. **Cấu hình huấn luyện:** Cross-Entropy loss, Adam (`lr = 0,001`), tối đa 40 epoch, early stopping `patience = 6` theo Macro-F1 validation các lớp đã gặp, chạy 3 seed (`42, 43, 44`).
- **Câu hỏi thầy hay hỏi & hướng trả lời:**
  - *Tại sao ER-2000 (`0,8067`) lại nhỉnh hơn ER-5000 (`0,8000`)?* → Replay batch mỗi bước giữ nguyên tối đa 128 nên tăng buffer không đồng nghĩa mỗi bước học nhiều mẫu cũ hơn; hiệu năng còn phụ thuộc độ đại diện mẫu, thứ tự học và biến thiên seed.
  - *Nhóm có dùng EWC, LwF hay DER++ không?* → Khẳng định rõ chưa triển khai trong bài, chỉ dùng Fine-tuning, ER và Joint.

---

### Thành viên 3: Đánh giá Thực nghiệm, Giải thích SHAP & Hệ thống Pipeline
**Phạm vi phụ trách:** Các chỉ số đo lường, đọc biểu đồ, giải thích mô hình bằng SHAP và vận hành pipeline/kiểm thử.

- **File code cần đọc kỹ:**
  - `explainablelot/src/report.py` (tính các chỉ số, vẽ biểu đồ, xuất báo cáo)
  - `explainablelot/src/explain.py` (SHAP Expected Gradients, tập background từ train T1)
  - `explainablelot/scripts/run_pipeline.py` & `explainablelot/README.md` (luồng chạy tự động, cấu trúc `artifacts/`, bộ test trong `tests/`)
- **Kiến thức cốt lõi cần nắm:**
  1. **Các chỉ số đánh giá (Metrics):**
     - `Macro-F1`: Trung bình không trọng số F1 của các lớp đã gặp; giải thích vì sao chỉ nhìn Accuracy là chưa đủ.
     - `FAR trên Benign` = `1 - recall Benign`: ER-2000 vẫn còn FAR Benign `19,69%` (điểm hạn chế cần trình bày thẳng thắn).
     - `Forgetting`: Tính theo độ tụt recall của 4 lớp cũ (`Benign, Recon, DoS, DDoS`) tại T4 so với mức tốt nhất trước T4 (phân biệt với BWT là bài chưa tính).
  2. **Cách đọc 3 loại biểu đồ chính:** Đường Macro-F1 theo task (kèm thanh sai số std), Heatmap recall theo từng task, và Confusion Matrix (hàng = nhãn thật, cột = nhãn dự đoán).
  3. **Explainable AI (SHAP):** Dùng **Expected Gradients** với tập background chỉ lấy từ **train T1** (tránh rò rỉ thông tin tương lai); phân tích sự thay đổi đặc trưng quan trọng (*explanation drift*) giữa Fine-tuning và ER.
- **Câu hỏi thầy hay hỏi & hướng trả lời:**
  - *SHAP giúp ích gì cho bài toán IDS?* → Giúp kiểm tra xem mô hình có đang dựa vào các đặc trưng lưu lượng hợp lý hay không, và theo dõi xem sau khi học thêm lớp mới thì logic giải thích cho lớp cũ có bị phá vỡ không.
  - *Hệ thống này đã đưa vào chạy thực tế được chưa?* → Chưa, đây là mô phỏng ngoại tuyến trên CSV đặc trưng, và tỷ lệ báo động giả trên Benign (`19,69%` ở ER-2000) vẫn còn cao để triển khai thực tế.

---

## 3. Tài liệu Ôn tập Nhanh trong Repo & Nguyên tắc Chung

- **Tài liệu chuẩn để cả 3 thành viên cùng ôn:**
  - `explainablelot/report/Huong_dan_hieu_va_bao_ve_de_tai.md` (nắm chắc **Mục 1**: câu giới thiệu 30 giây và 3 mức độ kiến thức).
  - `explainablelot/report/Noi_dung_huong_dan_thuyet_trinh.md` (khung nội dung trình bày theo slide).
- **Nguyên tắc khi trả lời hội đồng/giảng viên:**
  1. Phân biệt rõ 3 nhóm thông tin: *điều đã triển khai trong code*, *số liệu thực tế quan sát được*, và *hướng mở rộng chưa làm*.
  2. Không nhận vơ các thuật toán chưa cài (như EWC, LwF, BWT, bắt gói tin real-time).
  3. Thừa nhận trung thực các giới hạn (FAR Benign 19,69%, chưa chia dữ liệu theo session/thiết bị).
