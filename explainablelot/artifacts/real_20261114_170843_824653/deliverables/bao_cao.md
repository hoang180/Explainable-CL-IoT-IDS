# Explainable Continual Learning for Adaptive IoT Intrusion Detection

BÁO CÁO THỰC NGHIỆM

Ngày xuất: 2026-11-14

Học liên tục có khả năng giải thích cho phát hiện xâm nhập thích ứng trong mạng IoT biến đổi.

# 1. Mục tiêu và câu hỏi nghiên cứu

Xây dựng mô phỏng IDS ngoại tuyến học thêm các nhóm tấn công qua T1–T4, đánh giá quên lớp cũ và giải thích dự đoán.

So sánh Fine-tuning với Experience Replay; kiểm tra ảnh hưởng tổng dung lượng buffer 500/2.000/5.000 mẫu. Joint training là mốc offline truy cập toàn bộ train.

# 2. Dữ liệu và nhãn

Dữ liệu do người dùng cung cấp dưới dạng CSV CIC-IoT2023. Đã giữ 299 CSV thuộc Benign, Recon, DoS, DDoS và Mirai; bản CSV này có 39 đặc trưng, nhãn được ánh xạ tường minh từ thư mục gốc.

Đã loại 10 CSV ngoài phạm vi và lưu manifest SHA-256 khi giải nén. Giữ nguyên CSV gốc; tên thư mục không là đặc trưng đầu vào.

Tổng mẫu thô trong 5 nhóm: 46,252,349; số này chưa khử trùng hoặc lấy mẫu.

Đã kiểm tra 100,000 ứng viên: loại 733 vector có nhãn mâu thuẫn trong pool (1,466 dòng); chọn 50,000 mẫu, 10.000 mỗi lớp. Nhật ký: data/ready/curation.json.

Quét 299 CSV, loại 3 dòng sai số cột. Lưu seed, mã băm, thống kê từng nguồn và provenance hai bước để truy về file/dòng gốc. CSV gốc không bị sửa.

# 3. Tiền xử lý và chống rò rỉ

Chia train/validation/test cố định 70/15/15, phân tầng theo lớp, sau khử trùng đặc trưng số. Median, lựa chọn cột còn dữ liệu và StandardScaler chỉ học từ train T1 rồi đóng băng.

Chia theo dòng không bảo đảm độc lập theo phiên/thiết bị; các mẫu tương quan vẫn có thể xuất hiện ở nhiều tập. Báo cáo giới hạn này khi diễn giải kết quả.

Pool được lấy bằng bottom-k theo băm chuỗi bản ghi có seed, sau đó khử trùng dạng số và loại nhãn mâu thuẫn trong pool. Đây không phải kiểm kê toàn bộ vector số duy nhất của nguồn; tập cân bằng không đại diện tần suất tấn công tự nhiên.

Số mẫu sau lấy mẫu/khử trùng: 50000. Mã dữ liệu SHA-256: 7042ad2d69c0494efd283e9aaeeae49a6835e6cf5d3ca65d3ba1e3eeeed4df11

# 4. Kịch bản và mô hình

T1: Benign + Recon. T2: DoS. T3: DDoS. T4: Mirai. Đánh giá giữa tất cả lớp đã gặp, không nhận task-ID.

MLP 2 lớp ẩn 128 và 64 nút, ReLU, đầu ra cố định 5 lớp; che lớp chưa xuất hiện ở loss và dự đoán. Thứ tự task là mô phỏng, không phải tiến hóa thực tế của tấn công.

# 5. Huấn luyện và replay

Fine-tuning chỉ học dữ liệu mới. ER ghép minibatch tối đa 128 mẫu mới với tối đa 128 mẫu từ buffer task trước. T1 chưa replay.

Buffer có giới hạn tổng và quota gần đều. Sau task, giảm quota lớp cũ chỉ bằng lấy mẫu từ buffer đang lưu; thêm mẫu train lớp mới. Không đọc lại kho lớp cũ để nạp bù.

Giữ cùng backbone, khởi tạo theo seed, optimizer, learning rate và ngân sách epoch. Chọn checkpoint bằng macro-F1 validation các lớp đã gặp; hòa điểm lấy epoch sớm nhất. Test chỉ báo cáo.

# 6. Chỉ số và chi phí

Macro-F1 sau mỗi task; recall từng lớp, recall Benign và tỷ lệ cảnh báo nhầm trên Benign = 1 − recall Benign. Confusion matrix cuối và độ nhạy theo buffer.

Forgetting là trung bình trên Benign/Recon/DoS/DDoS của recall tốt nhất ở mốc trước T4 trừ recall tại T4. Giá trị âm có nghĩa recall cuối cải thiện.

Ghi thời gian train, số cập nhật và mẫu đã xử lý; đo suy luận theo batch sau warm-up. Báo cáo mean ± std qua seed; không thay std bằng 0 khi chỉ chạy một seed.

# 7. SHAP và giới hạn

GradientExplainer dùng expected gradients để xấp xỉ SHAP trên xác suất đầu ra chưa hiệu chuẩn. Background cố định tối đa 100 mẫu train T1 gồm Benign và Recon, dùng xuyên suốt task/phương pháp.

Giải thích lớp mới vẫn lấy Benign/Recon làm nền. Khi so sánh checkpoint, giữ cùng mẫu, lớp đầu ra, background và tham số. Thay đổi SHAP không tự chứng minh forgetting hoặc nguyên nhân thực tế; cần đối chiếu recall/F1.

# 8. Kết quả thực nghiệm

er, buffer=2000: macro-F1 0.8067 ± 0.0019; FAR 0.1969 ± 0.0135

er, buffer=500: macro-F1 0.7883 ± 0.0108; FAR 0.2153 ± 0.0093

er, buffer=5000: macro-F1 0.8000 ± 0.0028; FAR 0.1991 ± 0.0031

finetune, buffer=0: macro-F1 0.0868 ± 0.0345; FAR 1.0000 ± 0.0000

joint, buffer=0: macro-F1 0.8204 ± 0.0027; FAR 0.1707 ± 0.0214

Trong cấu hình và split cố định này, ER buffer 2000 có macro-F1 trung bình cao nhất trong các mức buffer đã thử, chênh 0.7199 so với Fine-tuning. Đây là so sánh mô tả trên test, không phải chọn lại siêu tham số rồi công bố test độc lập.

Không kết luận buffer lớn hơn luôn tốt hơn, hay hiệu quả sẽ giữ nguyên với thứ tự task, thiết bị hoặc phân bố khác. Ba seed thay đổi khởi tạo và replay, còn split dữ liệu được giữ cố định; std không đo biến thiên giữa các lần chia dữ liệu.

Xem recall từng lớp và confusion matrix để phân biệt quên lớp cũ với nhầm giữa các loại tấn công. Joint có lợi thế truy cập toàn bộ train; không phải một phương pháp học liên tục có cùng giới hạn dữ liệu.

ER buffer 2.000 còn cảnh báo nhầm trung bình 19.69% mẫu Benign trên test; đây là giới hạn đáng kể, chưa đủ để khẳng định mô hình sẵn sàng triển khai thực tế.

# 9. Cấu hình thực tế và tái lập

Seed: [42, 43, 44]; buffer: [500, 2000, 5000]; epochs tối đa: 40; patience: 6; lr: 0.001.

Python 3.13.13; thiết bị cpu; nền tảng: Windows-10-10.0.19045-SP0.

Mã nguồn, cấu hình, checkpoint và split/background IDs phải được lưu cùng kết quả; xem README để chạy lại.

# 10. Demo và thời gian giải thích

explain_compare_T1: 20 mẫu, 200 nsamples, CPU, 0.667 giây; background 100 mẫu train T1.

explain_compare_T4: 20 mẫu, 200 nsamples, CPU, 1.565 giây; background 100 mẫu train T1.

explain_er_b2000_s42: 20 mẫu, 200 nsamples, CPU, 1.730 giây; background 100 mẫu train T1.

explain_finetune_b0_s42: 20 mẫu, 200 nsamples, CPU, 1.539 giây; background 100 mẫu train T1.

Các ví dụ và hình là minh họa trên một tập test nhỏ, không là kiểm định toàn bộ giải thích. Bộ T4 ER minh họa đủ các nhóm quan sát được; các nhóm lỗi không được tạo giả.

So sánh T1/T4 trong explain_compare_T1 và explain_compare_T4 dùng cùng mẫu lớp cũ, cùng đầu ra Benign, background và nsamples. Dùng recall/F1 để kết luận về forgetting.

# Tài liệu tham khảo

UNB CIC-IoT2023: https://www.unb.ca/cic/datasets/iotdataset-2023.html

Neto et al., Sensors 2023, 23(13), 5941. https://doi.org/10.3390/s23135941

SHAP GradientExplainer: https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html

Masana et al.: https://arxiv.org/abs/2010.15277