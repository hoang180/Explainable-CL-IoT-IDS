# Học liên tục có khả năng giải thích cho IDS trong mạng IoT biến đổi

Tài liệu này là dàn ý; chưa có số liệu thực nghiệm. Chỉ bổ sung số liệu từ CSV CIC-IoT2023 thật sau khi chạy thành công.

## 1. Bài toán và phạm vi

Mục tiêu: học các nhóm tấn công mới, đo mức quên lớp cũ, đánh giá Experience Replay và minh họa dự đoán bằng SHAP. Mô phỏng class-incremental ngoại tuyến, không triển khai giám sát mạng trực tiếp.

## 2. Dữ liệu và giao thức

Điền nguồn/tên/số lượng CSV, số dòng trước/sau lọc và khử trùng, bảng ánh xạ nhãn, phân bố lớp trong từng split, feature được giữ và median/scaler fit train T1. Trích metadata và split_manifest của lần chạy thực tế.

Nêu chia theo dòng và nguy cơ tương quan chéo tập; các kết quả không tự chứng minh khả năng tổng quát trên thiết bị/phiên mới.

## 3. Phương pháp

Mô tả MLP, lịch task, masking lớp chưa học; Fine-tuning, ER và Joint. Ghi minibatch mới/replay, tổng buffer, quota, cập nhật sau task, số epoch tối đa, patience và chọn checkpoint bằng validation. Nêu lợi thế dữ liệu offline của Joint.

## 4. Cấu hình thực nghiệm

Điền seed, phiên bản thư viện, CPU/GPU, RAM, thời gian, số bước, quy mô mẫu. Ghi các thay đổi so với cấu hình đề xuất trước khi diễn giải số liệu test. Phân biệt thí nghiệm kiểm tra pipeline và thí nghiệm chính.

## 5. Kết quả

Chèn bảng `final_comparison.csv`, macro-F1 theo task, recall heatmap, recall Benign/FAR, confusion matrices, buffer sensitivity và forgetting. Báo cáo mean ± std khi đủ seed; nếu 1 seed nêu giới hạn. Không chọn riêng seed tốt nhất.

Giải thích các trường hợp ER không cải thiện nếu xuất hiện, dựa trên log/cấu hình và các lớp cụ thể. Không sửa dữ liệu để đạt kết luận mong muốn.

## 6. Giải thích và demo

Chèn các ví dụ đúng/sai thực tế, top 3 đặc trưng, giá trị gốc, xác suất chưa hiệu chuẩn và thời gian giải thích.

Ghi nguyên tắc: “Giải thích SHAP sử dụng background cố định gồm Benign và Recon từ train T1.” Giải thích lớp mới vẫn đối chiếu nền T1. Expected gradients xấp xỉ SHAP; không suy ra nguyên nhân tấn công. So sánh checkpoint trên cùng mẫu/lớp/background; dùng recall/F1 để đánh giá forgetting.

## 7. Giới hạn và hướng phát triển

Nêu lấy mẫu cân bằng, cách chia theo dòng, một thứ tự task, seed, chi phí replay/SHAP, thiếu dữ liệu triển khai trực tiếp và xác suất chưa hiệu chuẩn. Có thể mở rộng thứ tự task hoặc ER+KD khi còn thời gian.

## 8. Hướng dẫn tái lập

Ghi lệnh, đường dẫn config/run, checksum dataset và môi trường. Không cần đính kèm dữ liệu gốc dung lượng lớn; chỉ dẫn nguồn tải và manifest tái lập.

## Dàn ý slide

1. Bài toán và động lực.
2. Mục tiêu và câu hỏi thực nghiệm.
3. Dữ liệu, nhãn và chống rò rỉ.
4. T1–T4 và masking.
5. Fine-tuning / ER / Joint.
6. Cấu hình và so sánh công bằng.
7. Kết quả F1, recall và cảnh báo nhầm.
8. Ảnh hưởng buffer và chi phí.
9. SHAP: ví dụ và giới hạn.
10. Demo và kết luận dựa trên số liệu thật.
