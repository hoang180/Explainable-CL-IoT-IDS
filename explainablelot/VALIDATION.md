# Kết quả sau khi cài thư viện — 2026-11-14

Pipeline đã chạy thành công từ đầu đến cuối trên dữ liệu thật. Những ghi nhận thiếu thư viện bên dưới là lịch sử trước khi người dùng hoàn tất Setup.

- 18 kiểm tra đều đạt, không bỏ qua. Smoke thành công tại `artifacts/smoke_20261114_170758_190171/`.
- Thí nghiệm thật tại `artifacts/real_20261114_170843_824653/`: 50.000 mẫu, 39 feature, train/val/test 35.000/7.500/7.500, seed split 2026; 3 seed huấn luyện 42/43/44, CPU 4 thread.
- 15 run, 51 lần đánh giá sau task. Macro-F1 cuối: Fine-tuning 0,0868 ± 0,0345; ER-500 0,7883 ± 0,0108; ER-2000 0,8067 ± 0,0019; ER-5000 0,8000 ± 0,0028; Joint 0,8204 ± 0,0027.
- ER-2000 còn FAR Benign 19,69% ± 1,35 điểm phần trăm. Split cố định, std qua seed không đo biến thiên giữa các split; chưa kết luận sẵn sàng triển khai thực tế.
- 4 bộ SHAP: Fine-tuning T4, ER-2000 T4, và ER T1/T4 cùng 20 mẫu cũ, đầu ra Benign, background 100 mẫu train T1 và nsamples 200. Bộ ER T4 có cả dự đoán đúng, cảnh báo nhầm, bỏ sót và nhầm loại tấn công.
- `validation.json` xác thực 51 confusion matrix, F1/FAR tính lại độc lập, support test, split không giao, buffer chỉ train và không đọc lại kho cũ, T1 giống nhau, background cố định, SHAP hữu hạn, tổng xác suất 1, Word XML và ảnh hợp lệ.
- Báo cáo Word và slide HTML thực nghiệm nằm trong `deliverables/`. Đã xem hình macro-F1. Phiên bản thư viện thực tế: `requirements.installed.txt`, cấu hình chi tiết: `runs/environment.json`.
- Mã huấn luyện được băm tại `runs/source_hashes.json`; công cụ báo cáo có thể cập nhật mà không thay checkpoint hoặc số liệu test đã lưu.

## Lịch sử trước khi thư viện được cài

- Python: 3.13.13, môi trường riêng `.venv`.
- `python -m compileall -q src scripts tests`: thành công.
- `python -m unittest discover -s tests -v`: **13 đạt, 5 bỏ qua** do thiếu thư viện. Có thêm kiểm tra lấy mẫu tái lập, khử trùng số/loại nhãn mâu thuẫn và tính hợp lệ XML của báo cáo Word.
- Đã kiểm tra: ánh xạ đủ 34 nhãn gốc, thống kê CSV nhiều file, phát hiện nhãn lạ/lớp thiếu, lịch task, quota buffer tổng, phát hiện chồng lấn split/background sai và công thức forgetting.
- Chưa chạy được: kiểm tra tiền xử lý thực tế và chọn mẫu buffer dùng NumPy; huấn luyện PyTorch; biểu đồ; SHAP.
- `scripts/run_pipeline.py smoke`: dừng đúng tại kiểm tra thư viện thiếu; chưa sinh kết quả huấn luyện.
- Thiếu numpy, pandas, scikit-learn, torch, shap, matplotlib và joblib. Cài đặt không thành công; kết nối Python tới PyPI bị hệ điều hành chặn (`WinError 10013`).
- Đã nhận ZIP thật do người dùng cung cấp: nhập 299 CSV thuộc Benign/Recon/DoS/DDoS/Mirai và README_CSV.pdf; loại 10 CSV ngoài phạm vi. Đã đọc lại và xác thực SHA-256 cả 300 file, sau đó xóa ZIP gốc theo yêu cầu. Manifest: `data/archive_import.json`.
- Đã kiểm tra header và dòng đầu của cả 299 CSV: cùng 39 đặc trưng, cấu trúc dòng đầu hợp lệ. Đây không thay thế kiểm tra đầy đủ tất cả dòng khi tiền xử lý. Nhãn suy ra từ tên thư mục gốc qua ánh xạ tường minh, cần bật `--labels-from-folders`.
- Đã kiểm kê toàn bộ 46.252.349 dòng thô. Trong lần lấy mẫu đầy đủ phát hiện và loại 3 dòng cuối thiếu cột ở DoS-UDP_Flood7/8/9. Vị trí chính xác nằm trong `data/candidates/sampling.json`.
- Đã tạo pool 100.000 bản ghi riêng biệt theo chuỗi CSV, kiểm tra dạng số và loại 733 vector có nhãn lớp mâu thuẫn (1.466 dòng trong pool). Chọn bộ `data/ready/clean.csv` 50.000 mẫu, 10.000 mỗi lớp. Đã đọc kiểm tra lại toàn bộ 50.000 dòng: 39 đặc trưng, không có vector số trùng, giữ 25 nhãn gốc; không có nhãn lạ/lớp thiếu. Kiểm tra mâu thuẫn chỉ trên pool, không tuyên bố trên toàn bộ nguồn.
- Đã xuất `report/ban_phuong_phap/Bao_cao_Explainable_CL_IDS_IoT.docx` và slide HTML độc lập, ghi rõ chưa có kết quả huấn luyện. Pipeline có bước tự xuất lại báo cáo từ số liệu thật khi chạy thành công.

Chưa được coi là pipeline đã kiểm chứng đầu cuối. Bước tiếp theo: cài thư viện bằng `run.ps1 Setup` ở môi trường có mạng hoặc wheel offline, chạy `Check`, `Smoke`, rồi pilot trên dữ liệu thật với nhãn theo thư mục trước thí nghiệm chính.

Với bộ đã làm sạch, chạy `run.ps1 Finish` sau Setup: lệnh sẽ chạy Smoke rồi thí nghiệm chính trên `data/ready/` (đã có cột label, không cần suy nhãn theo thư mục), tạo báo cáo và slide từ kết quả. Chưa có checkpoint/F1/recall/SHAP thực tế tại thời điểm ghi nhận này.
