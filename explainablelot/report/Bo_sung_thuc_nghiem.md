# Kiểm tra độ ổn định và cải thiện cảnh báo của IoT IDS

Thí nghiệm bổ sung dùng 49.997 mẫu CIC-IoT2023 từ dữ liệu đã lưu. Trước khi chia tập, ba bản ghi DoS dư thừa được loại vì có vector đặc trưng trùng khi biểu diễn ở `float32`. Cả hai lần chia phân tầng 70/15/15 dùng seed 2027 và 2028, fit lại bộ chuẩn hóa từ train T1 và được kiểm tra chồng lấn trên chính các vector đầu vào của mô hình. Mỗi lần chia chạy ba seed huấn luyện 42, 43 và 44. Hai tập test lấy từ cùng nguồn và có thể chứa một số mẫu chung, nên đây là kiểm tra độ nhạy theo cách chia dòng. [Giao thức và cấu hình](../artifacts/robustness_2027_2028/protocol.json)

## Experience Replay giữ được kết quả khi chia lại dữ liệu

| Seed chia tập | Fine-tuning | ER-2000 | ER-2000 cân bằng | Joint | Mức quên Fine-tuning → ER-2000 |
|---|---:|---:|---:|---:|---:|
| 2027 | 0,1065 | 0,7940 | 0,7998 | 0,8229 | 87,05% → 8,27% |
| 2028 | 0,1033 | 0,8022 | 0,8021 | 0,8330 | 88,58% → 5,77% |

Điểm trong bảng là Macro-F1 cuối T4 trung bình theo ba seed trên từng tập test. ER-2000 tiếp tục giảm mạnh mức quên trên cả hai lần chia. Khi tái cân bằng hàm mất mát để lớp mới chiếm `1 / số lớp đã gặp`, Macro-F1 gộp tăng từ 0,7981 lên 0,8010, nhưng recall DDoS giảm từ 57,42% xuống 54,43% và tỷ lệ cảnh báo nhầm gần như giữ nguyên. Giữ ER-2000 làm cấu hình chính cho phần học liên tục. [Kết quả theo lần chia](../artifacts/robustness_2027_2028/split_means.csv)

## Điều chỉnh quyết định ở cuối T4

- **Ngưỡng cảnh báo.** Đo chênh lệch logit cao nhất của các lớp tấn công so với logit Benign. Chọn ngưỡng riêng cho mỗi checkpoint trên validation, với giới hạn giảm tối đa 1 điểm phần trăm tỷ lệ gắn cờ tấn công và 3 điểm phần trăm recall Recon tại đó. [Kết quả điều chỉnh ngưỡng](../artifacts/robustness_2027_2028/decision_metrics.csv)
- **Bộ phân loại phụ DoS/DDoS.** Huấn luyện HistGradientBoosting trên 400 mẫu DoS và 400 mẫu DDoS đang có trong replay buffer cuối T4. Bộ phân loại phụ chỉ được quyền đổi nhãn giữa DoS và DDoS. Trọng số kết hợp với MLP và độ lệch được chọn trên validation để tăng trung bình recall hai lớp, với giới hạn giảm recall DoS tối đa 2 điểm phần trăm so với cấu hình có ngưỡng tại đó. [Kết quả và cấu hình bộ phân loại phụ](../artifacts/robustness_2027_2028/specialist/metrics.csv)

| Quy tắc dự đoán | Macro-F1 | Cảnh báo nhầm | Gắn cờ tấn công | Recall Recon | Recall DoS | Recall DDoS |
|---|---:|---:|---:|---:|---:|---:|
| ER-2000 lấy lớp có điểm cao nhất | 0,7981 | 18,58% | 94,45% | 77,81% | 85,28% | 57,42% |
| ER-2000 có ngưỡng cảnh báo | 0,7975 | 16,37% | 93,84% | 75,37% | 85,28% | 57,42% |
| ER-2000 có ngưỡng và bộ phân loại phụ | **0,8091** | **16,37%** | 93,84% | 75,37% | **90,17%** | 58,26% |

Bảng lấy trung bình sáu lượt trên hai tập test. Cấu hình đầy đủ cải thiện Macro-F1 trên cả sáu lượt so với ER-2000 lấy lớp điểm cao nhất. Cải thiện chủ yếu đến từ DoS. Recall DDoS giảm từ 62,29% xuống 58,33% ở lần chia 2027 và tăng từ 52,56% lên 58,18% ở lần chia 2028. Kết quả DDoS còn phụ thuộc cách chia. Tỷ lệ gắn cờ chỉ đếm mẫu tấn công được dự đoán là một trong bốn lớp tấn công, còn recall từng lớp yêu cầu đúng loại tấn công. Đây là phân tích thử nghiệm ngoại tuyến cuối T4 trên cùng dữ liệu nguồn. [Số liệu theo seed](../artifacts/robustness_2027_2028/specialist/metrics.csv)

## Kết hợp MLP với mô hình cây trên cả năm lớp ở T4

Sau T4, một HistGradientBoostingClassifier học từ toàn bộ 2.000 mẫu còn trong replay buffer. Hai mô hình dự đoán xác suất cho năm lớp. Trọng số của mô hình cây được chọn theo Macro-F1 trên validation từ các giá trị 0, 0,25, 0,5, 0,75 và 1. Nhóm dùng cùng cấu hình và cùng quy tắc chọn trọng số trên lần chia bổ sung 2029. Đây là cải tiến quyết định cuối T4. Các chỉ số quên qua bốn giai đoạn và hình SHAP trong báo cáo thuộc về MLP.

| Lần chia | Cấu hình T4 | Macro-F1 | Cảnh báo nhầm | Recall DoS | Recall DDoS |
|---|---|---:|---:|---:|---:|
| 2027–2028, 6 lượt | ER-2000 | 0,7981 | 18,58% | 85,28% | 57,42% |
| 2027–2028, 6 lượt | Có ngưỡng và bộ phân loại phụ DoS/DDoS | 0,8091 | 16,37% | 90,17% | 58,26% |
| 2027–2028, 6 lượt | MLP + cây năm lớp | 0,8227 | 18,28% | 85,97% | 65,86% |
| 2029, 3 lượt | ER-2000 | 0,8019 | 20,09% | 87,62% | 57,56% |
| 2029, 3 lượt | Có ngưỡng và bộ phân loại phụ DoS/DDoS | 0,8024 | 17,40% | 92,58% | 54,31% |
| 2029, 3 lượt | MLP + cây năm lớp | 0,8193 | 21,22% | 86,04% | 66,24% |

Macro-F1 của MLP + cây cao hơn cấu hình có ngưỡng và bộ phân loại phụ ở cả chín lượt so sánh theo cặp. Cấu hình có ngưỡng vẫn cho tỷ lệ cảnh báo nhầm thấp nhất. Mô hình kết hợp cần lưu thêm cây và thực hiện hai lần dự đoán. Cả ba lần chia sử dụng cùng nguồn dữ liệu và chưa đánh giá theo thiết bị độc lập. [Số liệu cho hai lần chia đầu](../artifacts/robustness_2027_2028/buffer_classifier/metrics.csv) và [số liệu cho lần chia 2029](../artifacts/robustness_confirm_2029/buffer_classifier/metrics.csv).

## Chạy lại

Chạy từ thư mục `explainablelot`. Dùng một thư mục đích mới để lưu lần chạy.

```sh
python -m scripts.check_robustness --data artifacts/real_20261114_170843_824653/processed --out artifacts/robustness_repeat
python -m scripts.evaluate_pair_specialist --experiment artifacts/robustness_repeat
python -m scripts.evaluate_buffer_classifier --experiment artifacts/robustness_repeat
```

Để lặp lại lần chia thứ ba, thêm `--split-seeds 2029` vào lệnh đầu và dùng thư mục đích mới trong cả ba lệnh. Hai lần chia đầu gồm 24 lượt huấn luyện. Bộ kiểm tra đã đối chiếu 78 checkpoint với ma trận nhầm lẫn, xác thực bộ chuẩn hóa theo train T1, nguồn mẫu replay và ràng buộc chọn ngưỡng trên validation. [Kết quả kiểm tra](../artifacts/robustness_2027_2028/validation.json)
