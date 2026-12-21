# TÀI LIỆU HIỂU VÀ BẢO VỆ ĐỀ TÀI
Explainable Continual Learning for Adaptive Intrusion Detection in Evolving IoT Networks
Giải thích kiến thức, thực nghiệm đã thực hiện và câu trả lời khi thuyết trình

Tài liệu học và luyện bảo vệ, không thay thế báo cáo thực nghiệm. Số liệu được lấy trực tiếp từ lần chạy thật với 50.000 mẫu và 3 seed; các ví dụ tính tay được ghi rõ là minh họa.

## 1. Cách sử dụng tài liệu và ba mức kiến thức
### 1.1. Mục tiêu khi học
Bạn cần giải thích được vì sao làm đề tài, dữ liệu đi qua những bước nào, các mô hình khác nhau ở đâu và kết quả chứng minh được điều gì. Không cần học thuộc mọi thuật toán chưa sử dụng. Khi trả lời, phân biệt ba loại phát biểu: điều đã triển khai, điều quan sát được trong số liệu, và hướng mở rộng chưa kiểm chứng.
### 1.2. Ba mức ưu tiên
| Mức | Nội dung | Yêu cầu khi bảo vệ |
|---|---|---|
| 1 — Bắt buộc hiểu rõ | IDS/IoT; catastrophic forgetting; class-incremental; Fine-tuning/ER/Joint; tiền xử lý; macro-F1/recall/FAR; SHAP; kết quả và giới hạn | Tự giải thích bằng lời, đọc được hình và trả lời ví dụ cụ thể |
| 2 — Hiểu ý chính | MLP/ReLU/Adam; quota buffer; seed/std; explanation drift; chi phí và thiết bị biên | Mô tả cơ chế, mục đích, đánh đổi và giới hạn |
| 3 — Biết tên và phân biệt | KD, EWC, DER++, A-GEM, LwF; LIME, Integrated Gradients; TreeSHAP, KernelSHAP; BWT; các kịch bản CL khác | Nói được ý tưởng ngắn và khẳng định chưa triển khai trong bài |
### 1.3. Câu giới thiệu 30 giây
“Đề tài của em mô phỏng hệ thống phát hiện xâm nhập IoT học thêm các nhóm tấn công theo từng giai đoạn. Em so sánh học tiếp thông thường với Experience Replay và dùng Joint training làm mốc offline. Mục tiêu là đo khả năng giữ kiến thức cũ, đánh đổi bộ nhớ và minh họa dự đoán bằng SHAP. Thí nghiệm dùng 50.000 mẫu, ba seed và không triển khai giám sát mạng trực tiếp.”

## 2. IDS, IoT và năm lớp dữ liệu — mức 1
### 2.1. IDS là gì?
IDS là Intrusion Detection System: hệ thống phân tích hoạt động mạng hoặc máy chủ để phát hiện dấu hiệu xâm nhập và phát cảnh báo. Trong đề tài, đầu vào là một hàng đặc trưng lưu lượng CSV, đầu ra là một trong các lớp đã học. Mô hình không đọc trực tiếp gói tin và không tự chặn kết nối.
Tường lửa chủ yếu thực thi chính sách cho phép/chặn lưu lượng. IDS tập trung nhận diện và cảnh báo hoạt động đáng ngờ. Các sản phẩm thực tế có thể kết hợp chức năng, nên không nói tường lửa “không phát hiện tấn công” trong mọi trường hợp. IPS là cơ chế có thể can thiệp ngăn chặn; bài này chưa xây IPS.
### 2.2. Vì sao chọn IoT?
Mạng IoT có nhiều loại thiết bị, phần mềm và kiểu giao tiếp; khả năng cập nhật hoặc tài nguyên của từng thiết bị khác nhau. Một bộ phân loại học một lần có thể không thích ứng với các nhóm tấn công xuất hiện sau. Đây là động lực nghiên cứu CL; thí nghiệm của bài chỉ mô phỏng thêm lớp, chưa chứng minh được toàn bộ biến đổi của mạng thật.
### 2.3. Hiểu mỗi lớp bằng một câu
| Lớp | Ý nghĩa dễ nhớ | Điều cần phân biệt |
|---|---|---|
| Benign | Lưu lượng được gán nhãn bình thường | Bị gọi là tấn công sẽ gây cảnh báo nhầm |
| Recon | Do thám để tìm máy, cổng, dịch vụ hoặc điểm yếu | Quét cổng là ví dụ; không phải mọi thao tác quét đều có ác ý ngoài đời |
| DoS | Gây gián đoạn dịch vụ bằng cách làm cạn tài nguyên hoặc khai thác cơ chế xử lý | Không chỉ là “nhiều gói tin” |
| DDoS | Tấn công từ chối dịch vụ phân tán từ nhiều nguồn | Một hàng đặc trưng không nhất thiết chứa đủ thông tin để đếm nguồn |
| Mirai | Nhóm lưu lượng liên quan botnet Mirai trong dữ liệu | Tên một họ botnet, có thể tạo flood; không đồng nghĩa mọi botnet |
Các lớp là quy ước nhãn của bộ dữ liệu. Mirai có thể thực hiện flood giống DoS/DDoS, vì vậy ranh giới đặc trưng có thể chồng lấn. Không suy từ một tên nhãn rằng mô hình đã chứng minh được nguyên nhân thực tế của lưu lượng.

## 3. Continual Learning và hiện tượng quên — mức 1
### 3.1. Học một lần và học liên tục khác nhau thế nào?
Trong thiết lập học một lần, mô hình có thể huấn luyện trên toàn bộ train được cung cấp cùng lúc. Trong thiết lập CL của bài, dữ liệu được đưa vào theo task; Fine-tuning và ER không được truy cập lại toàn bộ kho train cũ. ER được phép giữ một bộ nhớ nhỏ. Vì vậy, câu “CL hoàn toàn không có dữ liệu cũ” không đúng với phương pháp replay đang dùng.
### 3.2. Vì sao catastrophic forgetting xảy ra?
Các task chia sẻ trọng số. Gradient từ dữ liệu mới tối ưu loss hiện tại, nhưng có thể làm thay đổi những trọng số đang cần để phân biệt lớp cũ. Nếu không có tín hiệu giữ kiến thức cũ, ranh giới phân loại có thể dịch chuyển mạnh. “Trọng số bị ghi đè” là cách nói trực giác; chính xác hơn là các cập nhật cho task mới gây nhiễu khả năng xử lý task trước.
Ví dụ: sau T1, mô hình phân biệt Benign và Recon. T2 chỉ cung cấp DoS mới. Nếu liên tục tối ưu chỉ trên DoS, mô hình có xu hướng dự đoán DoS cho nhiều đầu vào, làm recall Benign/Recon giảm. Phải đọc recall và confusion matrix để xác nhận, không chỉ nhìn loss train giảm.
### 3.3. Tại sao chọn class-incremental?
Bài cần mô phỏng việc bổ sung nhóm tấn công mới và kiểm tra mô hình có còn nhận diện nhóm cũ không. Sau mỗi task, số lớp phải phân biệt tăng lên. Khi dự đoán, mô hình không được biết đầu vào thuộc task nào. Đây là class-incremental theo giao thức đã chọn [2]. Thứ tự này là kịch bản nghiên cứu, không khẳng định tấn công ngoài đời xuất hiện theo đúng lịch đó.
### 3.4. Phân biệt các kịch bản khác — mức 3
Task-incremental thường cung cấp task-ID ở lúc suy luận hoặc đánh giá theo không gian đầu ra của từng task. Domain-incremental thường giữ bài toán/nhãn nhưng thay đổi miền dữ liệu, chẳng hạn thay thiết bị hoặc môi trường thu thập. Bài hiện tại không đánh giá độc lập hai kịch bản này; thay đổi lớp không bao quát mọi dạng concept drift.

## 4. Ba phương pháp đã triển khai — mức 1
### 4.1. Fine-tuning
Huấn luyện tiếp cùng một MLP qua T1–T4 chỉ với dữ liệu mới, không replay. Đây là baseline để quan sát ảnh hưởng của việc thiếu dữ liệu cũ. Trong kết quả hiện tại nó quên mạnh, nhưng không phải “cận dưới” được bảo đảm cho mọi bài toán.
### 4.2. Experience Replay (ER)
ER lưu một phần mẫu train cũ trong buffer rồi ghép với dữ liệu mới khi cập nhật mô hình. Loss chứa cả hai nguồn nên gradient vẫn nhận tín hiệu phân biệt lớp cũ [3]. Đây không phải giữ một mô hình riêng cho mỗi task: mỗi phương pháp cập nhật một MLP chung và lưu checkpoint theo thời điểm.
Trong mã: minibatch mới tối đa 128 mẫu; minibatch replay tối đa 128 mẫu, lấy không hoàn lại trong mỗi lần lấy. Nếu buffer ít hơn 128 thì lấy số đang có; mẫu có thể được lấy lại ở bước khác. Batch cuối có thể ít mẫu mới hơn, nên tỷ lệ không luôn đúng 1:1 cho từng batch cuối. T1 chưa có replay.
### 4.3. Buffer được cập nhật thế nào?
Giới hạn 500/2.000/5.000 là tổng số mẫu, không phải số mẫu mỗi lớp. Chia quota gần đều cho lớp đã gặp. Trong task hiện tại chỉ replay từ buffer hoàn tất ở task trước; sau khi chọn và nạp checkpoint tốt nhất mới thêm dữ liệu train lớp mới. Khi quota lớp cũ giảm, chỉ lấy từ các mẫu đang lưu, không đọc lại kho train cũ để nạp bù.
Ví dụ buffer 2.000: sau T1 có thể giữ 1.000 Benign và 1.000 Recon; sau T2 quota khoảng 667/667/666; sau T4 là 400 mẫu cho mỗi lớp nếu đủ mẫu. Những con số này minh họa quy tắc quota, không phải tăng tổng bộ nhớ mỗi khi thêm lớp.
### 4.4. Joint training
Joint dùng cùng kiến trúc nhưng học train của cả năm lớp cùng lúc, chọn checkpoint bằng validation năm lớp và đánh giá cuối. Đây là mốc tham chiếu offline có lợi thế dữ liệu, không tuân thủ hạn chế truy cập dữ liệu cũ như ER. Không gọi nó là cận trên toán học; nó không được bảo đảm luôn đạt điểm cao nhất.
### 4.5. Buffer lớn hơn có luôn tốt hơn?
Không. Bộ nhớ lớn có thể tăng độ đa dạng mẫu cũ, nhưng còn phụ thuộc đại diện dữ liệu, thứ tự học, tối ưu và biến thiên seed. Bài giữ replay batch tối đa 128 khi thay dung lượng: tăng capacity không có nghĩa mỗi bước replay thêm nhiều mẫu. Kết quả hiện tại ER-2.000 tốt hơn ER-5.000 về macro-F1 trung bình; chưa đủ để kết luận 2.000 là tối ưu cho mọi thiết lập.
### 4.6. So sánh công bằng đến đâu?
Fine-tuning/ER dùng cùng backbone, seed khởi tạo, dữ liệu mới, optimizer, learning rate và ngân sách epoch. Các luồng ngẫu nhiên cho thứ tự dữ liệu mới, lấy replay và cập nhật buffer được tách. Early stopping có thể dẫn đến số epoch/số cập nhật thực tế khác nhau. ER còn xử lý thêm mẫu cũ, vì thế phải báo cả số mẫu, số bước và thời gian; không nói hai phương pháp có chi phí tuyệt đối bằng nhau.

## 5. Dữ liệu thực tế và chống rò rỉ — mức 1
### 5.1. Nguồn dữ liệu và phiên bản đang sử dụng
CIC-IoT2023 do Canadian Institute for Cybersecurity, University of New Brunswick công bố. Trang chính thức mô tả 33 kiểu tấn công chia thành bảy họ, ngoài lưu lượng bình thường [1]. Bài chọn năm lớp gộp: Benign, Recon, DoS, DDoS, Mirai; loại các nhóm ngoài phạm vi. Đây không phải dùng toàn bộ họ tấn công của nguồn.
ZIP người dùng cung cấp chứa các CSV phân thư mục theo nhãn, không có cột label. Sau chọn phạm vi, giữ 299 CSV và PDF mô tả. Bản CSV thực tế có 39 cột đặc trưng; không khẳng định mọi bản phân phối CIC-IoT2023 đều có 39 cột. Nhãn được suy từ thư mục qua ánh xạ tường minh, không đưa tên thư mục vào đầu vào mô hình.
### 5.2. Dữ liệu đã đi qua những bước nào?
Quét 46.252.349 dòng thô của năm nhóm; phát hiện và loại 3 dòng thiếu cột. Lấy tối đa 20.000 bản ghi riêng biệt theo chuỗi CSV mỗi lớp để tạo pool 100.000 ứng viên. Kiểm tra dạng số, chuẩn hóa cách biểu diễn số/giá trị thiếu cho việc khử trùng; loại 733 vector có nhãn lớp mâu thuẫn trong pool, tương ứng 1.466 dòng. Sau đó chọn 10.000 mẫu sạch mỗi lớp, tổng 50.000 mẫu, vẫn giữ 25 nhãn gốc trong ánh xạ.
Quan trọng: kiểm tra mâu thuẫn trên pool ứng viên, không phải trên toàn bộ 46 triệu dòng. Lấy mẫu theo băm chuỗi trước rồi khử trùng dạng số sau không phải một chứng minh lấy mẫu đều trên mọi vector số duy nhất của toàn bộ nguồn. Hai bước đều lưu seed và provenance để truy về dòng gốc.
### 5.3. Chia train/validation/test
Tập 50.000 mẫu được chia phân tầng cố định: train 35.000, validation 7.500, test 7.500, tương ứng 70/15/15. Mỗi lớp có 7.000 train, 1.500 validation và 1.500 test. Split seed là 2026; các phương pháp dùng cùng split.
Khử trùng trước chia giúp tránh bản sao đặc trưng số xuất hiện ở cả train và test. Tuy nhiên, các dòng gần giống hoặc có chung phiên/thiết bị vẫn có thể tương quan chéo tập. Bài chưa chứng minh được độc lập theo phiên/thiết bị. Điểm test không tự đại diện cho hiệu quả trên mạng mới.
### 5.4. Vì sao chỉ fit scaler trên train T1?
Nếu fit scaler trên toàn bộ dữ liệu, mô hình gián tiếp dùng phân bố test hoặc các task tương lai ngay từ đầu. Với giao thức này, median, quyết định bỏ cột hoàn toàn thiếu và StandardScaler chỉ học từ train T1 rồi đóng băng. Validation/test và các task sau chỉ transform bằng bộ đã lưu. Tương lai có thể lệch phân bố và khó xử lý hơn; đó là giới hạn thực tế của lựa chọn này, không được sửa bằng cách fit lại trên test.
Ví dụ minh họa: T1 có giá trị [10, 20], trung bình 15; nếu dùng thêm một giá trị tương lai 1.000 thì trung bình đổi mạnh dù mô hình chưa được phép thấy tương lai. Dù scaler không dùng nhãn, việc fit nó vẫn học thông tin từ dữ liệu.
### 5.5. Xử lý NaN và inf
NaN là giá trị thiếu; inf có thể xuất hiện từ phép chia hoặc số không hữu hạn. Pipeline đổi inf thành thiếu, bỏ cột hoàn toàn thiếu dựa trên train T1, điền median train T1 rồi chuẩn hóa. Dữ liệu đầu vào phải đúng schema và dạng số; không âm thầm coi metadata chuỗi là đặc trưng. Mã có kiểm tra giá trị hữu hạn sau biến đổi và loss huấn luyện.

## 6. Task, MLP và quá trình huấn luyện
### 6.1. Lịch task cần nhớ — mức 1
| Task | Dữ liệu train mới | Các lớp phải phân biệt |
|---|---|---|
| T1 | Benign + Recon | Benign, Recon |
| T2 | DoS | Benign, Recon, DoS |
| T3 | DDoS | Benign, Recon, DoS, DDoS |
| T4 | Mirai | Cả 5 lớp |
Benign chỉ có trong dữ liệu mới ở T1; ER có thể giữ nó trong buffer, Fine-tuning không có lại nó. Đây là lý do phải theo dõi riêng recall Benign và tỷ lệ cảnh báo nhầm.
### 6.2. Không có task-ID nghĩa là gì?
Tại T3, đầu vào không được gắn thông báo “đây là DoS của T2”. Mô hình chọn trong cả bốn lớp đã gặp. MLP có năm đầu ra cố định, nhưng đầu ra lớp chưa học bị loại khỏi loss và lựa chọn dự đoán. Không che các lớp cũ để làm bài toán dễ hơn. Bài chưa đánh giá phát hiện lớp hoàn toàn chưa học theo nghĩa open-set.
### 6.3. MLP, ReLU, loss và Adam — mức 2
Kiến trúc là 39 → 128 → 64 → 5, ReLU sau hai lớp ẩn. Một lớp tuyến tính tính tổ hợp có trọng số của đầu vào; ReLU giữ phần dương và đưa phần âm về 0, giúp biểu diễn quan hệ phi tuyến. Mạng có 13.701 tham số, tính cả bias.
Cross-entropy phạt dự đoán không phù hợp nhãn thật. Backpropagation tính gradient; Adam dùng gradient và các thống kê của nó để cập nhật trọng số. Learning rate 0,001 kiểm soát độ lớn bước cập nhật. Không cần chứng minh đạo hàm khi thuyết trình, nhưng phải phân biệt loss để học và metric để đánh giá.
### 6.4. Chọn checkpoint và early stopping — mức 1
Epoch tối đa 40, patience 6. Sau mỗi epoch, đánh giá macro-F1 trên validation gộp các lớp đã gặp; lưu điểm tốt nhất, hòa điểm giữ epoch sớm hơn. Khi không cải thiện đủ lâu thì dừng. Nạp lại trọng số và trạng thái optimizer tương ứng checkpoint tốt nhất trước khi chuyển task.
Validation lớp cũ vẫn được phép dùng để chọn checkpoint theo giao thức, nhưng không dùng gradient hoặc thêm vào buffer. Đây là quyền truy cập cần công khai: bài không giả định hoàn toàn không có validation cũ. Test chỉ dùng báo cáo, không điều chỉnh cấu hình dựa trên điểm test.
### 6.5. Seed và mean ± std — mức 2
Ba seed huấn luyện là 42, 43, 44; giữ cùng split. Seed tác động khởi tạo, thứ tự batch và replay. Mean là kết quả trung bình; std mô tả độ phân tán giữa ba lần chạy. Std nhỏ không chứng minh đúng trên mọi mạng, cũng không tự là khoảng tin cậy hay kiểm định ý nghĩa thống kê.

## 7. Metric và cách đọc hình — mức 1
### 7.1. Precision, Recall và F1
Với một lớp đang xét theo one-versus-rest: TP là mẫu của lớp đó được nhận đúng; FP là lớp khác bị gọi thành lớp đó; FN là mẫu lớp đó bị gọi sang lớp khác. Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2×Precision×Recall/(Precision+Recall), tương đương 2TP/(2TP+FP+FN). Trường hợp mẫu số 0 trong mã được xử lý bằng zero_division=0 [5].
Ví dụ tính tay: có 100 cuộc tấn công, nhận ra 80 (TP=80), bỏ sót 20 (FN=20), và báo nhầm 10 mẫu bình thường thành tấn công (FP=10). Precision = 80/90 ≈ 88,89%; Recall = 80/100 = 80%; F1 ≈ 84,21%. Đây là ví dụ minh họa nhị phân, không phải số đo thực nghiệm của đề tài.
### 7.2. Macro-F1 và Accuracy
Accuracy là tỷ lệ dự đoán đúng tổng thể. Macro-F1 tính F1 riêng cho mỗi lớp đã gặp rồi lấy trung bình không trọng số. Không tính macro-F1 bằng cách lấy F1 của precision trung bình và recall trung bình. Đề tài dùng macro-F1 để chú ý ngang nhau các lớp và kết hợp precision/recall, đặc biệt khi lớp cũ bị quên.
Dữ liệu nguồn mất cân bằng mạnh, nhưng tập đã chọn cân bằng 10.000 mẫu/lớp. Vì vậy không nói tập test hiện tại vẫn mất cân bằng lớp. Dù cân bằng, chỉ xem accuracy vẫn không cho biết lớp nào đang bị quên; cần recall và confusion matrix. Macro-F1 tại T1 trung bình hai lớp, tại T4 năm lớp, nên đường theo task đồng thời phản ánh số lớp/bài toán thay đổi, không phải tự nó là chỉ số forgetting thuần túy.
### 7.3. FPR/FAR và bỏ sót tấn công
Nếu gộp bốn lớp tấn công thành “attack”, false positive là Benign bị dự đoán thành bất kỳ attack nào. FAR trên Benign = số Benign bị gọi là tấn công / tổng Benign test = 1 − recall Benign. Đại lượng này tương ứng FPR của bài toán nhị phân attack-versus-benign; không nhầm với FPR one-versus-rest cho từng nhãn tấn công.
Tấn công bị gọi thành Benign là bỏ sót. DoS bị gọi thành DDoS vẫn là sai trong phân loại đa lớp, nhưng chưa phải bỏ sót theo định nghĩa attack-versus-benign. Hai loại lỗi cần được phân biệt khi đọc demo.
### 7.4. Forgetting đang tính trong bài
Với mỗi lớp cũ trong Benign, Recon, DoS và DDoS, lấy recall lớn nhất tại các mốc trước T4 mà lớp đã xuất hiện, trừ recall ở T4; trung bình bốn chênh lệch đó. Mirai không nằm trong nhóm này vì chỉ mới học tại T4. Không chặn số âm: nếu recall cuối cao hơn mọi mốc trước thì thành phần âm biểu thị cải thiện.
Ví dụ minh họa: recall lớp cũ tốt nhất trước T4 là 0,90, cuối còn 0,70 thì thành phần forgetting = 0,20. Phải gọi đây là forgetting theo recall lớp cũ, không trộn với định nghĩa accuracy theo task.
### 7.5. BWT khác gì? — mức 3
Backward Transfer thường so sánh hiệu năng cuối trên các task cũ với hiệu năng lúc vừa học xong từng task; phải chỉ rõ metric và tập đánh giá [6]. Bài hiện tại chưa tính BWT, nên không nói đã có kết quả BWT. Nếu muốn bổ sung phải định nghĩa ma trận đánh giá theo task nhất quán, không đổi nhãn heatmap recall thành BWT.
### 7.6. Ba loại hình cần đọc được
Đường macro-F1: trục ngang là sau T1–T4, trục dọc là macro-F1 trên các lớp đã gặp. Thanh sai số là std giữa seed. Fine-tuning giảm mạnh trong bài này; cần đối chiếu recall để nhận diện mất kiến thức cũ.
Heatmap recall: hàng là thời điểm sau task, cột là lớp. Ô lớp chưa học để trống. Đọc một cột từ trên xuống để theo dõi lớp đó. Đây không phải ma trận accuracy task-versus-task; đường chéo không có ý nghĩa “tất cả đều là vừa học lớp đó”.
Confusion matrix: hàng là nhãn thật, cột là nhãn dự đoán theo biểu đồ của bài. Đường chéo là đúng, ô ngoài đường chéo là nhầm. Tổng hàng là số mẫu thật của lớp; bản T4 có 1.500 mẫu mỗi hàng. Luôn đọc nhãn trục trước khi diễn giải hình từ nguồn khác.
[[FIG:macro_f1_by_task.png]]
[[FIG:recall_heatmap_finetune_b0.png]]
[[FIG:recall_heatmap_er_b2000.png]]

## 8. Kết quả thực tế và cách phát biểu kết luận
### 8.1. Bảng kết quả cuối
| Phương pháp | Macro-F1 cuối | FAR Benign | Số seed |
| Fine-tuning | 0.0868 ± 0.0345 | 1.0000 ± 0.0000 | 3 |
| ER-500 | 0.7883 ± 0.0108 | 0.2153 ± 0.0093 | 3 |
| ER-2.000 | 0.8067 ± 0.0019 | 0.1969 ± 0.0135 | 3 |
| ER-5.000 | 0.8000 ± 0.0028 | 0.1991 ± 0.0031 | 3 |
| Joint | 0.8204 ± 0.0027 | 0.1707 ± 0.0214 | 3 |
Các số sau dấu ± là độ lệch chuẩn qua ba seed, không phải sai số đo trên nhiều split. Joint đứng cao nhất trong các cấu hình đã chạy; trong nhóm ER, buffer 2.000 có macro-F1 trung bình cao nhất. Không dùng bảng này để khẳng định một cận trên/cận dưới lý thuyết.
### 8.2. Recall từng lớp cho thấy điều gì?
| Phương pháp | Benign | Recon | DoS | DDoS | Mirai |
| Fine-tuning | 0.0000 | 0.0567 | 0.0000 | 0.0000 | 1.0000 |
| ER-500 | 0.7847 | 0.7391 | 0.9316 | 0.5231 | 0.9973 |
| ER-2.000 | 0.8031 | 0.7747 | 0.8669 | 0.6096 | 0.9951 |
| ER-5.000 | 0.8009 | 0.7724 | 0.9000 | 0.5540 | 0.9967 |
| Joint | 0.8293 | 0.7607 | 0.8631 | 0.6578 | 0.9973 |
Fine-tuning có thể học rất tốt lớp cuối Mirai nhưng gần như mất khả năng phân loại nhiều lớp cũ. Vì vậy recall Mirai cao không có nghĩa toàn bộ IDS tốt. ER giữ được nhiều lớp cũ hơn, nhưng DDoS vẫn là lớp khó hơn trong kết quả hiện tại; cần nhìn nhầm giữa DoS/DDoS và các lớp khác thay vì chỉ nêu điểm tổng.
### 8.3. Quên kiến thức và đánh đổi
| Phương pháp | Forgetting recall lớp cũ |
| Fine-tuning | 0.8854 ± 0.0246 |
| ER-500 | 0.1154 ± 0.0407 |
| ER-2.000 | 0.0558 ± 0.0283 |
| ER-5.000 | 0.0490 ± 0.0277 |
ER-2.000 còn cảnh báo nhầm Benign khoảng 19,69%. Nếu diễn giải trên 1.000 mẫu Benign có phân bố giống test, tỷ lệ này tương ứng khoảng 197 mẫu bị gọi là tấn công; đây là phép quy đổi tỷ lệ, không phải dự báo số cảnh báo trong mạng thật. FAR cao là giới hạn đáng kể, chưa đủ để triển khai vận hành.
Buffer tăng từ 500 lên 2.000 cải thiện macro-F1 trong lần thử, nhưng 5.000 không tiếp tục cải thiện. Không vội giải thích nguyên nhân bằng một câu duy nhất: độ đại diện, tối ưu và tương tác task đều có thể liên quan, cần thêm thí nghiệm để tách tác động.
### 8.4. Kết luận có thể nói khi bảo vệ
“Trong kịch bản class-incremental, split và cấu hình đã xét, ER hạn chế quên so với Fine-tuning và tiến gần mốc Joint. ER-2.000 đạt macro-F1 khoảng 0,8067, so với 0,0868 của Fine-tuning và 0,8204 của Joint. Tuy nhiên, cảnh báo nhầm Benign còn khoảng 19,69%, nên kết quả chứng minh tính hữu ích của replay trong mô phỏng, chưa chứng minh một IDS sẵn sàng triển khai.”
[[FIG:buffer_sensitivity.png]]
[[FIG:confusion_er_b2000_s42.png]]

## 9. SHAP, XAI và đọc giải thích — mức 1
### 9.1. Vì sao cần giải thích?
Một nhãn cảnh báo chưa cho quản trị viên biết mô hình đang dựa vào dấu hiệu nào. XAI bổ sung thông tin để xem xét cảnh báo, phát hiện mô hình phụ thuộc đặc trưng bất thường và hỗ trợ kiểm tra lỗi. Giải thích có thể hỗ trợ đánh giá hệ thống, nhưng không tự bảo đảm mô hình đáng tin hoặc dự đoán đúng.
### 9.2. SHAP giải thích cái gì trong bài?
Ý tưởng Shapley phân bổ đóng góp cho các đặc trưng đối với một đầu ra so với mức tham chiếu. Pipeline dùng SHAP GradientExplainer, dựa trên expected gradients, trên xác suất softmax của lớp đang giải thích. Đây là xấp xỉ; tổng đóng góp cộng mức đầu ra trung bình trên background được kỳ vọng gần đầu ra đang xét khi đủ điều kiện và đủ mẫu, không khẳng định luôn bằng chính xác ở mỗi lần lấy mẫu [4].
Đóng góp dương nâng đầu ra của lớp đang giải thích so với nền, đóng góp âm hạ đầu ra đó. Dấu không mang nghĩa “tốt/xấu” về an ninh. Giải thích cho Benign và cho DDoS là hai câu hỏi khác nhau; luôn nêu tên lớp đầu ra.
### 9.3. Tên phương pháp phải nói đúng
Đã dùng: “SHAP GradientExplainer — expected gradients”. Không gọi nó là DeepSHAP hoặc Captum GradientSHAP. TreeSHAP dành cho mô hình cây; MLP không có cấu trúc cây. KernelSHAP là lựa chọn tổng quát khác, nhưng không phải công cụ đã chạy trong bài. Các tên này không hoán đổi tùy ý.
### 9.4. Tại sao background cố định từ T1?
Background gồm 100 mẫu train T1: 50 Benign và 50 Recon; không lấy từ validation/test hoặc lớp tương lai. Giữ nguyên qua các task và phương pháp để nền tham chiếu nhất quán. Khi giải thích DoS/DDoS/Mirai, vẫn so với nền Benign/Recon, không phải phân bố toàn bộ năm lớp.
Nếu đồng thời đổi background và mô hình, thay đổi SHAP có thể đến từ cả hai. Bài chọn background cố định để thuận tiện so sánh thời điểm. Đây là một quy ước phù hợp mục tiêu, không phải background tốt nhất cho mọi ứng dụng.
### 9.5. Đọc hình tổng hợp và hình từng mẫu
Hình tổng hợp hiện có lấy mean absolute contribution trên tập nhỏ được giải thích, cho biết đặc trưng nào có ảnh hưởng lớn về độ lớn. Vì đã lấy trị tuyệt đối, hình không cho biết chiều tăng/giảm hoặc giá trị cao/thấp tác động ra sao. Không đọc nó như beeswarm có màu biểu diễn giá trị đặc trưng.
Hình từng mẫu có dấu đóng góp và lớp đầu ra. Khi đọc: nói nhãn thật, nhãn dự đoán, đầu ra đang giải thích, xác suất chưa hiệu chuẩn, rồi ba đặc trưng ảnh hưởng mạnh nhất. Giá trị gốc cho biết mẫu có gì; đóng góp cho biết mô hình sử dụng nó ra sao. Không kết luận một ngưỡng đặc trưng là quy luật nhân quả phổ quát.
### 9.6. Ví dụ lấy từ kết quả thật
### Ví dụ thật — Benign dự đoán đúng

ID clean.csv:8613; nhãn thật Benign; dự đoán Benign; giải thích đầu ra Benign; xác suất chưa hiệu chuẩn 0.9553.

| Đặc trưng | Giá trị gốc | Đóng góp vào đầu ra đang giải thích |
| HTTPS | 0.7 | +0.1579 |
| Header_Length | 32.0 | +0.1025 |
| ack_count | 10.0 | -0.0768 |

Cách nói: các đặc trưng trên làm mô hình nghiêng về hoặc xa lớp đầu ra được nêu; không từ dấu đóng góp suy ra nguyên nhân thực tế. Nếu nhãn thật khác dự đoán, đây là giải thích một quyết định sai.

[[PIC:C:\IoT\explainablelot\artifacts\real_20261114_170843_824653\explain_er_b2000_s42\example_0.png]]

### Ví dụ thật — Cảnh báo nhầm

ID clean.csv:8873; nhãn thật Benign; dự đoán Recon; giải thích đầu ra Recon; xác suất chưa hiệu chuẩn 0.8456.

| Đặc trưng | Giá trị gốc | Đóng góp vào đầu ra đang giải thích |
| HTTPS | 0.2 | +0.3949 |
| ICMP | 0.3 | +0.2525 |
| ack_count | 2.0 | -0.1773 |

Cách nói: các đặc trưng trên làm mô hình nghiêng về hoặc xa lớp đầu ra được nêu; không từ dấu đóng góp suy ra nguyên nhân thực tế. Nếu nhãn thật khác dự đoán, đây là giải thích một quyết định sai.

[[PIC:C:\IoT\explainablelot\artifacts\real_20261114_170843_824653\explain_er_b2000_s42\example_10.png]]

### Ví dụ thật — Tấn công bị bỏ sót

ID clean.csv:14702; nhãn thật Recon; dự đoán Benign; giải thích đầu ra Benign; xác suất chưa hiệu chuẩn 0.6644.

| Đặc trưng | Giá trị gốc | Đóng góp vào đầu ra đang giải thích |
| HTTPS | 0.7 | +0.1962 |
| psh_flag_number | 0.3 | -0.1047 |
| fin_flag_number | 0.1 | -0.0918 |

Cách nói: các đặc trưng trên làm mô hình nghiêng về hoặc xa lớp đầu ra được nêu; không từ dấu đóng góp suy ra nguyên nhân thực tế. Nếu nhãn thật khác dự đoán, đây là giải thích một quyết định sai.

[[PIC:C:\IoT\explainablelot\artifacts\real_20261114_170843_824653\explain_er_b2000_s42\example_16.png]]

### Ví dụ thật — Nhầm giữa các loại tấn công

ID clean.csv:20666; nhãn thật DoS; dự đoán DDoS; giải thích đầu ra DDoS; xác suất chưa hiệu chuẩn 0.8841.

| Đặc trưng | Giá trị gốc | Đóng góp vào đầu ra đang giải thích |
| ack_count | 79.0 | +0.5555 |
| Number | 100.0 | +0.5188 |
| Tot sum | 98811.0 | -0.4314 |

Cách nói: các đặc trưng trên làm mô hình nghiêng về hoặc xa lớp đầu ra được nêu; không từ dấu đóng góp suy ra nguyên nhân thực tế. Nếu nhãn thật khác dự đoán, đây là giải thích một quyết định sai.

[[PIC:C:\IoT\explainablelot\artifacts\real_20261114_170843_824653\explain_er_b2000_s42\example_2.png]]
Một mẫu dự đoán sai vẫn có thể được giải thích: SHAP giải thích vì sao mô hình nghiêng về đầu ra sai, không “sửa” dự đoán và không xác nhận nhãn sai thành đúng. Điểm 0,95 không được gọi là độ tin cậy đã kiểm chứng vì bài chưa hiệu chuẩn xác suất.
### 9.7. Explanation drift — mức 2
Explanation drift là thay đổi của giải thích theo thời gian học. Bài so sánh ER-2.000 seed 42 ở T1/T4 trên cùng 20 mẫu lớp cũ, cùng đầu ra Benign, background và nsamples=200. Đã kiểm tra trùng ID và đầu vào sau biến đổi.
Hình so sánh cho thấy phân bố độ lớn đóng góp thay đổi; không có chỉ số drift được chuẩn hóa hay kiểm định đầy đủ độ trung thực giải thích. Đầu ra softmax tại T1 xét hai lớp, T4 xét năm lớp, nên cấu trúc cạnh tranh xác suất cũng thay đổi; giữ tên đầu ra không làm hai không gian đầu ra hoàn toàn giống nhau. Không suy riêng từ thay đổi SHAP rằng mô hình quên; kết hợp recall và lỗi dự đoán.
[[FIG:shap_same_samples_T1_T4.png]]
### 9.8. Hạn chế phải công khai
SHAP phụ thuộc background, lớp đầu ra, số mẫu lấy xấp xỉ và dữ liệu đem giải thích. Gradient có thể bị ảnh hưởng bởi cấu trúc/độ nhạy mô hình. Đặc trưng tương quan làm diễn giải đóng góp khó hơn; tổng hợp trên 20 mẫu không đại diện toàn bộ test. Đóng góp không chứng minh quan hệ nhân quả hoặc cơ chế thật của cuộc tấn công.

## 10. Chi phí và triển khai thiết bị biên — mức 2
### 10.1. Đã đo và chưa đo
Đã đo trên CPU máy chạy thí nghiệm: thời gian train, số bước cập nhật, mẫu đã xử lý, thời gian suy luận sau warm-up, và SHAP. Thời gian suy luận là thời gian trung bình mỗi mẫu khi xử lý batch, có chi phí gom batch/chuyển kết quả; không đồng nhất độ trễ một yêu cầu độc lập. Chưa đo trên Raspberry Pi, gateway hoặc cảm biến thật.
| Phương pháp | Tổng train, giây | Suy luận batch, ms/mẫu |
| Fine-tuning | 3.079 ± 0.538 | 0.001620 ± 0.000643 |
| ER-500 | 4.745 ± 0.592 | 0.001485 ± 0.000511 |
| ER-2.000 | 5.212 ± 0.249 | 0.001145 ± 0.000225 |
| ER-5.000 | 5.994 ± 2.204 | 0.001106 ± 0.000226 |
| Joint | 5.188 ± 0.428 | 0.001189 ± 0.000425 |
### 10.2. MLP nhỏ có bảo đảm chạy trên mọi IoT không?
Không. Mạng 13.701 tham số có khoảng 54.804 byte trọng số nếu lưu float32, chưa tính framework, activation và pipeline. Mô hình nhỏ gợi ý khả năng khảo sát trên gateway/edge, nhưng chưa chứng minh mức RAM, điện năng hoặc độ trễ trên phần cứng mục tiêu. Thiết bị cảm biến rất yếu khác gateway có hệ điều hành.
Replay cũng tốn bộ nhớ dữ liệu và chi phí huấn luyện. Ví dụ 2.000 mẫu × (39 feature float32 + nhãn int64) khoảng 328.000 byte dữ liệu thô, chưa tính overhead; đây là ước lượng định dạng, không phải đo RAM tiến trình. Trong mô phỏng, file buffer lưu chỉ mục vào dữ liệu đã nạp, nên kích thước file chỉ mục không phản ánh đủ bộ nhớ lưu mẫu ở hệ thống thật.
### 10.3. Nếu không được lưu mẫu cũ thì sao?
Cần đổi phương pháp hoặc ràng buộc, không thể gọi ER hiện tại là không lưu dữ liệu. Có thể khảo sát regularization, distillation không dùng mẫu cũ, replay sinh hoặc lưu biểu diễn phù hợp chính sách. Các phương án vẫn có chi phí và rủi ro; biểu diễn trung gian không mặc nhiên bảo đảm riêng tư. Bài này chưa thực nghiệm các lựa chọn đó.

## 11. Thuật ngữ mở rộng — mức 3
| Tên | Ý tưởng ngắn | Trạng thái trong bài |
|---|---|---|
| KD — Knowledge Distillation | Dùng đầu ra/biểu diễn của teacher để hướng dẫn student; tùy phương pháp có thể dùng dữ liệu mới hoặc bộ nhớ | Chưa triển khai |
| EWC | Hạn chế đổi trọng số được ước lượng là quan trọng cho kiến thức cũ | Chưa triển khai |
| LwF | Một hướng distillation để giảm mất kiến thức cũ khi học tiếp | Chưa triển khai |
| DER++ | Kết hợp replay với lưu/khớp đầu ra cũ và loss nhãn | Chưa triển khai |
| A-GEM | Dùng thông tin gradient từ bộ nhớ để hạn chế cập nhật gây hại | Chưa triển khai |
| LIME | Xấp xỉ hành vi mô hình quanh một mẫu bằng mô hình dễ diễn giải | Chưa triển khai |
| Integrated Gradients | Tích phân gradient dọc đường từ đầu vào tham chiếu tới mẫu | Chưa triển khai riêng |
| DeepSHAP / TreeSHAP / KernelSHAP | Các cách tính/xấp xỉ thuộc họ công cụ SHAP với giả định/cấu trúc khác nhau | Không phải công cụ đã dùng |
Khi bị hỏi sâu về một phương pháp chưa dùng, trả lời ý tưởng và giới hạn hiểu biết, rồi liên hệ vì sao bài ưu tiên ER đơn giản, dễ kiểm tra với thời gian và tài nguyên hiện có. Không gán kết quả của ER cho thuật toán khác.

## 12. Bộ câu hỏi và câu trả lời gợi ý
### Câu 1. Đề tài giải quyết vấn đề gì?
Mô hình phát hiện xâm nhập cần học thêm nhóm tấn công mới nhưng vẫn nhận diện được nhóm cũ. Em kiểm tra mức quên khi Fine-tuning, khả năng giảm quên của ER và dùng SHAP minh họa dự đoán. Phạm vi là mô phỏng ngoại tuyến có nhãn.
### Câu 2. Điểm đóng góp của bài là gì?
Em xây dựng pipeline có thể chạy lại: dữ liệu và split cố định, scaler chỉ train T1, các phương pháp cùng backbone, buffer giới hạn rõ ràng, đánh giá theo lớp và giải thích nền cố định. Đây là nghiên cứu ứng dụng/thực nghiệm, không đề xuất một thuật toán CL mới.
### Câu 3. Vì sao không chỉ dùng Joint?
Joint là mốc offline hữu ích nhưng cần truy cập toàn bộ train. Bài muốn kiểm tra trường hợp không được giữ kho cũ đầy đủ, nên ER có giới hạn mẫu. Kết quả Joint cao hơn không làm bài toán CL mất ý nghĩa.
### Câu 4. Fine-tuning thấp như vậy có phải lỗi code?
Mức thấp có thể phù hợp với kịch bản task mới chỉ có một lớp và không replay, nhưng em không dùng điều đó làm bằng chứng duy nhất. Em đã kiểm tra split, masking, support test, checkpoint và recall từng lớp; T1 giống nhau giữa các phương pháp. Số liệu cho thấy lớp cuối được học tốt trong khi nhiều lớp cũ suy giảm. Không khẳng định mọi mức giảm đều chắc chắn không có lỗi chỉ từ một biểu đồ.
### Câu 5. ER có học lại toàn bộ dữ liệu cũ không?
Không. Khi học task mới, ER chỉ replay từ buffer task trước. Sau task, quota lớp cũ giảm bằng cách chọn trong mẫu đang giữ; không nạp bù từ kho cũ. Validation cũ được dùng riêng để chọn checkpoint và được công khai, không được dùng gradient/replay.
### Câu 6. Vì sao 2.000 tốt hơn 5.000?
Đó là kết quả quan sát ở cấu hình hiện tại. Capacity thay đổi độ đa dạng bộ nhớ nhưng replay batch giữ tối đa 128. Kết quả còn chịu tác động tối ưu và đại diện mẫu. Em chưa có thí nghiệm tách cơ chế đủ để khẳng định nguyên nhân hoặc độ tối ưu phổ quát.
### Câu 7. Vì sao không dùng accuracy làm metric chính?
Em cần coi trọng từng lớp và cả precision/recall, nên chọn macro-F1 rồi kiểm tra recall từng lớp. Nguồn gốc mất cân bằng, nhưng tập thí nghiệm đã cân bằng; em không dựa vào lý do mất cân bằng của test hiện tại để bỏ qua accuracy. Accuracy đơn lẻ không giải thích lớp nào bị quên.
### Câu 8. Tại sao scaler chỉ fit T1 mà không phải toàn bộ train?
Trong giao thức học theo thời gian, train của task tương lai chưa được phép dùng ở đầu. Chỉ fit train T1 giúp tránh nhìn trước phân bố tương lai, sau đó đóng băng để các phương pháp dùng cùng biến đổi. Toàn bộ test và validation không tham gia fit scaler.
### Câu 9. Tại sao chọn 5 lớp mà không toàn bộ 34 nhãn?
Để có bài toán class-incremental quy mô phù hợp thời gian và tài nguyên, em gộp các subtype thành năm lớp đã chốt. Điều này giảm độ chi tiết phân loại; không kết luận đã giải quyết tất cả kiểu tấn công trong nguồn.
### Câu 10. Có phát hiện được tấn công hoàn toàn chưa học không?
Chưa đánh giá open-set. Ở mỗi mốc, mô hình chỉ chọn trong lớp đã gặp; lớp mới được đưa vào train ở task tương ứng rồi mới đánh giá. Không mô tả kịch bản này như phát hiện zero-day đã được chứng minh.
### Câu 11. SHAP có cho biết vì sao tấn công xảy ra không?
Không. Nó phân bổ đóng góp của đặc trưng vào đầu ra mô hình so với nền đã chọn. Nó hỗ trợ hiểu mô hình, không chứng minh nguyên nhân thật hoặc bảo đảm nhãn dự đoán đúng.
### Câu 12. Vì sao dùng GradientExplainer?
Mô hình là MLP có gradient, nên em dùng expected gradients trong SHAP GradientExplainer để xấp xỉ đóng góp. TreeSHAP không phù hợp trực tiếp với cấu trúc MLP. Em không gọi công cụ này là DeepSHAP.
### Câu 13. Tại sao không đổi background khi thêm lớp?
Mục tiêu của em có so sánh giải thích qua thời điểm. Giữ background T1 tránh thay đồng thời nền tham chiếu; đổi nền là một thiết kế khác cần nghiên cứu riêng. Đổi lại, giải thích lớp mới vẫn tham chiếu Benign/Recon, và em nêu rõ giới hạn đó.
### Câu 14. SHAP thay đổi có nghĩa là mô hình quên không?
Không đủ. Giải thích thay đổi có thể do cập nhật biểu diễn, cạnh tranh đầu ra hoặc xấp xỉ. Em kiểm tra trên cùng mẫu/lớp/background rồi đối chiếu recall và dự đoán. Chỉ số forgetting của em dựa trên recall, không dựa trên khoảng cách giữa các giá trị SHAP.
### Câu 15. Xác suất 0,95 có nghĩa đúng 95% không?
Chưa thể nói vậy. Đó là xác suất softmax chưa hiệu chuẩn. Muốn phát biểu về độ tin cậy cần kiểm tra calibration trên dữ liệu phù hợp; bài chưa thực hiện bước đó.
### Câu 16. Recall Mirai gần 1 có chứng minh bài thành công không?
Không riêng nó. Mirai là lớp cuối; mô hình có thể đoán Mirai cho rất nhiều mẫu để đạt recall Mirai cao nhưng quên lớp khác. Em xem macro-F1, precision/nhầm lẫn và recall lớp cũ cùng lúc.
### Câu 17. Kết quả tốt nhất là phương pháp nào?
Joint cao nhất về macro-F1 cuối trong các run đã thử nhưng có lợi thế dữ liệu offline. Trong nhóm CL dùng replay, ER-2.000 cao nhất về macro-F1 trung bình. “Tốt nhất” còn phụ thuộc bộ nhớ, FAR và chi phí; không kết luận chỉ bằng một số.
### Câu 18. Hạn chế lớn nhất của bài?
Cảnh báo nhầm Benign còn cao; split theo dòng có nguy cơ tương quan; mới một thứ tự task và một split; ba seed chưa bao quát nhiều điều kiện; SHAP chỉ giải thích tập nhỏ; chưa chạy IoT thật hoặc kiểm tra lớp chưa biết. Đây là kết quả thực nghiệm có phạm vi, chưa phải sản phẩm vận hành.
### Câu 19. Có chạy trên thiết bị IoT thật được không?
MLP nhỏ tạo cơ sở để khảo sát, nhưng em mới đo CPU máy thí nghiệm. Muốn khẳng định trên edge cần đóng gói tiền xử lý/thu thập đặc trưng, đo RAM/điện/độ trễ trên thiết bị đích và thử lưu lượng mới. Em chưa làm phần đó.
### Câu 20. Nếu làm tiếp bạn sẽ ưu tiên gì?
Em ưu tiên giảm FAR và đánh giá tổng quát bằng phiên/thiết bị độc lập, nhiều thứ tự task, kiểm tra hiệu chuẩn và đánh đổi phát hiện/bỏ sót. Khi cần chọn ngưỡng hoặc siêu tham số, dùng validation và đánh giá trên test độc lập; không sửa ngưỡng theo test đã công bố rồi coi đó là test mới.

## 13. Kịch bản thuyết trình 10–12 phút
| Thời gian | Nội dung | Một câu phải nói được |
|---|---|---|
| 0–1 phút | Vấn đề và mục tiêu | Học tấn công mới có thể làm quên tấn công cũ |
| 1–3 phút | Dữ liệu, làm sạch và T1–T4 | 50.000 mẫu cân bằng, scaler chỉ train T1, không nhận task-ID |
| 3–5 phút | Fine-tuning, ER, Joint | ER trộn mẫu buffer, Joint có lợi thế truy cập toàn bộ train |
| 5–8 phút | Đường F1, heatmap và bảng cuối | ER giữ lớp cũ tốt hơn nhưng FAR còn cao |
| 8–10 phút | Một cảnh báo và SHAP | Đọc nhãn thật/dự đoán, lớp giải thích và top 3 đặc trưng |
| 10–12 phút | Giới hạn, demo và hướng tiếp | Chưa triển khai IoT thật; chưa chứng minh tổng quát ngoài split |
Đừng đọc toàn bộ bảng số. Chọn một hình cho hiện tượng quên và một ví dụ SHAP để giải thích kỹ. Khi không biết nguyên nhân của một kết quả, nói rõ đó là quan sát và đề xuất thí nghiệm kiểm tra, thay vì khẳng định suy đoán.

## 14. Demo, tệp cần mở và kiểm tra trước buổi bảo vệ
### 14.1. Demo không cần huấn luyện lại
Mở slide HTML trong deliverables, dùng phím mũi tên. Mở sẵn hình macro-F1, hai heatmap, một ví dụ cảnh báo nhầm và hình SHAP T1/T4. Checkpoint và giải thích đã lưu nên không cần chờ chạy lại toàn bộ thí nghiệm khi thuyết trình.
### 14.2. Nếu muốn chạy lại một lời giải thích
cd C:\IoT\explainablelot

.\.venv\Scripts\python.exe -m src.explain --data artifacts\real_20261114_170843_824653\processed --checkpoint artifacts\real_20261114_170843_824653\runs\er_b2000_s42\T4.pt --out artifacts\demo_bao_ve_moi --samples 5 --nsamples 200
Lệnh dùng pipeline/checkpoint đã lưu; không fit lại scaler. Thư mục đích phải chưa tồn tại. Nếu dùng CSV mới, cần cùng schema đặc trưng. Đừng dùng file lớn hoặc dữ liệu chưa thử lần nào ngay trong buổi bảo vệ.
### 14.3. Những tệp quan trọng
| Tệp/thư mục | Vai trò |
|---|---|
| README.md và VALIDATION.md | Cách chạy, kết quả kiểm chứng và giới hạn |
| data/raw_audit.json | Số dòng thô và cấu trúc nguồn |
| data/candidates/sampling.json | Lấy mẫu, seed và dòng sai cấu trúc |
| data/ready/curation.json | Loại mâu thuẫn và chọn 50.000 mẫu |
| data/*_provenance.csv | Truy từ dữ liệu sạch qua ứng viên tới nguồn |
| processed/metadata.json, pipeline.joblib, dataset.npz | Split, background, scaler và dữ liệu mô hình |
| runs/config.json, environment.json, source_hashes.json | Cấu hình và nguồn tái lập |
| runs/metrics.csv và runs/report/ | Số liệu gốc, bảng, hình, forgetting và chi phí |
| runs/*/T*.pt và buffer_T*.npz | Checkpoint theo task và mẫu buffer |
| explain_*/predictions.json | Nhãn, xác suất và top 3 đặc trưng của ví dụ |
| validation.json | Kiểm tra độc lập metric, buffer, SHAP và tệp Word |
### 14.4. Checklist trước khi trình bày
- Điền tên nhóm, thành viên, môn học, giảng viên vào tài liệu nộp theo mẫu trường.
- Mở thử Word và slide trên máy sẽ dùng; slide hiện là HTML, không phải PowerPoint.
- Nhớ thứ tự lớp và phân biệt macro-F1 với recall/FAR.
- Nhớ 50.000 mẫu, 3 seed, buffer tổng, background T1 và vai trò validation.
- Nói rõ KD/EWC/BWT chưa triển khai; không tự bổ sung kết quả tưởng tượng.
- Chuẩn bị bản ảnh/demo dự phòng; không cần tải mạng trong buổi bảo vệ.

## 15. Một trang ôn nhanh và những câu không nên nói
### 15.1. Mười điều cần nhớ
1. Bài là IDS ngoại tuyến trên CSV, không phải tường lửa hoặc IPS.
2. Mục tiêu là giữ kiến thức cũ khi thêm lớp, không chỉ học lớp cuối.
3. T1 Benign+Recon → T2 DoS → T3 DDoS → T4 Mirai.
4. Dữ liệu sạch 50.000 mẫu; train/val/test 35.000/7.500/7.500; scaler chỉ train T1.
5. MLP 39–128–64–5; buffer là tổng số mẫu, replay batch tối đa 128.
6. Chọn checkpoint bằng validation; không chọn bằng test.
7. ER-2.000 macro-F1 0,8067; Joint 0,8204; Fine-tuning 0,0868.
8. ER-2.000 FAR Benign 19,69%: chưa sẵn sàng triển khai.
9. SHAP GradientExplainer, nền cố định 100 mẫu train T1; xác suất chưa hiệu chuẩn.
10. Ba seed cùng split; chưa thử mọi thứ tự task, phiên hoặc thiết bị thật.
### 15.2. Sửa cách nói dễ bị hỏi lại
| Không nên nói | Nên nói |
|---|---|
| Joint luôn là cận trên, Fine-tuning luôn là cận dưới | Hai mốc tham chiếu có quyền truy cập dữ liệu khác nhau |
| CL không giữ bất kỳ dữ liệu cũ nào | ER giữ bộ nhớ nhỏ, không truy cập lại toàn bộ kho cũ |
| Test của em mất cân bằng nên bắt buộc dùng macro-F1 | Test đã cân bằng; macro-F1 coi trọng F1 từng lớp và đi cùng recall |
| SHAP chứng minh đặc trưng gây ra tấn công | SHAP mô tả đóng góp vào đầu ra mô hình theo nền đã chọn |
| SHAP thay đổi tức là mô hình quên | Cần đối chiếu recall/dự đoán; SHAP thay đổi là quan sát giải thích |
| Xác suất cao nghĩa là chắc chắn đúng | Đầu ra softmax chưa được hiệu chuẩn |
| Buffer càng lớn càng tốt | Trong thiết lập này 2.000 tốt hơn 5.000 về macro-F1 trung bình |
| Mô hình nhỏ nên đã chạy được trên mọi IoT | Mới đo trên CPU; cần kiểm chứng trên phần cứng đích |
| Em đã dùng KD/EWC/BWT | Những mục đó là hướng mở rộng chưa thực nghiệm |

## 16. Nguồn đối chiếu và phạm vi thông tin
Số liệu, ví dụ, bảng và hình trong tài liệu lấy từ artifact của chính dự án, không lấy điểm benchmark từ bài báo khác. Các nguồn dưới đây dùng đối chiếu khái niệm; cách chia task, metric forgetting theo lớp, lựa chọn background và quyền truy cập validation là giao thức cụ thể của bài.
[1] UNB — CIC IoT Dataset 2023: https://www.unb.ca/cic/datasets/iotdataset-2023.html ; Neto et al., Sensors 2023, 23(13), 5941: https://doi.org/10.3390/s23135941
[2] Masana et al., Class-incremental learning: survey and performance evaluation on image classification: https://arxiv.org/abs/2010.15277
[3] Chaudhry et al., On Tiny Episodic Memories in Continual Learning: https://arxiv.org/abs/1902.10486
[4] SHAP — GradientExplainer: https://shap.readthedocs.io/en/stable/generated/shap.GradientExplainer.html
[5] scikit-learn — f1_score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
[6] Lopez-Paz và Ranzato, Gradient Episodic Memory for Continual Learning: https://arxiv.org/abs/1706.08840
