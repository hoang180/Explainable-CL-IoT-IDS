# Explainable Continual Learning for IoT IDS

## Chạy toàn bộ bằng Terminal trong PyCharm

Mở thư mục `explainablelot` bằng PyCharm, mở tab **Terminal**, rồi chạy:

```powershell
.\CAI_DAT_TU_DONG.cmd
```

Nếu terminal đang ở `C:\IoT`, chuyển vào thư mục dự án trước:

```powershell
cd C:\IoT\explainablelot
.\CAI_DAT_TU_DONG.cmd
```

Lệnh này mặc định chạy toàn bộ: tìm/cài Python 3.12 hoặc 3.13 (cài tự động
cần winget), tạo `.venv`, cài thư viện, tải CSV CICIoT2023 nếu chưa có,
kiểm tra và giải nén dữ liệu, lấy mẫu và làm sạch, chạy smoke test,
huấn luyện thực nghiệm, chạy SHAP, xuất báo cáo Word và slide HTML.
Giữ terminal mở trong suốt quá trình; cần Internet và khoảng 15 GB trống.
Kết quả lần chạy mới nằm trong `artifacts/real_*/`; báo cáo và slide ở
thư mục `deliverables/` của lần chạy đó.

Khi CIC yêu cầu đăng ký, chương trình hỏi thông tin thật của người tải
(họ tên, email, đơn vị, chức danh, quốc gia), mở trình duyệt để tự điền
và gửi form rồi tìm link CSV.zip. Nếu gặp CAPTCHA, máy chủ lỗi hoặc form
thay đổi, bạn cần thao tác trong trình duyệt. Luồng đăng ký và tải tự động
chưa được xác minh trên máy chủ CIC thực tế; không đảm bảo vượt qua lỗi
máy chủ. Dữ liệu gốc đã có được kiểm tra bằng SHA-256 trước khi bỏ qua tải.

Nếu muốn cấu hình sẵn thông tin, sao chép `download_profile.example.json`
thành `download_profile.local.json` và điền các trường. Không chia sẻ file
`.local.json` chứa thông tin cá nhân. Nếu không tạo file này, chương trình
hỏi thông tin khi chạy và không lưu chúng vào file.

Các tùy chọn:

```powershell
# Chỉ cài thư viện và chuẩn bị dữ liệu, chưa huấn luyện:
.\CAI_DAT_TU_DONG.cmd -SetupOnly

# Chạy toàn bộ với link trực tiếp tới CSV.zip do bạn cung cấp:
.\CAI_DAT_TU_DONG.cmd -DataUrl "LINK_TRUC_TIEP_CSV_ZIP"

# Gọi trực tiếp file setup bằng PowerShell:
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_auto.ps1
```

Nếu đã tải CSV.zip bằng trình duyệt, đặt file vào `data/downloads/CSV.zip`
rồi chạy lại lệnh. Hướng dẫn chi tiết: [HUONG_DAN_CAI_TU_DONG.md](HUONG_DAN_CAI_TU_DONG.md).

Triển khai kế hoạch trong `ke_hoach_de_tai/Ke_hoach_Explainable_CL_IDS_IoT.docx`: MLP 128–64, Fine-tuning, Experience Replay (ER), Joint training và SHAP expected gradients. Mô phỏng ngoại tuyến, chưa giám sát mạng trực tiếp.

## Trạng thái hiện tại

- Đã chạy thành công toàn bộ pipeline: kiểm tra, dữ liệu giả, thí nghiệm thật 3 seed, biểu đồ, SHAP, báo cáo Word và slide HTML.
- Đã nhập 299 CSV của 5 nhóm cần dùng (39 đặc trưng) và README_CSV.pdf vào `data/raw/`. Đã kiểm tra SHA-256 toàn bộ file, loại 10 CSV ngoài phạm vi và xóa ZIP gốc theo yêu cầu. Nhật ký: `data/archive_import.json`.
- Người dùng đã cài đủ thư viện; phiên bản thực tế lưu ở `requirements.installed.txt`. **18 kiểm tra đều đạt**, không còn bài kiểm tra bị bỏ qua.
- Lần chạy thật: `artifacts/real_20261114_170843_824653/`. Kết quả và tài liệu ở `runs/report/` và `deliverables/`; đường dẫn được lưu tại `artifacts/latest_real.json`.
- Macro-F1 cuối (mean ± std, 3 seed): Fine-tuning 0,0868 ± 0,0345; ER-500 0,7883 ± 0,0108; ER-2000 0,8067 ± 0,0019; ER-5000 0,8000 ± 0,0028; Joint 0,8204 ± 0,0027. ER-2000 còn FAR Benign 19,69%; đây là mô phỏng với split cố định, chưa phải hệ thống sẵn sàng triển khai.

## 1. Chuẩn bị dữ liệu thật

Nguồn chính thức: https://www.unb.ca/cic/datasets/iotdataset-2023.html → Download the dataset → CSV. Trang tải có thể yêu cầu thông tin người tải. Không cần PCAP. Giải nén CSV vào `data/raw/` hoặc dùng đường dẫn thư mục khác; không cần đổi nhãn hay chuẩn hóa trước.

Không mặc định một file CSV chứa đủ 5 lớp. Tập CSV được chọn phải có Benign, Recon, DoS, DDoS và Mirai. Kiểm tra nhãn gốc bằng công cụ không cần thư viện ngoài:

```powershell
cd C:\IoT\explainablelot
.\.venv\Scripts\python.exe scripts\inspect_csv.py --raw data\raw --out artifacts\raw_audit.json
```

Bản ZIP người dùng cung cấp chứa CSV 39 đặc trưng **không có cột nhãn**; nhóm nhãn nằm trong thư mục gốc. Với bản này, thêm `--labels-from-folders` vào lệnh `inspect_csv.py` và `src.data prepare`, hoặc chạy `run.ps1 Real -Raw data\raw -LabelsFromFolders`. Các alias `Benign_Final`, `DDoS-PSHACK_FLOOD`, `DDoS-RSTFINFLOOD` được ánh xạ tường minh; thư mục lạ làm chương trình dừng. Nội dung CSV gốc được giữ nguyên, không thêm tên thư mục vào đặc trưng mô hình.

Nhãn được ánh xạ tường minh trong `src/protocol.py`: 34 nhãn gốc gồm 33 kiểu tấn công và BenignTraffic; 9 nhãn thuộc nhóm ngoài phạm vi được loại, có thống kê. `VulnerabilityScan` thuộc Recon. Nhãn lạ khiến xử lý dừng; không đoán theo tiền tố. Nếu nguồn đổi tên nhãn, tạo JSON ánh xạ và truyền `src.data prepare --mapping mapping.json` sau khi xác minh. Giá trị là tên một trong 5 lớp hoặc `null` để loại.

## Hoàn tất đề tài với dữ liệu đã nhận

Đã kiểm kê 46.252.349 dòng thô trong 299 CSV, loại 3 dòng thiếu cột. Đã chuẩn bị xong `data/ready/clean.csv`: 50.000 vector số duy nhất, 10.000 mỗi lớp, giữ 25 nhãn gốc. Đã loại 733 vector nhãn mâu thuẫn trong pool ứng viên trước khi chia tập. Các công cụ dùng thư viện chuẩn cho phép chuẩn bị dữ liệu dù chưa cài PyTorch:

```powershell
.\.venv\Scripts\python.exe scripts\sample_raw.py --raw data\raw --out data\candidates --per-class 20000
.\.venv\Scripts\python.exe scripts\curate_candidates.py --source data\candidates\sample.csv --out data\ready --per-class 10000
```

Hai bước trên đã chạy thành công; không cần chạy lại với các thư mục hiện có. Xem `sampling.json` và `curation.json` để xác minh. Dữ liệu gốc vẫn giữ nguyên.

Lấy mẫu hai bước: quét toàn bộ CSV, giữ bottom-k theo mã băm có seed trên chuỗi bản ghi riêng biệt cho từng lớp (pool tối đa 20.000/lớp); sau đó kiểm tra dạng số, khử trùng số, loại toàn bộ vector có nhãn lớp mâu thuẫn trong pool, chọn tối đa 10.000/lớp. Đây là lấy mẫu và kiểm tra mâu thuẫn **trên pool ứng viên**, không phải kiểm kê toàn bộ vector duy nhất của 46 triệu dòng. Không tuyên bố mẫu phân bố đều trên tập vector số duy nhất toàn bộ nguồn. Lưu provenance hai bước để truy về file và dòng gốc. Tập cân bằng là benchmark có kiểm soát, không đại diện tần suất tấn công tự nhiên.

Sau khi Setup thành công và có `data/ready/clean.csv`:

```powershell
.\run.ps1 Finish
```

Lệnh chạy smoke trước, rồi thí nghiệm chính 3 seed với 3 buffer trên dữ liệu thật đã làm sạch; xuất bảng, hình, SHAP, Word và slide HTML. Lần chạy này đã hoàn tất; không cần chạy lại để xem kết quả. Xem đường dẫn ở `artifacts/latest_real.json`. Slide HTML mở bằng trình duyệt, dùng phím mũi tên để chuyển và Ctrl+P để xuất PDF.

Dùng bản thực nghiệm mới trong `artifacts/real_20261114_170843_824653/deliverables/` hoặc bản LaTeX trong `report/overleaf/` để đọc kết quả và thuyết trình.

## 2. Cài môi trường

Python 3.12 hoặc 3.13; khuyến nghị CPU cho lần thử đầu. Mở PowerShell tại thư mục dự án:

```powershell
.\run.ps1 Setup
.\run.ps1 Check
```

Nếu không tự tìm thấy Python: ` .\run.ps1 Setup -Python 'C:\duong-dan\python.exe' `. Nếu PowerShell chặn script, gọi `powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 Setup` trong phiên này.

`Setup` chỉ cài vào `.venv` và ghi phiên bản thực tế vào `requirements.installed.txt` sau khi thành công. `requirements.txt` là khoảng tương thích đề xuất; chỉ coi tổ hợp thư viện đã được kiểm chứng khi chạy Smoke thành công. Muốn cài offline, chuẩn bị các wheel tương thích Windows và phiên bản Python trên máy có mạng, sau đó chạy:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-index --find-links C:\wheelhouse -r requirements.txt
```

## 3. Kiểm tra toàn bộ luồng bằng dữ liệu giả

```powershell
.\run.ps1 Smoke
```

Lệnh chạy kiểm tra, sinh CSV giả 5 lớp, tiền xử lý, huấn luyện 3 phương pháp, xuất bảng/hình và SHAP cho Fine-tuning/ER. Mỗi lần tạo một thư mục mới `artifacts/smoke_<thoi-gian>/`. Dữ liệu giả có dấu nhận diện tự động, hình có nhãn SYNTHETIC. **Không dùng số liệu này trong kết luận về CIC-IoT2023.**

## 4. Chạy dữ liệu thật

```powershell
.\run.ps1 Real -Raw C:\IoT\explainablelot\data\raw -PerClass 10000
```

Mặc định lấy tối đa 10.000 mẫu duy nhất mỗi lớp (tổng tối đa 50.000), chạy 3 seed và buffer tổng 500/2.000/5.000 mẫu. Việc đọc dữ liệu gốc vẫn đi qua toàn bộ các CSV để lấy mẫu có kiểm soát, nên cần thời gian và dung lượng đĩa cho SQLite khử trùng. Chạy trên một tập CSV nhỏ có đủ lớp trước.

Chạy thử 1 seed/3 epoch trên dữ liệu thật bằng các lệnh riêng sau; dùng `configs/default.json` cho thí nghiệm chính:

```powershell
.\.venv\Scripts\python.exe -m src.data prepare --raw data\raw --out artifacts\pilot_data --per-class 1000
.\.venv\Scripts\python.exe -m src.train --data artifacts\pilot_data --out artifacts\pilot_runs --config configs\smoke.json
.\.venv\Scripts\python.exe -m src.report --runs artifacts\pilot_runs
.\.venv\Scripts\python.exe -m src.explain --data artifacts\pilot_data --checkpoint artifacts\pilot_runs\er_b50_s42\T4.pt --out artifacts\pilot_shap --samples 50
```

Các thư mục đích của prepare/train/explain phải chưa tồn tại để tránh ghi đè kết quả. Nếu chạy lỗi giữa chừng, dùng tên thư mục mới; chưa hỗ trợ tiếp tục một run dang dở. Tên buffer/seed trong đường dẫn checkpoint phụ thuộc config đã chọn.

## Quy tắc thí nghiệm

1. Ánh xạ nhãn → khử trùng toàn cục theo SHA-256 đặc trưng số trước khi chia tập → lấy mẫu có giới hạn theo lớp. Đặc trưng giống hệt nhưng nhãn khác làm chương trình dừng để kiểm tra. NaN/inf được xử lý thành thiếu; metadata dạng chuỗi phải bỏ rõ bằng `--drop`.
2. Train/validation/test cố định 70/15/15, phân tầng theo lớp. Chia ngẫu nhiên theo dòng sau khử trùng **vẫn có nguy cơ mẫu tương quan giữa các tập**. Chưa triển khai chia theo session/thiết bị vì chưa có định danh được xác minh; không tuyên bố độc lập theo phiên.
3. Chọn cột còn dữ liệu, median và StandardScaler chỉ fit train T1 rồi đóng băng. Background SHAP chỉ lấy train T1. Chỉ mục chia tập, nhãn, scaler và mã nhận diện dữ liệu được lưu.
4. T1: Benign+Recon; T2: DoS; T3: DDoS; T4: Mirai. MLP có 5 đầu ra; chỉ xét các lớp đã gặp ở loss và dự đoán. Không cung cấp task-ID khi dự đoán. Thứ tự này là mô phỏng.
5. Fine-tuning dùng minibatch tối đa 128 mẫu mới; ER ghép tối đa 128 mẫu replay từ buffer của task trước, một lần cập nhật trên loss trung bình. Batch cuối có thể ít hơn 128 mẫu mới. T1 không replay. Buffer cập nhật sau khi nạp checkpoint tốt nhất; lớp cũ chỉ lấy từ buffer cũ, không đọc lại kho train cũ. Quota gần đều; nếu thiếu mẫu, không nạp bù từ kho cũ.
6. Backbone, seed khởi tạo, optimizer, learning rate, ngân sách epoch và quy tắc early stopping giống nhau. Adam được giữ qua task; khi nạp checkpoint tốt nhất cũng nạp lại trạng thái optimizer tương ứng. Chọn checkpoint bằng macro-F1 trên validation các lớp đã gặp; hòa điểm lấy epoch sớm nhất. Validation cũ chỉ đánh giá, không gradient/replay. Test không chọn checkpoint hoặc điều chỉnh cấu hình. Thời gian/số lượt cập nhật thực tế được lưu vì ER tốn thêm replay.
7. Joint học train cả 5 lớp, chọn bằng validation 5 lớp và chỉ đánh giá cuối. Là mốc offline có lợi thế dữ liệu, không bảo đảm điểm cao nhất.
8. Ghi macro-F1, recall từng lớp, recall Benign, tỷ lệ cảnh báo nhầm = 1 − recall Benign, confusion matrix, thời gian train, throughput suy luận và forgetting theo recall lớp cũ. Không tính Mirai trong forgetting vì chỉ xuất hiện ở T4. Không chặn forgetting âm nếu recall cuối tốt hơn trước.
9. Báo cáo mean/std/count qua seed; 1 seed để trống std. Thời gian suy luận là thời gian trung bình mỗi mẫu khi chạy batch 128, có warm-up và 5 lượt đo; không gọi là độ trễ một yêu cầu độc lập. SHAP đo riêng trên CPU.

## SHAP và demo

GradientExplainer giải thích **xác suất đầu ra chưa hiệu chuẩn**. Dùng một background cố định tối đa 100 mẫu (50 Benign + 50 Recon) từ train T1 cho tất cả checkpoint/phương pháp. Không cập nhật theo task. Đây là expected gradients xấp xỉ SHAP, không chứng minh nguyên nhân tấn công.

Ảnh/tệp kết quả ghi background Benign/Recon T1; khi giải thích lớp mới, nền vẫn là hai lớp này. Thay đổi SHAP không tự chứng minh forgetting; đối chiếu recall/F1. Demo tự chọn tối đa 5 ví dụ từ các nhóm quan sát được: Benign đúng, tấn công đúng, cảnh báo nhầm, bỏ sót, nhầm giữa các tấn công. Nếu không có một nhóm trong tập giải thích thì không tạo ví dụ giả.

So sánh T1 và T4 cần giữ cùng mẫu, **cùng lớp đầu ra**, background, tham số và seed SHAP. Có thể lấy `sample_ids.json` của lần giải thích T1 và chạy lại ở T4:

```powershell
.\.venv\Scripts\python.exe -m src.explain --data artifacts\pilot_data --checkpoint artifacts\pilot_runs\er_b50_s42\T1.pt --out artifacts\shap_t1 --target Benign --samples 20
.\.venv\Scripts\python.exe -m src.explain --data artifacts\pilot_data --checkpoint artifacts\pilot_runs\er_b50_s42\T4.pt --out artifacts\shap_t4_same --target Benign --ids artifacts\shap_t1\sample_ids.json
```

Demo CSV mới (cùng tên cột đặc trưng gốc, nhãn là tùy chọn):

```powershell
.\.venv\Scripts\python.exe -m src.explain --data artifacts\pilot_data --checkpoint artifacts\pilot_runs\er_b50_s42\T4.pt --csv du_lieu_demo.csv --out artifacts\csv_demo --samples 5
```

Chỉ nạp checkpoint/pipeline do dự án tạo và bạn tin cậy, vì pipeline joblib là định dạng pickle.

## Thực nghiệm bổ sung trên hai cách chia tập

Đã chạy 24 lượt trên seed chia 2027 và 2028, sử dụng dữ liệu đã lưu và fit lại bộ chuẩn hóa trên train T1 của mỗi lần chia. Kết quả, cách chạy lại và phân tích đánh đổi khi điều chỉnh cảnh báo nằm trong [phần bổ sung thực nghiệm](report/Bo_sung_thuc_nghiem.md).

## Tệp kết quả

| Vị trí | Nội dung |
|---|---|
| `processed/metadata.json` | Thống kê nhãn, nguồn CSV, giới hạn chia tập, feature, background IDs |
| `processed/dataset.npz`, `pipeline.joblib` | Mảng dữ liệu, chỉ mục cố định, median/scaler T1 |
| `processed/split_manifest.csv`, `label_mapping.json` | Cách chia và ánh xạ nhãn tái lập |
| `runs/config.json`, `environment.json` | Cấu hình và phiên bản máy/thư viện thực tế |
| `runs/<method>_b<capacity>_s<seed>/T*.pt` | Checkpoint đã chọn bằng validation |
| `runs/.../history_T*.json`, `buffer_T*.npz` | Lịch sử train/validation, chỉ mục buffer |
| `runs/metrics.csv`, `report/` | Số liệu gốc, bảng mean/std, hình recall/F1/FAR/confusion/buffer |
| `explain_*/predictions.json` | Nhãn, xác suất chưa hiệu chuẩn, top 3 đặc trưng và giá trị gốc |
| `explain_*/shap_values.npz`, `explanation_metadata.json` | Đóng góp, background, mẫu, thời gian và giới hạn |

`report/bao_cao_mau.md` là dàn ý để hoàn thiện sau khi có kết quả thật; không điền điểm số phỏng đoán.

## Nguồn

- CIC-IoT2023 chính thức: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- Bài báo dữ liệu: https://doi.org/10.3390/s23135941
- GradientExplainer: https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html
- Class-incremental learning survey: https://arxiv.org/abs/2010.15277
