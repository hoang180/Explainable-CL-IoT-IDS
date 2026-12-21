"""Build a Word report and self-contained HTML slides from actual run outputs.

Uses only the Python standard library. No invented experimental results.
"""
import argparse
import base64
import csv
from datetime import date
import html
import json
from pathlib import Path
import statistics
import struct
import zipfile
from xml.etree import ElementTree as ET

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
ET.register_namespace("w", W)
ET.register_namespace("r", R)


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def average(rows, field):
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
    if not values:
        return "chưa có"
    result = f"{statistics.mean(values):.4f}"
    return result + (f" ± {statistics.stdev(values):.4f}" if len(values) > 1 else " (1 seed)")


class Word:
    def __init__(self):
        self.document = ET.Element(f"{{{W}}}document")
        self.body = ET.SubElement(self.document, f"{{{W}}}body")
        self.images = []

    def text(self, text, heading=False):
        p = ET.SubElement(self.body, f"{{{W}}}p")
        props = ET.SubElement(p, f"{{{W}}}pPr")
        ET.SubElement(props, f"{{{W}}}spacing", {f"{{{W}}}after": "140"})
        if heading:
            ET.SubElement(props, f"{{{W}}}keepNext")
        run = ET.SubElement(p, f"{{{W}}}r")
        rp = ET.SubElement(run, f"{{{W}}}rPr")
        ET.SubElement(rp, f"{{{W}}}rFonts", {f"{{{W}}}ascii": "Arial", f"{{{W}}}hAnsi": "Arial"})
        ET.SubElement(rp, f"{{{W}}}sz", {f"{{{W}}}val": "28" if heading else "22"})
        if heading:
            ET.SubElement(rp, f"{{{W}}}b")
        ET.SubElement(run, f"{{{W}}}t").text = str(text)

    def table(self, rows):
        table = ET.SubElement(self.body, f"{{{W}}}tbl")
        props = ET.SubElement(table, f"{{{W}}}tblPr")
        borders = ET.SubElement(props, f"{{{W}}}tblBorders")
        for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
            ET.SubElement(borders, f"{{{W}}}{edge}", {f"{{{W}}}val": "single", f"{{{W}}}sz": "4", f"{{{W}}}color": "BBBBBB"})
        for row in rows:
            tr = ET.SubElement(table, f"{{{W}}}tr")
            for cell in row:
                tc = ET.SubElement(tr, f"{{{W}}}tc")
                p = ET.SubElement(tc, f"{{{W}}}p")
                r = ET.SubElement(p, f"{{{W}}}r")
                ET.SubElement(r, f"{{{W}}}t").text = str(cell)
        self.text("")

    def image(self, path, caption):
        content = Path(path).read_bytes()
        width, height = struct.unpack(">II", content[16:24])
        cx = 5486400
        cy = min(6400800, int(cx * height / width))
        cx = int(cy * width / height)
        number = len(self.images)+1
        self.images.append(content)
        drawing = f'''<w:p xmlns:w="{W}" xmlns:r="{R}" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{number}" name="Figure {number}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{number}" name="figure{number}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="rId{number}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'''
        self.body.append(ET.fromstring(drawing))
        self.text(caption)

    def save(self, path):
        sect = ET.SubElement(self.body, f"{{{W}}}sectPr")
        ET.SubElement(sect, f"{{{W}}}pgSz", {f"{{{W}}}w": "11906", f"{{{W}}}h": "16838"})
        ET.SubElement(sect, f"{{{W}}}pgMar", {f"{{{W}}}top": "1134", f"{{{W}}}bottom": "1134", f"{{{W}}}left": "1134", f"{{{W}}}right": "1134"})
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
            z.writestr("_rels/.rels", f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{R}/officeDocument" Target="word/document.xml"/></Relationships>')
            z.writestr("word/document.xml", ET.tostring(self.document, encoding="utf-8", xml_declaration=True))
            relations = ''.join(f'<Relationship Id="rId{i}" Type="{R}/image" Target="media/figure{i}.png"/>' for i in range(1, len(self.images)+1))
            z.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{relations}</Relationships>')
            for i, content in enumerate(self.images, 1):
                z.writestr(f"word/media/figure{i}.png", content)


def slides_save(path, sections, images):
    content = []
    for title, paragraphs in sections:
        content.append('<section><h1>'+html.escape(title)+'</h1>'+''.join('<p>'+html.escape(text)+'</p>' for text in paragraphs)+'</section>')
    for image in images:
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        content.append(f'<section><h2>{html.escape(image.stem)}</h2><img alt="{html.escape(image.stem)}" src="data:image/png;base64,{data}"></section>')
    template = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Explainable Continual Learning IoT IDS</title><style>body{margin:0;background:#101c31;color:#eef3ff;font:25px Arial,sans-serif}section{box-sizing:border-box;min-height:100vh;padding:5vh 7vw;display:none}section.active{display:block}h1{font-size:44px;color:#74dfcf}p{line-height:1.6;max-width:1100px}img{display:block;max-width:95%;max-height:75vh;background:white}nav{position:fixed;bottom:10px;right:20px;font-size:16px}button{font:inherit;padding:8px 20px;cursor:pointer}@media print{section{display:block;min-height:0;height:100vh;break-after:page}nav{display:none}body{background:white;color:black}h1{color:#174f68}}</style>BODY<nav><button onclick="go(-1)">←</button> <span id="count"></span> <button onclick="go(1)">→</button></nav><script>let i=0;const s=[...document.querySelectorAll('section')];function go(n){i=Math.max(0,Math.min(s.length-1,i+n));s.forEach((x,j)=>x.classList.toggle('active',j===i));document.getElementById('count').textContent=(i+1)+' / '+s.length}document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();go(1)}if(['ArrowLeft','PageUp'].includes(e.key))go(-1)});go(0)</script></html>'''
    path.write_text(template.replace("BODY", ''.join(content)), encoding="utf-8")


def build(project, out, runs=None, processed=None, audit=None, overwrite=False):
    out.mkdir(parents=True, exist_ok=overwrite)
    raw_audit = json_read(audit) if audit and Path(audit).exists() else None
    metadata = json_read(Path(processed)/"metadata.json") if processed else None
    records = []
    if runs:
        with (Path(runs)/"metrics.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        if not records:
            raise ValueError("No experimental records")
    synthetic = bool(metadata and metadata["synthetic"]) or any(r.get("synthetic", "").lower() == "true" for r in records)
    status = "KẾT QUẢ DỮ LIỆU GIẢ — CHỈ KIỂM TRA PIPELINE" if synthetic else "BÁO CÁO THỰC NGHIỆM" if records else "BẢN PHƯƠNG PHÁP VÀ DỮ LIỆU — CHƯA CÓ KẾT QUẢ HUẤN LUYỆN"
    sections = [
        ("Explainable Continual Learning for Adaptive IoT Intrusion Detection", [status, f"Ngày xuất: {date.today().isoformat()}", "Học liên tục có khả năng giải thích cho phát hiện xâm nhập thích ứng trong mạng IoT biến đổi."]),
        ("1. Mục tiêu và câu hỏi nghiên cứu", ["Xây dựng mô phỏng IDS ngoại tuyến học thêm các nhóm tấn công qua T1–T4, đánh giá quên lớp cũ và giải thích dự đoán.", "So sánh Fine-tuning với Experience Replay; kiểm tra ảnh hưởng tổng dung lượng buffer 500/2.000/5.000 mẫu. Joint training là mốc offline truy cập toàn bộ train."]),
        ("2. Dữ liệu và nhãn", ["Dữ liệu do người dùng cung cấp dưới dạng CSV CIC-IoT2023. Đã giữ 299 CSV thuộc Benign, Recon, DoS, DDoS và Mirai; bản CSV này có 39 đặc trưng, nhãn được ánh xạ tường minh từ thư mục gốc.", "Đã loại 10 CSV ngoài phạm vi và lưu manifest SHA-256 khi giải nén. Giữ nguyên CSV gốc; tên thư mục không là đặc trưng đầu vào."]),
        ("3. Tiền xử lý và chống rò rỉ", ["Chia train/validation/test cố định 70/15/15, phân tầng theo lớp, sau khử trùng đặc trưng số. Median, lựa chọn cột còn dữ liệu và StandardScaler chỉ học từ train T1 rồi đóng băng.", "Chia theo dòng không bảo đảm độc lập theo phiên/thiết bị; các mẫu tương quan vẫn có thể xuất hiện ở nhiều tập. Báo cáo giới hạn này khi diễn giải kết quả."]),
        ("4. Kịch bản và mô hình", ["T1: Benign + Recon. T2: DoS. T3: DDoS. T4: Mirai. Đánh giá giữa tất cả lớp đã gặp, không nhận task-ID.", "MLP 2 lớp ẩn 128 và 64 nút, ReLU, đầu ra cố định 5 lớp; che lớp chưa xuất hiện ở loss và dự đoán. Thứ tự task là mô phỏng, không phải tiến hóa thực tế của tấn công."]),
        ("5. Huấn luyện và replay", ["Fine-tuning chỉ học dữ liệu mới. ER ghép minibatch tối đa 128 mẫu mới với tối đa 128 mẫu từ buffer task trước. T1 chưa replay.", "Buffer có giới hạn tổng và quota gần đều. Sau task, giảm quota lớp cũ chỉ bằng lấy mẫu từ buffer đang lưu; thêm mẫu train lớp mới. Không đọc lại kho lớp cũ để nạp bù.", "Giữ cùng backbone, khởi tạo theo seed, optimizer, learning rate và ngân sách epoch. Chọn checkpoint bằng macro-F1 validation các lớp đã gặp; hòa điểm lấy epoch sớm nhất. Test chỉ báo cáo."]),
        ("6. Chỉ số và chi phí", ["Macro-F1 sau mỗi task; recall từng lớp, recall Benign và tỷ lệ cảnh báo nhầm trên Benign = 1 − recall Benign. Confusion matrix cuối và độ nhạy theo buffer.", "Forgetting là trung bình trên Benign/Recon/DoS/DDoS của recall tốt nhất ở mốc trước T4 trừ recall tại T4. Giá trị âm có nghĩa recall cuối cải thiện.", "Ghi thời gian train, số cập nhật và mẫu đã xử lý; đo suy luận theo batch sau warm-up. Báo cáo mean ± std qua seed; không thay std bằng 0 khi chỉ chạy một seed."]),
        ("7. SHAP và giới hạn", ["GradientExplainer dùng expected gradients để xấp xỉ SHAP trên xác suất đầu ra chưa hiệu chuẩn. Background cố định tối đa 100 mẫu train T1 gồm Benign và Recon, dùng xuyên suốt task/phương pháp.", "Giải thích lớp mới vẫn lấy Benign/Recon làm nền. Khi so sánh checkpoint, giữ cùng mẫu, lớp đầu ra, background và tham số. Thay đổi SHAP không tự chứng minh forgetting hoặc nguyên nhân thực tế; cần đối chiếu recall/F1."]),
    ]
    if synthetic:
        sections[2] = ("2. Dữ liệu và nhãn", ["Dữ liệu giả được sinh để kiểm tra pipeline; không phải dữ liệu CIC-IoT2023 và không được dùng kết luận về hiệu quả IDS trên dữ liệu thật.",
                                            f"Số đặc trưng: {len(metadata['features']) if metadata else 'xem metadata'}. Lịch 5 lớp giả mô phỏng giao thức thí nghiệm."])
    if raw_audit:
        sections[2][1].append("Tổng mẫu thô trong 5 nhóm: "+f"{sum(raw_audit['selected_class_counts'].values()):,}"+"; số này chưa khử trùng hoặc lấy mẫu.")
    curation_path = project/"data/ready/curation.json"
    sampling_path = project/"data/candidates/sampling.json"
    if curation_path.exists() and not synthetic:
        curation = json_read(curation_path)
        sections[2][1].append(f"Đã kiểm tra {curation['input_candidates']:,} ứng viên: loại {curation['conflicting_vectors']:,} vector có nhãn mâu thuẫn trong pool ({len(curation['conflict_row_indices']):,} dòng); chọn {sum(curation['selected_counts'].values()):,} mẫu, 10.000 mỗi lớp. Nhật ký: data/ready/curation.json.")
        sections[3][1].append("Pool được lấy bằng bottom-k theo băm chuỗi bản ghi có seed, sau đó khử trùng dạng số và loại nhãn mâu thuẫn trong pool. Đây không phải kiểm kê toàn bộ vector số duy nhất của nguồn; tập cân bằng không đại diện tần suất tấn công tự nhiên.")
    if sampling_path.exists() and not synthetic:
        sampling = json_read(sampling_path)
        sections[2][1].append(f"Quét 299 CSV, loại {len(sampling['malformed_rows_excluded'])} dòng sai số cột. Lưu seed, mã băm, thống kê từng nguồn và provenance hai bước để truy về file/dòng gốc. CSV gốc không bị sửa.")
    if metadata:
        sections[3][1].append("Số mẫu sau lấy mẫu/khử trùng: "+str(sum(metadata["sampled_counts"].values()))+". Mã dữ liệu SHA-256: "+metadata["dataset_id"])
    groups = {}
    for row in records:
        if int(row["task"]) == 4:
            groups.setdefault((row["method"], row["buffer"]), []).append(row)
    result_lines = [f"{method}, buffer={buffer}: macro-F1 {average(rows, 'macro_f1')}; FAR {average(rows, 'benign_false_alarm_rate')}" for (method, buffer), rows in sorted(groups.items())]
    if groups and not synthetic:
        ft = groups.get(("finetune", "0"), [])
        er_groups = [(key, rows) for key,rows in groups.items() if key[0] == "er"]
        if ft and er_groups:
            ft_mean = statistics.mean(float(r["macro_f1"]) for r in ft)
            best_key, best_rows = max(er_groups, key=lambda pair:statistics.mean(float(r["macro_f1"]) for r in pair[1]))
            er_mean = statistics.mean(float(r["macro_f1"]) for r in best_rows)
            result_lines.append(f"Trong cấu hình và split cố định này, ER buffer {best_key[1]} có macro-F1 trung bình cao nhất trong các mức buffer đã thử, chênh {er_mean-ft_mean:.4f} so với Fine-tuning. Đây là so sánh mô tả trên test, không phải chọn lại siêu tham số rồi công bố test độc lập.")
            result_lines.append("Không kết luận buffer lớn hơn luôn tốt hơn, hay hiệu quả sẽ giữ nguyên với thứ tự task, thiết bị hoặc phân bố khác. Ba seed thay đổi khởi tạo và replay, còn split dữ liệu được giữ cố định; std không đo biến thiên giữa các lần chia dữ liệu.")
        result_lines.append("Xem recall từng lớp và confusion matrix để phân biệt quên lớp cũ với nhầm giữa các loại tấn công. Joint có lợi thế truy cập toàn bộ train; không phải một phương pháp học liên tục có cùng giới hạn dữ liệu.")
        representative = groups.get(("er", "2000"), [])
        if representative:
            far = statistics.mean(float(r["benign_false_alarm_rate"]) for r in representative)
            result_lines.append(f"ER buffer 2.000 còn cảnh báo nhầm trung bình {100*far:.2f}% mẫu Benign trên test; đây là giới hạn đáng kể, chưa đủ để khẳng định mô hình sẵn sàng triển khai thực tế.")
    sections.append(("8. Kết quả thực nghiệm", result_lines or ["Chưa chạy được huấn luyện vì thư viện khoa học chưa được cài trong môi trường hiện tại. Chưa có điểm F1, recall, SHAP hay kết luận ER cải thiện. Cần hoàn tất Setup, Smoke và thí nghiệm thật trước khi nộp báo cáo kết quả."]))
    if runs:
        config = json_read(Path(runs)/"config.json")
        env = json_read(Path(runs)/"environment.json")
        sections.append(("9. Cấu hình thực tế và tái lập", [f"Seed: {config['seeds']}; buffer: {config['buffers']}; epochs tối đa: {config['epochs']}; patience: {config['patience']}; lr: {config['lr']}.", f"Python {env['python']}; thiết bị {env['device']}; nền tảng: {env['platform']}.", "Mã nguồn, cấu hình, checkpoint và split/background IDs phải được lưu cùng kết quả; xem README để chạy lại."]))
        explanations = sorted(Path(runs).parent.glob("explain_*/explanation_metadata.json"))
        timing = []
        for path in explanations:
            ex = json_read(path)
            timing.append(f"{path.parent.name}: {ex['samples']} mẫu, {ex['nsamples']} nsamples, CPU, {ex['seconds']:.3f} giây; background {len(ex['background_ids'])} mẫu train T1.")
        if timing:
            sections.append(("10. Demo và thời gian giải thích", timing+["Các ví dụ và hình là minh họa trên một tập test nhỏ, không là kiểm định toàn bộ giải thích. Bộ T4 ER minh họa đủ các nhóm quan sát được; các nhóm lỗi không được tạo giả.", "So sánh T1/T4 trong explain_compare_T1 và explain_compare_T4 dùng cùng mẫu lớp cũ, cùng đầu ra Benign, background và nsamples. Dùng recall/F1 để kết luận về forgetting."]))
    sections.append(("Tài liệu tham khảo", ["UNB CIC-IoT2023: https://www.unb.ca/cic/datasets/iotdataset-2023.html", "Neto et al., Sensors 2023, 23(13), 5941. https://doi.org/10.3390/s23135941", "SHAP GradientExplainer: https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html", "Masana et al.: https://arxiv.org/abs/2010.15277"]))
    word = Word()
    for title, paragraphs in sections:
        word.text(title, heading=True)
        for paragraph in paragraphs:
            word.text(paragraph)
        if title.startswith("2.") and raw_audit:
            word.table([["Lớp", "Số mẫu thô"]]+[[c, str(n)] for c, n in raw_audit["selected_class_counts"].items()])
        if title.startswith("8.") and groups:
            word.table([["Phương pháp", "Buffer", "Macro-F1", "FAR"]]+[[m,b,average(rows,"macro_f1"),average(rows,"benign_false_alarm_rate")] for (m,b),rows in sorted(groups.items())])
            word.text("Recall từng lớp tại T4 (mean ± std qua seed)")
            classes = ["Benign", "Recon", "DoS", "DDoS", "Mirai"]
            word.table([["Phương pháp", "Buffer", *classes]]+[[m,b,*[average(rows,"recall_"+name) for name in classes]] for (m,b),rows in sorted(groups.items())])
    images = []
    slide_images = []
    if runs:
        figure_dir = Path(runs)/"report"
        cfg = json_read(Path(runs)/"config.json")
        seed, capacity = cfg["seeds"][0], cfg["buffers"][len(cfg["buffers"])//2]
        names = ["macro_f1_by_task.png", "recall_Benign_by_task.png", "benign_false_alarm_rate_by_task.png",
                 "buffer_sensitivity.png", "recall_heatmap_finetune_b0.png", f"recall_heatmap_er_b{capacity}.png",
                 f"confusion_finetune_b0_s{seed}.png", f"confusion_er_b{capacity}_s{seed}.png", f"confusion_joint_b0_s{seed}.png",
                 "shap_same_samples_T1_T4.png"]
        images = [figure_dir/name for name in names if (figure_dir/name).exists()]
        representative_dir = Path(runs).parent/f"explain_er_b{capacity}_s{seed}"
        images += sorted(representative_dir.glob("*.png"))
        ft_dir = Path(runs).parent/f"explain_finetune_b0_s{seed}"
        images += sorted(ft_dir.glob("example_*.png"))[:1]
        slide_images = [image for image in images if image.name not in ["recall_Benign_by_task.png", f"confusion_finetune_b0_s{seed}.png", f"confusion_joint_b0_s{seed}.png"]]
    if images:
        word.text("Phụ lục hình thực nghiệm", heading=True)
        for image in images:
            word.image(image, image.stem)
    word.save(out/"Bao_cao_Explainable_CL_IDS_IoT.docx")
    slides_save(out/"Slide_Explainable_CL_IDS_IoT.html", sections, slide_images)
    (out/"bao_cao.md").write_text('\n\n'.join('# '+title+'\n\n'+'\n\n'.join(paragraphs) for title, paragraphs in sections), encoding="utf-8")
    (out/"README.txt").write_text(status+"\nDOCX: bao cao Word. HTML: slide doc lap; mo bang trinh duyet, phim mui ten de chuyen, Ctrl+P de xuat PDF.\n", encoding="utf-8")
    print(f"Documents generated: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--runs")
    p.add_argument("--processed")
    p.add_argument("--audit", default="data/raw_audit.json")
    p.add_argument("--overwrite", action="store_true", help="Regenerate the four document outputs in an existing directory")
    args = p.parse_args()
    if bool(args.runs) != bool(args.processed):
        p.error("--runs and --processed must be supplied together")
    build(Path(__file__).resolve().parents[1], Path(args.out), args.runs, args.processed, args.audit, args.overwrite)


if __name__ == "__main__":
    main()
