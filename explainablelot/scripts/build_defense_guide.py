"""Render the Vietnamese study/defense guide with live experimental evidence."""
import csv
from datetime import date
import json
from pathlib import Path
import re
import statistics
import sys
import zipfile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_documents import Word, W, R


class GuideWord(Word):
    def page(self):
        p = ET.SubElement(self.body, f"{{{W}}}p")
        r = ET.SubElement(p, f"{{{W}}}r")
        ET.SubElement(r, f"{{{W}}}br", {f"{{{W}}}type": "page"})

    def heading(self, text, level=1):
        super().text(text, heading=True)
        props = self.body[-1].find(f"{{{W}}}pPr")
        props.insert(0, ET.Element(f"{{{W}}}pStyle", {f"{{{W}}}val": f"Heading{level}"}))
        keep = props.find(f"{{{W}}}keepNext")
        props.remove(keep)
        props.insert(1, keep)
        ET.SubElement(props, f"{{{W}}}outlineLvl", {f"{{{W}}}val": str(level-1)})

    def table(self, rows):
        super().table(rows)
        table = self.body[-2]
        props = table.find(f"{{{W}}}tblPr")
        props.insert(0, ET.Element(f"{{{W}}}tblW", {f"{{{W}}}w": "5000", f"{{{W}}}type": "pct"}))
        for i, row in enumerate(table.findall(f"{{{W}}}tr")):
            rowprops = ET.Element(f"{{{W}}}trPr")
            row.insert(0, rowprops)
            ET.SubElement(rowprops, f"{{{W}}}cantSplit")
            if i == 0:
                ET.SubElement(rowprops, f"{{{W}}}tblHeader")
            for cell in row.findall(f"{{{W}}}tc"):
                cp = ET.Element(f"{{{W}}}tcPr")
                cell.insert(0, cp)
                ET.SubElement(cp, f"{{{W}}}tcW", {f"{{{W}}}w": str(5000//len(rows[0])), f"{{{W}}}type": "pct"})
                if i == 0:
                    ET.SubElement(cp, f"{{{W}}}shd", {f"{{{W}}}fill": "DDEBF7"})
                for run in cell.findall(f".//{{{W}}}r"):
                    rp = ET.Element(f"{{{W}}}rPr")
                    run.insert(0, rp)
                    ET.SubElement(rp, f"{{{W}}}rFonts", {f"{{{W}}}ascii": "Arial", f"{{{W}}}hAnsi": "Arial"})
                    ET.SubElement(rp, f"{{{W}}}sz", {f"{{{W}}}val": "20"})
                    if i == 0:
                        ET.SubElement(rp, f"{{{W}}}b")

    def save(self, path):
        super().save(path)
        with zipfile.ZipFile(path) as z:
            parts = {name:z.read(name) for name in z.namelist()}
        document = ET.fromstring(parts["word/document.xml"])
        section = document.find(f"{{{W}}}body/{{{W}}}sectPr")
        section.insert(0, ET.Element(f"{{{W}}}footerReference", {f"{{{W}}}type": "default", f"{{{R}}}id": "rIdFooter"}))
        parts["word/document.xml"] = ET.tostring(document, encoding="utf-8", xml_declaration=True)
        ns = "http://schemas.openxmlformats.org/package/2006/relationships"
        rels = ET.fromstring(parts["word/_rels/document.xml.rels"])
        ET.SubElement(rels, f"{{{ns}}}Relationship", {"Id": "rIdFooter", "Type": R+"/footer", "Target": "footer1.xml"})
        ET.SubElement(rels, f"{{{ns}}}Relationship", {"Id": "rIdStyles", "Type": R+"/styles", "Target": "styles.xml"})
        parts["word/_rels/document.xml.rels"] = ET.tostring(rels, encoding="utf-8", xml_declaration=True)
        parts["word/footer1.xml"] = f'''<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">Hướng dẫn hiểu và bảo vệ đề tài • Trang </w:t></w:r><w:fldSimple w:instr="PAGE"><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>'''.encode("utf-8")
        parts["word/styles.xml"] = f'''<w:styles xmlns:w="{W}"><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:sz w:val="22"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:outlineLvl w:val="0"/></w:pPr></w:style><w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:outlineLvl w:val="1"/></w:pPr></w:style></w:styles>'''.encode("utf-8")
        ct = "http://schemas.openxmlformats.org/package/2006/content-types"
        types = ET.fromstring(parts["[Content_Types].xml"])
        for name, kind in [("footer1.xml", "footer"), ("styles.xml", "styles")]:
            ET.SubElement(types, f"{{{ct}}}Override", {"PartName":"/word/"+name, "ContentType":f"application/vnd.openxmlformats-officedocument.wordprocessingml.{kind}+xml"})
        parts["[Content_Types].xml"] = ET.tostring(types, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name, content in parts.items():
                z.writestr(name, content)


def table_text(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)


def mean_std(rows, key, digits=4):
    values = [float(row[key]) for row in rows]
    return f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def main():
    latest = json.loads((ROOT/"artifacts/latest_real.json").read_text(encoding="utf-8"))
    run = Path(latest["root"])
    source = ROOT/"report/Noi_dung_huong_dan_thuyet_trinh.md"
    text = source.read_text(encoding="utf-8")
    with (run/"runs/metrics.csv").open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    labels = ["Benign", "Recon", "DoS", "DDoS", "Mirai"]
    keys = [("finetune",0), ("er",500), ("er",2000), ("er",5000), ("joint",0)]
    names = {("finetune",0):"Fine-tuning", ("er",500):"ER-500", ("er",2000):"ER-2.000", ("er",5000):"ER-5.000", ("joint",0):"Joint"}
    groups = {key:[r for r in records if r["method"]==key[0] and int(r["buffer"])==key[1] and int(r["task"])==4] for key in keys}
    results = [["Phương pháp", "Macro-F1 cuối", "FAR Benign", "Số seed"]]
    recalls = [["Phương pháp", *labels]]
    costs = [["Phương pháp", "Tổng train, giây", "Suy luận batch, ms/mẫu"]]
    forgetting = [["Phương pháp", "Forgetting recall lớp cũ"]]
    for key in keys:
        rows = groups[key]
        assert len(rows)==3 and {int(row["seed"]) for row in rows}=={42,43,44}
        results.append([names[key], mean_std(rows,"macro_f1"),mean_std(rows,"benign_false_alarm_rate"),3])
        recalls.append([names[key],*[f"{statistics.mean(float(row['recall_'+name]) for row in rows):.4f}" for name in labels]])
        totals = []
        for seed in [42,43,44]:
            totals.append({"seconds":sum(float(r["train_seconds"]) for r in records if r["method"]==key[0] and int(r["buffer"])==key[1] and int(r["seed"])==seed)})
        costs.append([names[key],mean_std(totals,"seconds",3),mean_std(rows,"inference_ms_per_sample",6)])
        if key[0] != "joint":
            values = []
            for seed in [42,43,44]:
                file = run/f"runs/{key[0]}_b{key[1]}_s{seed}/forgetting.json"
                values.append(json.loads(file.read_text(encoding="utf-8")))
            forgetting.append([names[key],mean_std(values,"class_recall_forgetting")])
    text = text.replace("[[RESULTS]]",table_text(results)).replace("[[RECALLS]]",table_text(recalls))
    text = text.replace("[[FORGETTING]]",table_text(forgetting)).replace("[[COSTS]]",table_text(costs))
    examples = json.loads((run/"explain_er_b2000_s42/predictions.json").read_text(encoding="utf-8"))
    example_text = []
    categories = [("benign_correct","Benign dự đoán đúng"),("false_alarm","Cảnh báo nhầm"),("missed_attack","Tấn công bị bỏ sót"),("attack_misclassified","Nhầm giữa các loại tấn công")]
    for category, title in categories:
        i, record = next((i,r) for i,r in enumerate(examples) if r["category"]==category)
        example_text.append(f"### Ví dụ thật — {title}")
        example_text.append(f"ID {record['id']}; nhãn thật {record['actual']}; dự đoán {record['predicted']}; giải thích đầu ra {record['explained_class']}; xác suất chưa hiệu chuẩn {record['uncalibrated_probability']:.4f}.")
        rows = [["Đặc trưng", "Giá trị gốc", "Đóng góp vào đầu ra đang giải thích"]]
        for feature in record["top_features"]:
            rows.append([feature["feature"],feature["raw_value"],f"{feature['contribution']:+.4f}"])
        example_text.append(table_text(rows))
        example_text.append("Cách nói: các đặc trưng trên làm mô hình nghiêng về hoặc xa lớp đầu ra được nêu; không từ dấu đóng góp suy ra nguyên nhân thực tế. Nếu nhãn thật khác dự đoán, đây là giải thích một quyết định sai.")
        image = run/f"explain_er_b2000_s42/example_{i}.png"
        if image.exists():
            example_text.append(f"[[PIC:{image}]]")
    text = text.replace("[[EXAMPLES]]",'\n\n'.join(example_text))
    relative = run.relative_to(ROOT)
    demo = f"cd C:\\IoT\\explainablelot\n\n.\\.venv\\Scripts\\python.exe -m src.explain --data {relative}\\processed --checkpoint {relative}\\runs\\er_b2000_s42\\T4.pt --out artifacts\\demo_bao_ve_moi --samples 5 --nsamples 200"
    text = text.replace("[[DEMO]]",demo)
    assert not any(token in text for token in ["[[RESULTS]]","[[RECALLS]]","[[FORGETTING]]","[[COSTS]]","[[EXAMPLES]]","[[DEMO]]"])
    word = GuideWord()
    lines = text.splitlines()
    # Cover and a manual table of contents; actual heading styles enable Word Navigation.
    word.text("TÀI LIỆU HIỂU VÀ BẢO VỆ ĐỀ TÀI", heading=True)
    word.text("Explainable Continual Learning for Adaptive Intrusion Detection in Evolving IoT Networks", heading=True)
    word.text("Giải thích • Kết quả thật • Ví dụ SHAP • Hỏi đáp • Kịch bản thuyết trình")
    word.text(f"Ngày xuất: {date.today().isoformat()} | 50.000 mẫu | 3 seed | 18 kiểm tra đạt")
    word.text("Đây là tài liệu học và luyện bảo vệ. Sử dụng cùng báo cáo thực nghiệm, không thay thế mẫu trình bày và yêu cầu riêng của giảng viên.")
    word.page()
    word.heading("MỤC LỤC NỘI DUNG")
    for line in lines:
        if line.startswith("## "):
            word.text(line[3:])
    word.text("Trong Word, mở View → Navigation Pane để chuyển nhanh theo tiêu đề. Số trang nằm ở chân trang.")
    started = False
    i = 0
    figure_count = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            word.page()
            word.heading(line[3:])
            started = True
        elif not started or not line:
            pass
        elif line.startswith("### "):
            word.heading(line[4:],2)
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [cell.strip() for cell in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+',cell or '-') for cell in row):
                    rows.append(row)
                i += 1
            word.table(rows)
            continue
        elif line.startswith("[[FIG:") or line.startswith("[[PIC:"):
            if line.startswith("[[FIG:"):
                name = line[len("[[FIG:"):-2]
                path = run/"runs/report"/name
            else:
                path = Path(line[len("[[PIC:"):-2])
            assert path.is_file(), f"Missing image: {path}"
            figure_count += 1
            word.image(path,f"Hình {figure_count}. {path.stem} — số liệu/hình từ lần chạy thực tế.")
        else:
            word.text("• "+line[2:] if line.startswith("- ") else line)
        i += 1
    out = ROOT/"report/Huong_dan_hieu_va_bao_ve_de_tai.docx"
    word.save(out)
    rendered = ROOT/"report/Huong_dan_hieu_va_bao_ve_de_tai.md"
    rendered.write_text(text, encoding="utf-8")
    with zipfile.ZipFile(out) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if name.endswith((".xml",".rels")):
                ET.fromstring(archive.read(name))
        doc = ET.fromstring(archive.read("word/document.xml"))
        paragraphs = [p.text or '' for p in doc.findall(f".//{{{W}}}t")]
        extracted = '\n'.join(paragraphs)
        assert '[[RESULTS]]' not in extracted and '[[FIG:' not in extracted
        for must_have in ["733", "19,69%", "GradientExplainer", "Câu 20", "MỤC LỤC", "0.8067"]:
            assert must_have in extracted, must_have
        assert len(archive.namelist())==len(set(archive.namelist()))
        rels = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
        for relationship in rels:
            assert "word/"+relationship.attrib["Target"] in archive.namelist()
    print(json.dumps({"file":str(out),"bytes":out.stat().st_size,"chapters":16,
                      "figures":figure_count,"text_words":len(extracted.split()),
                      "validation":"ZIP, XML, relationships, images, key results and placeholders checked"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
