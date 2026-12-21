import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from xml.etree import ElementTree as ET

from scripts.sample_raw import sample
from scripts.build_documents import build
from scripts.curate_candidates import curate


class ArtifactTests(unittest.TestCase):
    def test_numeric_deduplication_excludes_all_conflicting_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"candidates.csv"
            labels = ["BenignTraffic", "Recon-PortScan", "DoS-TCP_Flood", "DDoS-TCP_Flood", "Mirai-udpplain"]
            with source.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["a", "b", "label"])
                for c, label in enumerate(labels):
                    writer.writerows([[c, n, label] for n in range(30)])
                writer.writerow(["0.0", "0.000", "BenignTraffic"])
                writer.writerow(["0.0", "1.000", "Recon-PortScan"])
            result = curate(source, root/"clean", 20)
            self.assertEqual(result["conflicting_vectors"], 1)
            self.assertEqual(result["same_class_duplicate_counts"], {"Benign": 1})
            self.assertEqual(sum(result["selected_counts"].values()), 100)
            with (root/"clean/clean.csv").open(newline="") as stream:
                clean = list(csv.DictReader(stream))
            self.assertFalse(any(float(row["a"]) == 0 and float(row["b"]) == 1 for row in clean))

    def test_sampling_is_reproducible_and_removes_repeated_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["Benign_Final", "Recon-PortScan", "DoS-TCP_Flood", "DDoS-TCP_Flood", "Mirai-udpplain"]
            for group, name in enumerate(names):
                folder = root/"raw"/name
                folder.mkdir(parents=True)
                with (folder/"one.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["a", "b"])
                    writer.writerows([[group, i] for i in range(30)] + [[group, i] for i in range(10)])
            a = sample(root/"raw", root/"a", 20, 42)
            b = sample(root/"raw", root/"b", 20, 42)
            self.assertEqual(a["sample_sha256"], b["sample_sha256"])
            self.assertEqual(sum(a["raw_counts"].values()), 200)
            self.assertEqual(sum(a["candidate_counts"].values()), 100)
            with (root/"a/sample.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len({tuple(row.values()) for row in rows}))
            self.assertFalse((root/"a/provenance.csv").exists())
            self.assertTrue((root/"a_provenance.csv").exists())

    def test_method_report_is_explicit_about_missing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"deliverables"
            build(Path(tmp), out)
            with zipfile.ZipFile(out/"Bao_cao_Explainable_CL_IDS_IoT.docx") as archive:
                for path in archive.namelist():
                    if path.endswith((".xml", ".rels")):
                        ET.fromstring(archive.read(path))
                text = archive.read("word/document.xml").decode("utf-8")
                self.assertIn("CHƯA CÓ KẾT QUẢ HUẤN LUYỆN", text)
                self.assertIn("Chưa có điểm F1", text)
            self.assertIn("CHƯA CÓ KẾT QUẢ HUẤN LUYỆN", (out/"Slide_Explainable_CL_IDS_IoT.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
