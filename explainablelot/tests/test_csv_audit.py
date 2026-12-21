import csv
from pathlib import Path
import tempfile
import unittest

from scripts.inspect_csv import inspect


class CSVAuditTests(unittest.TestCase):
    def write_csv(self, folder, name, labels):
        with (folder / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["feature_0", "label"])
            writer.writerows((i, label) for i, label in enumerate(labels))

    def test_counts_known_and_excluded_labels_across_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write_csv(folder, "a.csv", ["BenignTraffic", "Recon-PortScan", "DoS-TCP_Flood"])
            self.write_csv(folder, "b.csv", ["DDoS-TCP_Flood", "Mirai-udpplain", "XSS"])
            result = inspect(folder)
            self.assertEqual(result["missing_classes"], [])
            self.assertEqual(result["unknown_labels"], [])
            self.assertEqual(result["excluded_labels"], {"XSS": 1})
            self.assertTrue(result["schemas_match"])
            self.assertEqual(sum(result["selected_class_counts"].values()), 5)

    def test_unknown_and_missing_labels_are_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write_csv(folder, "a.csv", ["BenignTraffic", "surprise"])
            result = inspect(folder)
            self.assertEqual(result["unknown_labels"], ["surprise"])
            self.assertEqual(len(result["missing_classes"]), 4)

    def test_original_unlabeled_csv_uses_explicit_folder_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Benign_Final"
            folder.mkdir()
            (folder / "traffic.pcap.csv").write_text("Header_Length,Rate\n32,10\n", encoding="utf-8")
            result = inspect(Path(tmp), labels_from_folders=True)
            self.assertEqual(result["selected_class_counts"]["Benign"], 1)
            self.assertEqual(result["unknown_labels"], [])


if __name__ == "__main__":
    unittest.main()
