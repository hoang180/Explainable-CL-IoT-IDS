import unittest

from src.protocol import CLASSES, LABELS, TASKS, audit_splits, class_forgetting, quotas, folder_label


class ProtocolTests(unittest.TestCase):
    def test_archive_folder_aliases(self):
        self.assertEqual(folder_label("Benign_Final"), "BenignTraffic")
        self.assertEqual(folder_label("DDoS-PSHACK_FLOOD"), "DDoS-PSHACK_Flood")
        self.assertEqual(folder_label("DDoS-RSTFINFLOOD"), "DDoS-RSTFINFlood")
        with self.assertRaises(ValueError):
            folder_label("unverified")

    def test_original_labels_are_explicit(self):
        self.assertEqual(len(LABELS), 34)  # 33 attacks and BenignTraffic
        self.assertEqual(sum(v is None for v in LABELS.values()), 9)
        self.assertEqual(set(v for v in LABELS.values() if v is not None), set(CLASSES))
        self.assertEqual(LABELS["VulnerabilityScan"], "Recon")
        self.assertEqual(LABELS["DoS-TCP_Flood"], "DoS")
        self.assertEqual(LABELS["DDoS-TCP_Flood"], "DDoS")

    def test_tasks_have_no_future_classes(self):
        self.assertEqual(TASKS, [[0, 1], [2], [3], [4]])
        self.assertEqual([c for task in TASKS for c in task], list(range(5)))

    def test_buffer_is_total_capacity_and_balanced(self):
        for capacity in [0, 1, 7, 500, 2000, 5000]:
            for seen in range(2, 6):
                result = quotas(capacity, seen)
                self.assertEqual(sum(result), capacity)
                self.assertLessEqual(max(result)-min(result), 1)

    def test_split_audit_accepts_valid_protocol(self):
        audit_splits(list(range(5)), list(range(5, 10)), list(range(10, 15)), [0, 1], list(range(5))*3)

    def test_split_audit_rejects_leakage(self):
        labels = list(range(5))*3
        for train, val, test, background in [
            (list(range(6)), list(range(5, 10)), list(range(10, 15)), [0, 1]),
            (list(range(5)), list(range(5, 10)), list(range(10, 15)), [5, 6]),
            (list(range(5)), list(range(5, 10)), list(range(10, 15)), [0, 2]),
            (list(range(5)), list(range(5, 10)), list(range(10, 15)), [0, 0, 1]),
        ]:
            with self.subTest(background=background, train=train):
                with self.assertRaises(ValueError):
                    audit_splits(train, val, test, background, labels)

    def test_forgetting_uses_only_previously_seen_classes(self):
        records = [
            {"task": 1, "recall_Benign": .9, "recall_Recon": .8},
            {"task": 2, "recall_Benign": .8, "recall_Recon": .9, "recall_DoS": .8},
            {"task": 3, "recall_Benign": .7, "recall_Recon": .7, "recall_DoS": .9, "recall_DDoS": .8},
            {"task": 4, "recall_Benign": .6, "recall_Recon": .6, "recall_DoS": .6, "recall_DDoS": .5, "recall_Mirai": .1},
        ]
        self.assertAlmostEqual(class_forgetting(records), .3)


if __name__ == "__main__":
    unittest.main()
