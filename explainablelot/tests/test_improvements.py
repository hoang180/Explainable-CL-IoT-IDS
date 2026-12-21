import importlib.util
import tempfile
import unittest
from pathlib import Path

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "sklearn", "torch", "scipy"])


@unittest.skipUnless(AVAILABLE, "Requires training and scipy dependencies")
class ImprovementTests(unittest.TestCase):
    def _synthetic_data(self):
        import numpy as np
        rng = np.random.default_rng(7)
        per_class = 40
        xs, ys = [], []
        for c in range(5):
            x = rng.normal(size=(per_class, 8)).astype(np.float32)
            x[:, c] += 3.0
            xs.append(x)
            ys.append(np.full(per_class, c, dtype=np.int64))
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        ids = np.array([f"row:{i}" for i in range(len(y))])
        train, val, test = [], [], []
        for c in range(5):
            idx = np.flatnonzero(y == c)
            train.extend(idx[:24])
            val.extend(idx[24:32])
            test.extend(idx[32:])
        train = np.array(train, dtype=np.int64)
        val = np.array(val, dtype=np.int64)
        test = np.array(test, dtype=np.int64)
        bg = np.concatenate([train[y[train] == 0][:5], train[y[train] == 1][:5]])
        data = {"x": x, "y": y, "ids": ids, "train": train, "val": val, "test": test, "background": bg}
        meta = {"features": [f"f{i}" for i in range(8)], "dataset_id": "unit_test", "synthetic": True}
        cfg = {"hidden": [16, 8], "batch_size": 16, "replay_batch_size": 16,
               "epochs": 4, "patience": 2, "lr": 0.01, "device": "cpu", "threads": 2}
        return data, meta, cfg

    def test_sample_class_balanced_and_derpp_buffer(self):
        import numpy as np
        from src.replay import sample_class_balanced, update_derpp_buffer
        labels = np.repeat(np.arange(4), 50)
        buf = np.arange(200, dtype=np.int64)
        batch = sample_class_balanced(buf, labels, 40, np.random.default_rng(42))
        self.assertEqual(len(batch), 40)
        self.assertEqual(len(set(batch)), 40)
        for c in range(4):
            self.assertEqual(int(np.sum(labels[batch] == c)), 10)

        # DER++ buffer retains original logits & masks when shrinking quotas
        cur1 = np.arange(100, dtype=np.int64)  # classes 0, 1
        logits1 = np.ones((100, 5), dtype=np.float32) * 1.5
        mask1 = np.zeros((100, 5), dtype=bool)
        mask1[:, :2] = True
        state1 = update_derpp_buffer(None, cur1, logits1, mask1, labels, 20, [0, 1], np.random.default_rng(1))
        self.assertEqual(len(state1["indices"]), 20)

        cur2 = np.arange(100, 150, dtype=np.int64)  # class 2
        logits2 = np.ones((50, 5), dtype=np.float32) * 2.5
        mask2 = np.zeros((50, 5), dtype=bool)
        mask2[:, :3] = True
        state2 = update_derpp_buffer(state1, cur2, logits2, mask2, labels, 21, [0, 1, 2], np.random.default_rng(2))
        self.assertEqual(len(state2["indices"]), 21)
        old_mask = labels[state2["indices"]] < 2
        self.assertTrue(np.allclose(state2["logits"][old_mask], 1.5))
        self.assertTrue(np.all(state2["mask"][old_mask, :2]))
        self.assertFalse(np.any(state2["mask"][old_mask, 2:]))

    def test_temperature_scaling_improves_overconfident_logits(self):
        import numpy as np
        from src.calibration import evaluate_calibration
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 5, size=600)
        logits = rng.normal(scale=1.0, size=(600, 5))
        logits[np.arange(600), labels] += 1.2
        # Artificially overconfident logits (multiplied by 6)
        overconfident = logits * 6.0
        cal = evaluate_calibration(overconfident[:300], labels[:300], overconfident[300:], labels[300:])
        self.assertGreater(cal["temperature"], 1.5)
        self.assertLess(cal["test_nll_after"], cal["test_nll_before"])
        self.assertLess(cal["test_ece_after"], cal["test_ece_before"])

    def test_expected_gradients_completeness_and_drift_metrics(self):
        import numpy as np
        import torch
        from src.explain_drift import drift_metrics, expected_gradients
        from src.model import MLP, SeenProbabilities
        torch.manual_seed(0)
        model = MLP(6, hidden=(16, 8))
        prob = SeenProbabilities(model, seen=2, temperature=1.5)
        rng = np.random.default_rng(0)
        bg = rng.normal(size=(30, 6)).astype(np.float32)
        x = rng.normal(size=(8, 6)).astype(np.float32)
        attr = expected_gradients(prob, x, bg, target_class=0, nsamples=300, seed=42)
        self.assertEqual(attr.shape, (8, 6))
        with torch.no_grad():
            fx = prob(torch.tensor(x))[:, 0].numpy()
            fbg = prob(torch.tensor(bg))[:, 0].mean().item()
        # Completeness: sum(attributions) ~= f(x) - E[f(bg)]
        self.assertLess(float(np.max(np.abs(attr.sum(axis=1) - (fx - fbg)))), 0.05)

        same = drift_metrics(attr, attr, top_k=3)
        self.assertAlmostEqual(same["global_cosine_similarity"], 1.0, places=6)
        self.assertAlmostEqual(same["global_spearman_rho"], 1.0, places=6)
        self.assertAlmostEqual(same["top_k_jaccard"], 1.0, places=6)
        self.assertAlmostEqual(same["tvd_importance_shift"], 0.0, places=6)

    def test_derpp_custom_task_order_and_strict_val(self):
        from src.train import run
        data, meta, cfg = self._synthetic_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recs_derpp = run(data, meta, cfg, seed=42, method="derpp", capacity=30,
                             out=root / "a", tasks=[[0, 1], [3], [2], [4]], val_mode="strict_buffer")
            self.assertEqual(len(recs_derpp), 4)
            self.assertIn("recall_DDoS", recs_derpp[1])
            self.assertNotIn("recall_DoS", recs_derpp[1])
            self.assertIn("recall_DoS", recs_derpp[2])
            self.assertEqual(recs_derpp[-1]["val_mode"], "strict_buffer")

            recs_cb = run(data, meta, cfg, seed=42, method="er_class_balanced", capacity=30, out=root / "b")
            self.assertEqual(len(recs_cb), 4)


if __name__ == "__main__":
    unittest.main()
