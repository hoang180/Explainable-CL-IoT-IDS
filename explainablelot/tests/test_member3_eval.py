import importlib.util
from pathlib import Path
import py_compile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "sklearn", "torch", "scipy"])


@unittest.skipUnless(AVAILABLE, "Requires scientific Python dependencies")
class Member3EvalXAITests(unittest.TestCase):
    def test_classification_ids_and_bwt_metrics_consistency(self):
        import numpy as np
        import torch
        from src.evaluation import (
            continual_learning_matrix_metrics,
            full_classification_and_ids_metrics,
            paired_comparison_stats,
        )

        y = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        pred = np.array([0, 0, 0, 1, 1, 0, 2, 2, 3, 3, 4, 4])
        probs = np.eye(5)[pred] * 0.8 + 0.04
        m = full_classification_and_ids_metrics(y, pred, probs=probs)
        self.assertAlmostEqual(m["fpr_benign"], 0.25, places=6)   # 1 of 4 benign flagged
        self.assertAlmostEqual(m["fnr_attack"], 1 / 8, places=6)  # 1 of 8 attacks missed
        self.assertAlmostEqual(m["attack_detection_rate"], 7 / 8, places=6)
        self.assertAlmostEqual(m["false_alarms_per_10k_benign"], 2500.0, places=4)
        self.assertGreater(m["roc_auc_attack"], 0.7)

        # Constant perfect model => BWT = 0.0, Forgetting = 0.0, AIA = 1.0
        class Oracle(torch.nn.Module):
            def forward(self, x):
                return x  # x encodes one-hot logits directly

        x_oracle = np.eye(5, dtype=np.float32)[y] * 5.0
        task_models = [(Oracle(), [0, 1]), (Oracle(), [0, 1, 2]),
                       (Oracle(), [0, 1, 2, 3]), (Oracle(), [0, 1, 2, 3, 4])]
        cl = continual_learning_matrix_metrics(task_models, x_oracle, y)
        self.assertAlmostEqual(cl["bwt"], 0.0, places=6)
        self.assertAlmostEqual(cl["class_recall_forgetting"], 0.0, places=6)
        self.assertAlmostEqual(cl["average_incremental_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(cl["stability"], 1.0, places=6)
        self.assertAlmostEqual(cl["plasticity"], 1.0, places=6)

        st = paired_comparison_stats([0.81, 0.82, 0.83], [0.80, 0.80, 0.81])
        self.assertGreater(st["mean_diff_a_minus_b"], 0.0)
        self.assertGreater(st["cohens_d"], 0.0)

    def test_integrated_gradients_fidelity_and_permutation_importance(self):
        import numpy as np
        import torch
        from src.explain_drift import (
            RawLogitOutput,
            evaluate_fidelity,
            integrated_gradients,
            permutation_importance,
        )
        from src.model import MLP, SeenProbabilities

        torch.manual_seed(0)
        model = MLP(5, hidden=(16, 8))
        prob = SeenProbabilities(model, seen=5)
        raw_out = RawLogitOutput(model)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(25, 5)).astype(np.float32)
        y = np.argmax(x, axis=1).astype(np.int64)
        bg = np.zeros((10, 5), dtype=np.float32)

        ig_prob = integrated_gradients(prob, x[:8], bg, target_class=0, steps=40)
        ig_logit = integrated_gradients(raw_out, x[:8], bg, target_class=0, steps=40)
        self.assertEqual(ig_prob.shape, (8, 5))
        self.assertEqual(ig_logit.shape, (8, 5))

        fid = evaluate_fidelity(prob, x[:8], ig_prob, np.zeros(5, dtype=np.float32), target_class=0, ks=(1, 3))
        self.assertEqual(len(fid), 2)

        _, perm = permutation_importance(model, x, y, [f"f{i}" for i in range(5)], n_repeats=2, seed=42)
        self.assertEqual(len(perm), 5)

    def test_dashboard_compiles_cleanly(self):
        dash = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
        self.assertTrue(dash.exists())
        py_compile.compile(str(dash), doraise=True)


if __name__ == "__main__":
    unittest.main()
