import importlib.util
import unittest


AVAILABLE = all(importlib.util.find_spec(name) is not None
                for name in ["numpy", "pandas", "sklearn", "torch", "joblib"])


@unittest.skipUnless(AVAILABLE, "Requires training dependencies")
class RobustnessTests(unittest.TestCase):
    def test_input_deduplication_handles_rounding_and_conflicting_labels(self):
        import numpy as np
        from scripts.check_robustness import unique_input_rows

        raw = np.array([[1., -0.], [1. + 1e-12, 0.], [2., 3.], [2., 3. + 1e-12], [4., 5.]])
        labels = np.array([0, 0, 1, 2, 3])
        np.testing.assert_array_equal(unique_input_rows(raw, labels), [0, 4])

    def test_validation_offsets_respect_recall_constraints(self):
        import numpy as np
        from scripts.check_robustness import decide, select_offsets

        labels = np.repeat(np.arange(5), 100)
        logits = np.full((len(labels), 5), -4.)
        logits[:, 0] = 0.
        logits[np.arange(len(labels)), labels] = 3.
        logits[:100, 0] = 0.
        logits[:20, 1] = .1  # low-margin false alerts
        logits[100:105, 1] = .5  # rejecting too many drops Recon below its recall budget
        logits[300:310, 2:4] = [3.1, 3.]  # near-tied DDoS cases previously assigned to DoS
        logits[200:203, 2:4] = [3., 2.8]  # too much shift would hurt DoS
        baseline = decide(logits)
        np.testing.assert_array_equal(baseline, logits.argmax(axis=1))
        margin, shift = select_offsets(logits, labels)
        gated = decide(logits, margin)
        adjusted = decide(logits, margin, shift)
        self.assertLess((gated[:100] != 0).mean(), (baseline[:100] != 0).mean())
        self.assertGreater((adjusted[300:400] == 3).mean(), (gated[300:400] == 3).mean())
        self.assertGreaterEqual((adjusted[100:200] == 1).mean(), .97)
        self.assertGreaterEqual((adjusted[200:300] == 2).mean(), .98)
        np.testing.assert_array_equal(adjusted != 0, gated != 0)
