import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "sklearn", "joblib"])


@unittest.skipUnless(AVAILABLE, "Requires scientific Python packages; run Setup first")
class DataReplayTests(unittest.TestCase):
    def test_preparation_deduplicates_and_freezes_t1_scaler(self):
        import joblib
        import numpy as np
        import pandas as pd
        from src.data import prepare, synthetic
        from src.protocol import audit_splits
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic(SimpleNamespace(out=root / "raw", rows=40))
            frame = pd.read_csv(root / "raw/synthetic.csv")
            # Include real numeric missing/inf values to exercise imputation policy.
            frame.loc[0, "feature_0"] = np.inf
            frame.loc[1, "feature_1"] = np.nan
            frame.to_csv(root / "raw/synthetic.csv", index=False)
            frame.iloc[:5].to_csv(root / "raw/copies.csv", index=False)
            def args(out):
                return SimpleNamespace(raw=root / "raw", out=out, mapping=None, label="label", drop=[],
                                       seed=2026, per_class=100, chunksize=23, synthetic=False)
            prepare(args(root / "a"))
            with np.load(root / "a/dataset.npz") as data:
                self.assertEqual(len(data["y"]), 200)
                self.assertTrue(np.isfinite(data["x"]).all())
                audit_splits(data["train"], data["val"], data["test"], data["background"], data["y"])
            meta = json.loads((root / "a/metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["duplicates_removed"], 5)
            self.assertTrue(meta["synthetic"])
            first = joblib.load(root / "a/pipeline.joblib")
            frame.loc[frame.label.str.startswith(("DoS-", "DDoS-", "Mirai-")), "feature_0"] += 1000000
            frame.to_csv(root / "raw/synthetic.csv", index=False)
            prepare(args(root / "b"))
            second = joblib.load(root / "b/pipeline.joblib")
            np.testing.assert_array_equal(first["medians"], second["medians"])
            np.testing.assert_array_equal(first["scaler"].mean_, second["scaler"].mean_)
            np.testing.assert_array_equal(first["scaler"].scale_, second["scaler"].scale_)

    def test_buffer_does_not_reload_forgotten_samples(self):
        import numpy as np
        from src.replay import update_buffer
        labels = np.repeat(np.arange(5), 100)
        old = np.array([0, 1, 100, 101])
        current = np.arange(200, 300)
        buffer = update_buffer(old, current, labels, 30, 3, np.random.default_rng(42))
        self.assertTrue(set(buffer).issubset(set(old) | set(current)))
        self.assertEqual(len(buffer), len(set(buffer)))
        self.assertLessEqual(len(buffer), 30)
        self.assertEqual(sum(labels[buffer] == 0), 2)
        self.assertEqual(sum(labels[buffer] == 1), 2)
        self.assertEqual(sum(labels[buffer] == 2), 10)


if __name__ == "__main__":
    unittest.main()
