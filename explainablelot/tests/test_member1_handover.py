import importlib.util
import json
from pathlib import Path
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "joblib", "sklearn"])
HANDOVER_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "member1_handover_v2_final"


@unittest.skipUnless(AVAILABLE and HANDOVER_ROOT.exists(), "Requires official Member 1 handover bundle")
class Member1HandoverVerificationTests(unittest.TestCase):
    REQUIRED_FILES = [
        "dataset.npz",
        "pipeline.joblib",
        "metadata.json",
        "label_mapping.json",
        "split_manifest.csv",
        "leakage_audit.json",
        "data_provenance.json",
    ]
    CONFIGS = ["v2_clean_standard", "v2_robust", "v2_no_number_corr95"]

    def test_all_six_datasets_complete_verified_and_aligned(self):
        import joblib
        import numpy as np
        import pandas as pd
        from src.leakage import audit_dataset_leakage
        from src.preprocessing import transform_with_pipeline
        from src.protocol import audit_splits, file_sha256

        seen_dataset_ids = set()
        for split_seed in (2026, 2029):
            ref_ids = ref_y = ref_train = ref_val = ref_test = ref_bg = None
            for cfg_name in self.CONFIGS:
                ds_dir = HANDOVER_ROOT / f"{cfg_name}_s{split_seed}"
                self.assertTrue(ds_dir.exists(), f"Missing {ds_dir}")
                for fname in self.REQUIRED_FILES:
                    self.assertTrue((ds_dir / fname).exists(), f"Missing {fname} in {ds_dir.name}")

                meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
                leak = json.loads((ds_dir / "leakage_audit.json").read_text(encoding="utf-8"))
                pipe = joblib.load(ds_dir / "pipeline.joblib")

                # 1. Exact SHA-256 checksum consistency
                actual_sha = file_sha256(ds_dir / "dataset.npz")
                self.assertEqual(actual_sha, meta["dataset_id"])
                self.assertEqual(actual_sha, pipe["dataset_id"])
                self.assertNotIn(actual_sha, seen_dataset_ids)
                seen_dataset_ids.add(actual_sha)

                # 2. Load dataset & verify split alignment across all 3 configs for same split_seed
                with np.load(ds_dir / "dataset.npz", allow_pickle=False) as loaded:
                    x = loaded["x"]
                    y = loaded["y"]
                    ids = loaded["ids"]
                    train = loaded["train"]
                    val = loaded["val"]
                    test = loaded["test"]
                    bg = loaded["background"]
                    raw = loaded["raw"]

                self.assertEqual(len(y), 49997)
                self.assertEqual(x.shape[1], meta["output_dim"])
                self.assertEqual(len(meta["output_features"]), meta["output_dim"])
                audit_splits(train, val, test, bg, y)

                if ref_ids is None:
                    ref_ids, ref_y, ref_train, ref_val, ref_test, ref_bg = ids, y, train, val, test, bg
                else:
                    np.testing.assert_array_equal(ids, ref_ids)
                    np.testing.assert_array_equal(y, ref_y)
                    np.testing.assert_array_equal(train, ref_train)
                    np.testing.assert_array_equal(val, ref_val)
                    np.testing.assert_array_equal(test, ref_test)
                    np.testing.assert_array_equal(bg, ref_bg)

                # 3. Round-trip transform reproducibility (pipeline reproduces dataset.npz["x"])
                raw_df = pd.DataFrame(raw, columns=pipe["features"])
                x_repro = transform_with_pipeline(raw_df, pipe)
                np.testing.assert_allclose(x, x_repro, atol=1e-6)

                # 4. Zero leakage (fail-fast)
                self.assertTrue(leak["passed"])
                re_audit = audit_dataset_leakage(raw, x, y, train, val, test, background=bg, fail_fast=True)
                self.assertTrue(re_audit["passed"])

        # 5. Cross-split overlap report exists & PCA95 is excluded
        overlap_path = HANDOVER_ROOT / "split_2026_vs_2029_overlap.json"
        self.assertTrue(overlap_path.exists())
        overlap = json.loads(overlap_path.read_text(encoding="utf-8"))
        self.assertGreater(overlap["dev2026_test_vs_confirm2029_test"], 0)
        self.assertFalse((HANDOVER_ROOT / "v2_pca95_s2026").exists())


if __name__ == "__main__":
    unittest.main()
