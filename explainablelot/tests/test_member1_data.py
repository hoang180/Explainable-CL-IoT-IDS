import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "sklearn", "scipy"])


@unittest.skipUnless(AVAILABLE, "Requires scientific Python dependencies")
class Member1DataUpgradeTests(unittest.TestCase):
    def test_leakage_audit_detects_float32_rounding_and_conflicts(self):
        import numpy as np
        from src.leakage import audit_dataset_leakage, deduplicate_clean_indices

        # Two rows distinct in float64 but identical in float32
        raw = np.array([
            [1.0, 2.0],
            [1.0 + 1e-12, 2.0],  # collides in float32 with row 0
            [3.0, 4.0],
            [3.0 + 1e-12, 4.0],  # collides in float32 with row 2 with CONFLICTING label
            [5.0, 6.0],
            [7.0, 8.0],
        ], dtype=np.float64)
        y = np.array([0, 0, 1, 2, 0, 1], dtype=np.int64)
        x = raw.astype(np.float32)
        train = np.array([0, 2, 4])
        val = np.array([5])
        test = np.array([1, 3])

        report = audit_dataset_leakage(raw, x, y, train, val, test, fail_fast=False)
        self.assertFalse(report["passed"])
        self.assertEqual(report["raw_float64_duplicates"]["same_class_redundant_rows"], 0)
        self.assertEqual(report["raw_float32_duplicates"]["same_class_redundant_rows"], 1)
        self.assertEqual(report["raw_float32_duplicates"]["conflicting_groups"], 1)
        self.assertEqual(report["raw_float32_cross_split"]["train_test"], 2)

        with self.assertRaises(ValueError):
            audit_dataset_leakage(raw, x, y, train, val, test, fail_fast=True)

        # Clean indices keep row 0 (dropping row 1), drop BOTH conflicting rows 2 & 3, keep 4 & 5
        clean = deduplicate_clean_indices(raw, y, dtype=np.float32)
        np.testing.assert_array_equal(clean, np.array([0, 4, 5]))

    def test_flexible_preprocessing_is_strictly_t1_only(self):
        import numpy as np
        import pandas as pd
        from src.preprocessing import VALID_METHODS, fit_flexible_pipeline, transform_with_pipeline

        rng = np.random.default_rng(123)
        n = 120
        base = rng.normal(size=(n, 5))
        # Make col 1 almost identical to col 0 on Train-T1
        base[:, 1] = base[:, 0] * 1.0 + rng.normal(scale=0.01, size=n)
        df = pd.DataFrame(base, columns=["f0", "f1", "f2", "f3", "Number"])
        t1_idx = np.arange(40)

        # Perturb future rows massively; Train-T1-fitted pipelines MUST produce identical T1 parameters
        df_future_shifted = df.copy()
        df_future_shifted.iloc[40:, :] += 1e6

        for method in sorted(VALID_METHODS):
            clip = 5.0 if method == "standard_clip" else None
            p1 = fit_flexible_pipeline(df, t1_idx, method=method, clip_value=clip,
                                       drop_features=["Number"], corr_threshold=0.95, pca_variance=0.95)
            p2 = fit_flexible_pipeline(df_future_shifted, t1_idx, method=method, clip_value=clip,
                                       drop_features=["Number"], corr_threshold=0.95, pca_variance=0.95)
            self.assertEqual(p1["features"], p2["features"])
            self.assertNotIn("Number", p1["features"])
            self.assertNotIn("f1", p1["features"])  # pruned by correlation on Train-T1
            np.testing.assert_allclose(p1["medians"], p2["medians"])
            x1 = transform_with_pipeline(df.iloc[:40], p1)
            x2 = transform_with_pipeline(df_future_shifted.iloc[:40], p2)
            np.testing.assert_allclose(x1, x2, atol=1e-6)
            self.assertEqual(x1.dtype, np.float32)

        # Schema check fails fast when a required feature is missing
        p_std = fit_flexible_pipeline(df, t1_idx, method="standard")
        with self.assertRaises(ValueError):
            transform_with_pipeline(df.drop(columns=["f0"]), p_std)

    def test_hierarchical_sampling_and_group_time_splits(self):
        import numpy as np
        from src.sampling import group_stratified_split, hierarchical_stratified_indices, time_based_split

        # Class 0 has 1 rare subclass (15 rows) and 1 dominant subclass (500 rows)
        classes = np.array([0] * 515 + [1] * 200)
        subclasses = np.array(["rare"] * 15 + ["common"] * 500 + ["subA"] * 100 + ["subB"] * 100)
        sel, rep = hierarchical_stratified_indices(classes, subclasses, per_class=100, min_subclass_coverage=30, seed=42)
        self.assertEqual(rep["0"]["rare"]["selected"], 15)     # all 15 rare samples preserved!
        self.assertEqual(rep["0"]["common"]["selected"], 85)   # remainder filled from common
        self.assertEqual(rep["1"]["subA"]["selected"], 50)
        self.assertEqual(rep["1"]["subB"]["selected"], 50)
        self.assertEqual(len(sel), 200)

        # Group-based split: zero group leakage across splits
        g_labels = np.repeat(np.arange(3), 40)
        groups = np.repeat(np.arange(24), 5)  # 24 distinct groups of 5 rows each
        tr, va, te = group_stratified_split(g_labels, groups, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), 120)
        self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)
        self.assertEqual(len(set(groups[tr]) & set(groups[te])), 0)
        self.assertEqual(len(set(groups[va]) & set(groups[te])), 0)

        # Time-based split: strictly chronological within each class
        ts = np.arange(120, dtype=np.float64)
        t_tr, t_va, t_te = time_based_split(g_labels, ts, per_class=True)
        for c in range(3):
            tr_c = t_tr[g_labels[t_tr] == c]
            va_c = t_va[g_labels[t_va] == c]
            te_c = t_te[g_labels[t_te] == c]
            self.assertLess(ts[tr_c].max(), ts[va_c].min())
            self.assertLess(ts[va_c].max(), ts[te_c].min())


if __name__ == "__main__":
    unittest.main()
