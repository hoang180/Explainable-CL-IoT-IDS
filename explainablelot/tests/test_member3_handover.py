import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "torch", "joblib", "streamlit"])
M3_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "member3_handover_v2_final"


@unittest.skipUnless(AVAILABLE and M3_ROOT.exists(), "Requires Member 3 official handover bundle and streamlit")
class Member3EndToEndDashboardTests(unittest.TestCase):
    def test_calibration_json_and_e2e_csv_prediction_39f_and_29f(self):
        import numpy as np
        import pandas as pd
        from dashboard.app import TRUSTED_MODELS, load_verified_bundle, predict_csv_dataframe
        from src.explain_drift import expected_gradients
        from src.model import SeenProbabilities

        for label in [
            "Pareto #1 (Balanced): v2_robust + DER++ (a=0.5, b=1.5) [39f]",
            "Compact 29f (Confirm 2029): v2_no_number_corr95 + ER Class-Balanced [29f]",
        ]:
            spec = TRUSTED_MODELS[label]
            model, ckpt, pipe, meta, cal_cfg = load_verified_bundle(
                spec["dataset_dir"], spec["run_dir"], spec["calibration_file"]
            )
            self.assertIsNotNone(cal_cfg)
            self.assertGreater(cal_cfg["temperature"], 0.0)
            self.assertGreaterEqual(cal_cfg["alert_threshold"], 0.5)

            # Build realistic test CSV with NaN and Inf injected to verify pipeline cleaning
            with np.load(spec["dataset_dir"] / "dataset.npz", allow_pickle=False) as loaded:
                raw_sample = loaded["raw"][loaded["test"][:6]].copy()
                bg = loaded["x"][loaded["background"]]
            df = pd.DataFrame(raw_sample, columns=pipe["features"])
            df.iloc[0, 0] = np.nan
            df.iloc[1, 0] = np.inf

            out_df, x_in, preds, cal_probs = predict_csv_dataframe(
                df, model, pipe, temperature=cal_cfg["temperature"], threshold=cal_cfg["alert_threshold"]
            )
            self.assertEqual(len(out_df), 6)
            self.assertTrue(np.isfinite(x_in).all())
            self.assertIn("p_attack_calibrated", out_df.columns)
            self.assertIn("p_attack_uncalibrated", out_df.columns)
            self.assertIn("prob_Benign", out_df.columns)

            # Local SHAP explanation on first predicted row
            prob_m = SeenProbabilities(model, ckpt["seen"], temperature=cal_cfg["temperature"])
            eg = expected_gradients(prob_m, x_in[:1], bg, target_class=int(preds[0]), nsamples=40, seed=2026)
            self.assertEqual(eg.shape, (1, len(pipe["features"])))
            self.assertTrue(np.isfinite(eg).all())

            # Error case 1: missing column must fail fast
            with self.assertRaises(ValueError):
                predict_csv_dataframe(df.drop(columns=[pipe["features"][0]]), model, pipe)

            # Error case 2: non-numeric invalid value must fail fast
            bad_df = df.copy()
            bad_df[pipe["features"][0]] = "INVALID_STRING"
            with self.assertRaises(ValueError):
                predict_csv_dataframe(bad_df, model, pipe)

    def test_incompatible_dataset_id_rejected(self):
        from dashboard.app import TRUSTED_MODELS, load_verified_bundle
        spec_39 = TRUSTED_MODELS["Pareto #1 (Balanced): v2_robust + DER++ (a=0.5, b=1.5) [39f]"]
        spec_29 = TRUSTED_MODELS["Compact 29f (Confirm 2029): v2_no_number_corr95 + ER Class-Balanced [29f]"]
        with self.assertRaises(ValueError):
            load_verified_bundle(spec_39["dataset_dir"], spec_29["run_dir"], spec_29["calibration_file"])

    def test_streamlit_apptest_all_8_pages_and_model_switch(self):
        from streamlit.testing.v1 import AppTest
        dash_path = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
        at = AppTest.from_file(dash_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Initial load exception: {at.exception}")
        # Switch through all 8 pages
        pages = at.sidebar.radio[0].options
        self.assertEqual(len(pages), 8)
        for p in pages:
            at.sidebar.radio[0].set_value(p).run()
            self.assertFalse(at.exception, f"Exception on page {p}: {at.exception}")
        # Switch model bundle to 29-feature model and verify clean render
        models = at.sidebar.selectbox[0].options
        self.assertGreaterEqual(len(models), 4)
        at.sidebar.selectbox[0].set_value(models[-2]).run()
        self.assertFalse(at.exception, f"Exception switching model: {at.exception}")


if __name__ == "__main__":
    unittest.main()
