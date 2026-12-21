import importlib.util
import json
from pathlib import Path
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "torch"])
M2_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "member2_handover_v2_final"
M1_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "member1_handover_v2_final"


@unittest.skipUnless(AVAILABLE and M2_ROOT.exists(), "Requires Member 2 official handover bundle")
class Member2HandoverVerificationTests(unittest.TestCase):
    def test_handover_manifests_checkpoints_and_buffers_valid(self):
        import numpy as np
        import torch
        from src.model import build_model
        from src.train import evaluate

        summary = json.loads((M2_ROOT / "handover_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["all_checkpoints_and_buffers_verified"])

        # Spot-check key official handover runs across dev 2026 & confirm 2029
        spot_checks = [
            (M2_ROOT / "stageA_dev2026_benchmark/v2_robust_joint_s42", M1_ROOT / "v2_robust_s2026", True, 0),
            (M2_ROOT / "stageB_forgetting_opt/v2_robust_er_class_balanced_s42", M1_ROOT / "v2_robust_s2026", False, 2000),
            (M2_ROOT / "stageB_forgetting_opt/v2_robust_derpp_a05_b15_s42", M1_ROOT / "v2_robust_s2026", False, 2000),
            (M2_ROOT / "stageA_dev2026_benchmark/v2_robust_derpp500_iot_s42", M1_ROOT / "v2_robust_s2026", False, 500),
            (M2_ROOT / "stageD_confirm2029/v2_robust_c2029_val_selected_s42", M1_ROOT / "v2_robust_s2029", False, 2000),
            (M2_ROOT / "stageD_confirm2029/v2_no_number_corr95_c2029_val_selected_s42", M1_ROOT / "v2_no_number_corr95_s2029", False, 2000),
        ]
        for run_dir, ds_dir, is_joint, cap in spot_checks:
            for req in ("experiment_manifest.json", "config.json", "environment.json",
                        "source_hashes.json", "metrics.json", "T4.pt"):
                self.assertTrue((run_dir / req).exists(), f"Missing {req} in {run_dir}")
            if not is_joint:
                for t in (1, 2, 3, 4):
                    self.assertTrue((run_dir / f"T{t}.pt").exists())
                    self.assertTrue((run_dir / f"buffer_T{t}.npz").exists())
                self.assertTrue((run_dir / "forgetting.json").exists())

            manifest = json.loads((run_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
            meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["dataset_id"], meta["dataset_id"])

            ckpt = torch.load(run_dir / "T4.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["dataset_id"], meta["dataset_id"])
            self.assertEqual(ckpt["features"], meta["features"])

            with np.load(ds_dir / "dataset.npz", allow_pickle=False) as loaded:
                data = {k: loaded[k] for k in loaded.files}
            model = build_model(ckpt.get("arch", "mlp"), data["x"].shape[1], tuple(ckpt["hidden"]), ckpt.get("dropout", 0.0))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            re_m, _ = evaluate(model, data, "test", ckpt["seen"], torch.device("cpu"))
            saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))[-1]
            self.assertAlmostEqual(re_m["macro_f1"], saved["macro_f1"], places=5)

            if cap > 0:
                bf = np.load(run_dir / "buffer_T4.npz", allow_pickle=False)
                self.assertLessEqual(len(bf["indices"]), cap)
                self.assertTrue(set(bf["indices"].tolist()).issubset(set(data["train"].tolist())))


if __name__ == "__main__":
    unittest.main()
