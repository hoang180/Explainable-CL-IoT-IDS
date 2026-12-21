import importlib.util
import tempfile
import unittest
from pathlib import Path

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "sklearn", "torch"])


@unittest.skipUnless(AVAILABLE, "Requires training dependencies")
class Member2CLTests(unittest.TestCase):
    def _synthetic_data(self):
        import numpy as np
        rng = np.random.default_rng(11)
        xs, ys = [], []
        for c in range(5):
            x = rng.normal(size=(40, 8)).astype(np.float32)
            x[:, c] += 3.0
            xs.append(x)
            ys.append(np.full(40, c, dtype=np.int64))
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        ids = np.array([f"r:{i}" for i in range(len(y))])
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
        meta = {"features": [f"f{i}" for i in range(8)], "dataset_id": "m2_test", "synthetic": True}
        cfg = {"hidden": [16, 8], "batch_size": 16, "replay_batch_size": 16,
               "epochs": 3, "patience": 2, "lr": 0.01, "device": "cpu", "threads": 2}
        return data, meta, cfg

    def test_ewc_lwf_erkd_and_teacher_freeze(self):
        import torch
        from src.cl_methods import EWCState, freeze_teacher, kd_loss
        from src.train import run

        data, meta, cfg = self._synthetic_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method, cap in [("ewc", 0), ("lwf", 0), ("er_kd", 25)]:
                recs = run(data, meta, cfg, seed=42, method=method, capacity=cap, out=root / method)
                self.assertEqual(len(recs), 4)
                self.assertGreater(recs[-1]["memory_total_kb"], 0.0)

        # Verify frozen teacher never receives gradients
        from src.model import build_model
        m = build_model("mlp", 8, (16, 8))
        t = freeze_teacher(m)
        self.assertTrue(all(not p.requires_grad for p in t.parameters()))
        s_logits = m(torch.randn(4, 8))
        t_logits = t(torch.randn(4, 8))
        loss = kd_loss(s_logits, t_logits, old_classes=[0, 2], temperature=2.0)
        self.assertGreaterEqual(float(loss.item()), 0.0)

    def test_all_six_buffer_strategies_respect_training_only_membership(self):
        import numpy as np
        import torch
        from src.model import build_model
        from src.replay import VALID_BUFFER_STRATEGIES, update_buffer, update_reservoir_buffer

        data, _, _ = self._synthetic_data()
        model = build_model("mlp", 8, (16, 8))
        current = data["train"][data["y"][data["train"]] < 3]
        for strategy in sorted(VALID_BUFFER_STRATEGIES):
            rng = np.random.default_rng(42)
            if strategy == "reservoir":
                buf, seen_cnt = update_reservoir_buffer(np.array([], dtype=np.int64), current, 30, 0, rng)
                self.assertEqual(seen_cnt, len(current))
            else:
                buf = update_buffer(np.array([], dtype=np.int64), current, data["y"], 30, 3, rng,
                                    seen_classes=[0, 1, 2], strategy=strategy, x=data["x"],
                                    model=model, device=torch.device("cpu"))
            self.assertEqual(len(buf), 30)
            self.assertEqual(len(set(buf.tolist())), 30)
            self.assertTrue(set(buf.tolist()).issubset(set(data["train"].tolist())))

    def test_backbones_and_non_contiguous_task_order_c(self):
        import torch
        from src.model import SeenProbabilities, build_model, count_parameters
        from src.train import run

        data, meta, cfg = self._synthetic_data()
        # Order C: Benign+DoS -> Recon -> Mirai -> DDoS
        order_c = [[0, 2], [1], [4], [3]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arch in ("mlp", "deep_mlp", "res_mlp"):
                m = build_model(arch, 8, (16, 8), dropout=0.1)
                self.assertGreater(count_parameters(m), 0)
                probs = SeenProbabilities(m, seen=2, seen_classes=[0, 2])(torch.randn(3, 8))
                self.assertEqual(tuple(probs.shape), (3, 2))
                recs = run(data, meta, cfg, seed=42, method="er", capacity=25, out=root / arch,
                           tasks=order_c, arch=arch, dropout=0.1, weight_decay=1e-4,
                           grad_clip=1.0, use_cosine_lr=True)
                self.assertEqual(len(recs), 4)
                self.assertIn("recall_DoS", recs[0])
                self.assertNotIn("recall_Recon", recs[0])
                self.assertIn("recall_Recon", recs[1])


if __name__ == "__main__":
    unittest.main()
