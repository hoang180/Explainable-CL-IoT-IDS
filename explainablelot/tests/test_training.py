import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["numpy", "pandas", "sklearn", "torch", "joblib"])
EXPLANATION_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ["shap", "matplotlib"])


@unittest.skipUnless(AVAILABLE, "Requires training dependencies")
class TrainingTests(unittest.TestCase):
    def test_unseen_logits_do_not_change_predictions(self):
        import numpy as np
        import torch
        from src.train import predict
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.tensor([1., 2., 100., 200., 300.], device=x.device).repeat(len(x), 1)
        result = predict(Constant(), np.zeros((3, 2), dtype=np.float32), np.arange(3), 2, torch.device("cpu"))
        np.testing.assert_array_equal(result, [1, 1, 1])

    def test_fit_selects_checkpoint_using_validation_only(self):
        import numpy as np
        import torch
        from src.model import MLP
        from src.train import fit
        torch.manual_seed(42)
        model = MLP(3)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        data = {"x": np.ones((8, 3), dtype=np.float32), "y": np.array([0, 1]*4)}
        cfg = {"epochs": 4, "patience": 2, "batch_size": 4, "replay_batch_size": 4}
        scores = iter([.7, .9, .8, .9])
        splits = []
        def evaluate(model, data, split, seen, device):
            splits.append(split)
            return {"macro_f1": next(scores)}, []
        with patch("src.train.evaluate", side_effect=evaluate):
            stats, history = fit(model, optimizer, data, np.arange(8), np.array([], dtype=np.int64),
                                 2, cfg, np.random.default_rng(42), torch.device("cpu"))
        self.assertEqual(splits, ["val"]*4)
        self.assertEqual(stats["best_epoch"], 2)  # equal later score does not replace it
        self.assertEqual(stats["updates"], 8)

    @unittest.skipUnless(EXPLANATION_AVAILABLE, "Requires explanation dependencies")
    def test_checkpoint_can_be_safely_loaded(self):
        import torch
        from src.model import MLP
        from src.explain import load_model
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.pt"
            model = MLP(3)
            torch.save({"state_dict": model.state_dict(), "features": ["a", "b", "c"],
                        "dataset_id": "test", "hidden": [128, 64], "seen": 2}, file)
            loaded, _ = load_model(file, {"features": ["a", "b", "c"], "dataset_id": "test"})
            with torch.no_grad():
                probabilities = loaded(torch.ones(2, 3))
            self.assertEqual(tuple(probabilities.shape), (2, 2))
            torch.testing.assert_close(probabilities.sum(1), torch.ones(2))


if __name__ == "__main__":
    unittest.main()
