"""Evaluate a final-task MLP/tree ensemble using only the retained replay buffer."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from src.data import save_json
from src.model import MLP
from src.protocol import file_sha256
from src.train import classification_metrics


def evaluate(data, run, output, digest):
    checkpoint = torch.load(run / "T4.pt", map_location="cpu", weights_only=True)
    if checkpoint["dataset_id"] != digest or checkpoint["seen"] != 5:
        raise ValueError("Expected a matching T4 checkpoint")
    mlp = MLP(data["x"].shape[1], checkpoint["hidden"])
    mlp.load_state_dict(checkpoint["state_dict"])
    mlp.eval()
    with np.load(run / "buffer_T4.npz") as saved:
        buffer = saved["indices"]
        np.testing.assert_array_equal(data["ids"][buffer], saved["ids"])
    if len(np.unique(buffer)) != 2000 or len(buffer) != 2000 or not set(buffer).issubset(data["train"]):
        raise ValueError("Expected 2,000 distinct training rows")
    tree = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, min_samples_leaf=12,
                                          l2_regularization=.5, early_stopping=False,
                                          random_state=checkpoint["seed"])
    tree.fit(data["x"][buffer], data["y"][buffer])
    np.testing.assert_array_equal(tree.classes_, np.arange(5))

    def probabilities(split):
        inputs = data["x"][data[split]]
        with torch.inference_mode():
            neural = mlp(torch.from_numpy(inputs)).softmax(1).numpy()
        return neural, tree.predict_proba(inputs)

    neural, trees = probabilities("val")
    candidates = []
    for weight in (0., .25, .5, .75, 1.):
        pred = ((1 - weight) * neural + weight * trees).argmax(1)
        score = f1_score(data["y"][data["val"]], pred, average="macro")
        candidates.append({"tree_weight": weight, "validation_macro_f1": float(score)})
    weight = max(candidates, key=lambda item: item["validation_macro_f1"])["tree_weight"]
    neural, trees = probabilities("test")
    pred = ((1 - weight) * neural + weight * trees).argmax(1)
    labels = data["y"][data["test"]]
    metrics, matrix = classification_metrics(labels, pred, 5)
    output.mkdir(parents=True)
    joblib.dump(tree, output / "tree.joblib", compress=3)
    save_json(output / "settings.json", {"dataset_id": digest, "tree_weight": weight,
                                         "validation_grid": candidates, "test_confusion": matrix})
    metrics.pop("support")
    return {"tree_weight": weight, "attack_detection": float((pred[labels != 0] != 0).mean()), **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    root = parser.parse_args().experiment
    protocol = json.loads((root / "protocol.json").read_text())
    output = root / "buffer_classifier"
    output.mkdir(exist_ok=False)
    rows = []
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for split in protocol["split_seeds"]:
            directory = root / f"split_{split}"
            path = directory / "processed/dataset.npz"
            digest = file_sha256(path)
            with np.load(path, allow_pickle=False) as file:
                data = {key: file[key] for key in ("x", "y", "ids", "train", "val", "test")}
            for seed in protocol["configuration"]["seeds"]:
                name = f"er_b2000_s{seed}"
                metrics = evaluate(data, directory / "runs" / name, output / f"split_{split}" / name, digest)
                rows.append({"split_seed": split, "seed": seed, **metrics})
                print(split, seed, metrics["macro_f1"], flush=True)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
