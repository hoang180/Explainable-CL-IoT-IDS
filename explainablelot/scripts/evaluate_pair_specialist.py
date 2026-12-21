"""Evaluate a DoS/DDoS classifier trained exclusively on ER's final replay buffer."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch

from scripts.check_robustness import MAX_DOS_RECALL_DROP, decide, select_offsets
from src.data import save_json
from src.model import MLP
from src.protocol import CLASSES, file_sha256
from src.train import classification_metrics


TREE_CONFIG = {"max_iter": 120, "max_leaf_nodes": 15, "min_samples_leaf": 12,
               "l2_regularization": .5, "early_stopping": False}
WEIGHTS = [.25, .5, .75, 1.]
OFFSETS = np.linspace(-2., 2., 41)


def pair_scores(x, logits, specialist, alert_margin):
    original = decide(logits, alert_margin)
    selected = np.isin(original, [2, 3])
    mlp_scores = logits[selected, 3] - logits[selected, 2]
    tree_scores = specialist.decision_function(x[selected]) if selected.any() else np.empty(0)
    return original, selected, mlp_scores, tree_scores


def predict_pair(scores, weight, offset):
    original, selected, mlp_scores, tree_scores = scores
    prediction = original.copy()
    prediction[selected] = np.where((1 - weight) * mlp_scores + weight * tree_scores + offset > 0, 3, 2)
    return prediction


def select_blend(scores, labels):
    dos, ddos = labels == 2, labels == 3
    baseline = scores[0]
    dos_floor = (baseline[dos] == 2).mean() - MAX_DOS_RECALL_DROP
    best = ((baseline[dos] == 2).mean() + (baseline[ddos] == 3).mean()) / 2
    selected = (0., 0.)
    for weight in WEIGHTS:
        for offset in OFFSETS:
            prediction = predict_pair(scores, weight, offset)
            dos_recall = (prediction[dos] == 2).mean()
            pair_recall = (dos_recall + (prediction[ddos] == 3).mean()) / 2
            if dos_recall >= dos_floor - 1e-12 and pair_recall > best + 1e-12:
                best, selected = pair_recall, (weight, float(offset))
    return selected


def evaluate(data, directory, dataset_id, output):
    checkpoint = torch.load(directory / "T4.pt", map_location="cpu", weights_only=True)
    if checkpoint["dataset_id"] != dataset_id or checkpoint["seen"] != len(CLASSES):
        raise ValueError("Expected a matching final checkpoint")
    model = MLP(data["x"].shape[1], checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with np.load(directory / "buffer_T4.npz", allow_pickle=False) as file:
        buffer = file["indices"]
    if not set(buffer).issubset(data["train"]):
        raise ValueError("Replay buffer contains non-training samples")
    pair = buffer[np.isin(data["y"][buffer], [2, 3])]
    specialist = HistGradientBoostingClassifier(**TREE_CONFIG, random_state=checkpoint["seed"])
    specialist.fit(data["x"][pair], data["y"][pair])

    val, test = data["val"], data["test"]
    with torch.inference_mode():
        val_logits = model(torch.from_numpy(data["x"][val])).numpy()
    margin, _ = select_offsets(val_logits, data["y"][val])
    validation = pair_scores(data["x"][val], val_logits, specialist, margin)
    weight, offset = select_blend(validation, data["y"][val])
    with torch.inference_mode():
        test_logits = model(torch.from_numpy(data["x"][test])).numpy()
    testing = pair_scores(data["x"][test], test_logits, specialist, margin)
    output.mkdir(parents=True)
    joblib.dump(specialist, output / "specialist.joblib")
    save_json(output / "settings.json", {"dataset_id": dataset_id, "alert_margin": margin,
              "specialist_weight": weight, "specialist_offset": offset, "train_ids": data["ids"][pair].tolist()})
    rows = []
    for split, indices, states in [("val", val, validation), ("test", test, testing)]:
        labels = data["y"][indices]
        for rule, predictions in [("alert_margin", states[0]),
                                  ("pair_specialist", predict_pair(states, weight, offset))]:
            metrics, matrix = classification_metrics(labels, predictions, len(CLASSES))
            metrics.pop("support")
            rows.append({"seed": checkpoint["seed"], "split": split, "rule": rule,
                         "alert_margin": margin, "specialist_weight": weight, "specialist_offset": offset,
                         "attack_detection": float((predictions[labels != 0] != 0).mean()), **metrics})
            save_json(output / f"{rule}_{split}_confusion.json", {"classes": CLASSES, "matrix": matrix})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.experiment / "protocol.json").read_text(encoding="utf-8"))
    output = args.experiment / "specialist"
    output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    results = []
    with threadpool_limits(limits=2):
        for split_seed in protocol["split_seeds"]:
            split_root = args.experiment / f"split_{split_seed}"
            dataset_path = split_root / "processed/dataset.npz"
            metadata = json.loads((split_root / "processed/metadata.json").read_text(encoding="utf-8"))
            if file_sha256(dataset_path) != metadata["dataset_id"]:
                raise ValueError("Dataset hash differs from preparation metadata")
            with np.load(dataset_path, allow_pickle=False) as dataset:
                data = {key: dataset[key] for key in ("x", "y", "ids", "train", "val", "test")}
            for seed in protocol["configuration"]["seeds"]:
                run = f"er_b2000_s{seed}"
                rows = evaluate(data, split_root / "runs" / run, metadata["dataset_id"],
                                output / f"split_{split_seed}" / run)
                results.extend({"split_seed": split_seed, **row} for row in rows)
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    save_json(output / "protocol.json", {"tree_config": TREE_CONFIG, "weights": WEIGHTS,
              "offsets": OFFSETS.tolist(), "max_validation_dos_recall_drop": MAX_DOS_RECALL_DROP,
              "source_sha256": file_sha256(Path(__file__))})
    print(f"Completed {len(results) // 4} pair evaluations. Results at {output}")


if __name__ == "__main__":
    main()
