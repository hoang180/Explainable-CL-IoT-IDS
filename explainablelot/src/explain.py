"""SHAP expected gradients on fixed train-T1 background, plus CSV inference."""
import argparse
import json
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

from .data import CLASSES, save_json, transform
from .model import MLP, SeenProbabilities
from .protocol import file_sha256


def load_model(path, pipeline):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["features"] != pipeline["features"]:
        raise ValueError("Checkpoint and preprocessing feature schemas differ")
    if checkpoint["dataset_id"] != pipeline["dataset_id"]:
        raise ValueError("Checkpoint and preprocessing come from different datasets")
    model = MLP(len(pipeline["features"]), checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return SeenProbabilities(model, checkpoint["seen"]).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv", help="Optional unlabeled CSV; otherwise use a fixed test subset")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--ids", help="JSON array of dataset row IDs, for comparisons across checkpoints")
    parser.add_argument("--target", choices=CLASSES, help="Fixed output class for checkpoint comparisons")
    parser.add_argument("--nsamples", type=int, default=200)
    args = parser.parse_args()
    if args.samples < 1 or args.nsamples < 1:
        parser.error("samples and nsamples must be positive")
    if args.csv and args.ids:
        parser.error("--csv and --ids are mutually exclusive")
    data_dir = Path(args.data)
    pipeline = joblib.load(data_dir / "pipeline.joblib")
    if file_sha256(data_dir / "dataset.npz") != pipeline["dataset_id"]:
        raise ValueError("Dataset differs from saved preprocessing")
    model, checkpoint = load_model(args.checkpoint, pipeline)
    seen = checkpoint["seen"]
    target = CLASSES.index(args.target) if args.target else None
    if target is not None and target >= seen:
        parser.error("Cannot explain a class not yet learned by this checkpoint")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(data_dir / "dataset.npz", allow_pickle=False) as data:
        background = data["x"][data["background"]]
        background_ids = data["ids"][data["background"]].tolist()
        if args.csv:
            raw = pd.read_csv(args.csv)
            raw.columns = raw.columns.str.strip()
            raw = raw.iloc[:args.samples].copy()
            x = transform(raw, pipeline)
            ids = [f"csv:{i}" for i in range(len(raw))]
            actual = [None]*len(raw)
            raw_values = raw[pipeline["features"]].to_numpy()
        else:
            if args.ids:
                requested = json.loads(Path(args.ids).read_text(encoding="utf-8"))
                lookup = {row: i for i, row in enumerate(data["ids"])}
                selected = np.array([lookup[row] for row in requested], dtype=np.int64)
                if not set(selected).issubset(set(data["test"])):
                    raise ValueError("Explanations must use held-out test samples")
                if np.any(data["y"][selected] >= seen):
                    raise ValueError("Requested rows contain classes not yet learned")
            else:
                candidates = data["test"][data["y"][data["test"]] < seen]
                # Balanced, deterministic test subset, identical for equivalent checkpoints.
                groups = [candidates[data["y"][candidates] == c] for c in range(seen)]
                selected = np.array([g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][:args.samples])
            x = data["x"][selected]
            ids = data["ids"][selected].tolist()
            actual = data["y"][selected].tolist()
            raw_values = data["raw"][selected]
    if not len(x):
        raise ValueError("No samples to explain")
    torch.manual_seed(2026)
    np.random.seed(2026)
    with torch.no_grad():
        probabilities = model(torch.as_tensor(x)).numpy()
    predicted = probabilities.argmax(1)
    explainer = shap.GradientExplainer(model, torch.as_tensor(background))
    begin = time.perf_counter()
    values = explainer.shap_values(torch.as_tensor(x), nsamples=args.nsamples, rseed=2026)
    elapsed = time.perf_counter()-begin
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.shape != (len(x), x.shape[1], seen):
        raise ValueError(f"Unexpected SHAP shape {values.shape}")
    np.savez_compressed(out / "shap_values.npz", values=values, probabilities=probabilities, x=x)
    save_json(out / "sample_ids.json", ids)
    records = []
    for i in range(len(x)):
        output = int(predicted[i]) if target is None else target
        contribution = values[i, :, output]
        strongest = np.argsort(np.abs(contribution))[-3:][::-1]
        truth = actual[i]
        category = "unlabeled" if truth is None else (
            "benign_correct" if truth == 0 and predicted[i] == 0 else
            "false_alarm" if truth == 0 else "missed_attack" if predicted[i] == 0 else
            "attack_correct" if predicted[i] == truth else "attack_misclassified")
        records.append({"id": ids[i], "actual": None if truth is None else CLASSES[truth],
                        "predicted": CLASSES[predicted[i]], "category": category,
                        "explained_class": CLASSES[output], "uncalibrated_probability": float(probabilities[i, output]),
                        "top_features": [{"feature": pipeline["features"][j],
                                          "raw_value": None if pd.isna(raw_values[i, j]) else str(raw_values[i, j]),
                                          "contribution": float(contribution[j])} for j in strongest]})
    save_json(out / "predictions.json", records)
    # One representative per observed category, then fill to five examples.
    chosen, categories = [], set()
    for i, record in enumerate(records):
        if record["category"] not in categories:
            chosen.append(i)
            categories.add(record["category"])
    chosen = (chosen + [i for i in range(len(records)) if i not in chosen])[:5]
    for i in chosen:
        output = CLASSES.index(records[i]["explained_class"])
        contribution = values[i, :, output]
        order = np.argsort(np.abs(contribution))[-10:]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh([pipeline["features"][j] for j in order], contribution[order],
                color=["#d95f02" if contribution[j] > 0 else "#1b9e77" for j in order])
        ax.set_title(f"{records[i]['category']} | true={records[i]['actual']} | predicted={records[i]['predicted']}\nExplained: {CLASSES[output]}, p={probabilities[i, output]:.3f} (uncalibrated)")
        ax.set_xlabel("Expected gradients contribution to probability; fixed train-T1 background")
        fig.tight_layout()
        fig.savefig(out / f"example_{i}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, seen, figsize=(5*seen, 5), squeeze=False)
    for c in range(seen):
        importance = np.abs(values[:, :, c]).mean(axis=0)
        order = np.argsort(importance)[-10:]
        axes[0, c].barh([pipeline["features"][j] for j in order], importance[order])
        axes[0, c].set_title(f"Output {CLASSES[c]}")
    fig.suptitle("Mean |expected gradients| over explained subset; fixed Benign/Recon T1 background")
    fig.tight_layout()
    fig.savefig(out / "global_by_output_class.png", dpi=150)
    plt.close(fig)
    save_json(out / "explanation_metadata.json", {
        "checkpoint": str(Path(args.checkpoint).resolve()), "synthetic": checkpoint["synthetic"],
        "background_ids": background_ids, "background_classes": CLASSES[:2],
        "seconds": elapsed, "samples": len(x), "nsamples": args.nsamples, "device": "cpu",
        "categories_observed": sorted(categories), "target": args.target,
        "limitations": "Expected gradients approximate SHAP; fixed train-T1 Benign/Recon reference. Uncalibrated probabilities, no causal claim. Compare checkpoints with same IDs, target and background; use F1/recall to assess forgetting."
    })
    print(f"Saved predictions and explanations to {out}")


if __name__ == "__main__":
    main()
