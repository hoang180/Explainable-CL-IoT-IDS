"""Repeat the experiment on new stratified splits of the saved raw feature rows."""
import argparse
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from src.data import fit_pipeline, save_json, stratified_split, transform
from src.model import MLP
from src.protocol import CLASSES, audit_splits, class_forgetting, file_sha256
from src.train import classification_metrics, run


METHODS = [("finetune", 0), ("er", 2000), ("er_balanced", 2000), ("joint", 0)]
DECISION_GRID = np.linspace(0, 2, 41)
MAX_ATTACK_RECALL_DROP = .01
MAX_RECON_RECALL_DROP = .03
MAX_DOS_RECALL_DROP = .02


def row_keys(values):
    rows = np.array(values, dtype=np.float32, order="C", copy=True)
    rows[rows == 0] = 0
    rows[np.isnan(rows)] = np.nan
    return rows.view(np.dtype((np.void, rows.shape[1] * rows.itemsize))).ravel()


def unique_input_rows(raw, labels):
    _, first, group = np.unique(row_keys(raw), return_index=True, return_inverse=True)
    conflicts = np.unique(group[labels != labels[first[group]]])
    return np.sort(first[~np.isin(np.arange(len(first)), conflicts)])


def prepare_split(source, metadata, seed, directory):
    labels = source["y"]
    train, val, test = stratified_split(labels, seed)
    raw = pd.DataFrame(source["raw"], columns=metadata["features"])
    pipeline = fit_pipeline(raw, train[labels[train] < 2])
    x = transform(raw, pipeline)
    keys = row_keys(x)
    splits = {"train": train, "val": val, "test": test}
    for left, right in [(train, val), (train, test), (val, test)]:
        if np.intersect1d(keys[left], keys[right]).size:
            raise ValueError(f"Identical model inputs occur across partitions for split {seed}")
    rng = np.random.default_rng(seed)
    background = np.concatenate([
        rng.permutation(train[labels[train] == cls])[:50] for cls in (0, 1)
    ])
    audit_splits(train, val, test, background, labels)
    data = {"raw": raw[pipeline["features"]].to_numpy(dtype=np.float64), "x": x,
            "ids": source["ids"], "y": labels, "background": background, **splits}
    directory.mkdir(parents=True)
    dataset_path = directory / "dataset.npz"
    np.savez_compressed(dataset_path, **data)
    pipeline["dataset_id"] = file_sha256(dataset_path)
    joblib.dump(pipeline, directory / "pipeline.joblib")
    experiment = {"dataset_id": pipeline["dataset_id"], "features": pipeline["features"],
                  "synthetic": metadata["synthetic"], "source_dataset_id": metadata["dataset_id"],
                  "split_seed": seed, "class_names": CLASSES,
                  "split_counts": {name: np.bincount(labels[idx], minlength=len(CLASSES)).tolist()
                                   for name, idx in splits.items()},
                  "identical_model_inputs_across_splits": 0}
    save_json(directory / "metadata.json", experiment)
    return data, experiment


def decide(logits, alert_margin=0., ddos_shift=0.):
    attack = 1 + logits[:, 1:].argmax(axis=1)
    margin = logits[np.arange(len(logits)), attack] - logits[:, 0]
    prediction = np.where(margin > alert_margin, attack, 0)
    pair = (prediction == 2) | (prediction == 3)
    prediction[pair] = np.where(logits[pair, 3] - logits[pair, 2] + ddos_shift > 0, 3, 2)
    return prediction


def select_offsets(logits, labels):
    original = decide(logits)
    attack, recon, dos, ddos = labels != 0, labels == 1, labels == 2, labels == 3
    attack_floor = (original[attack] != 0).mean() - MAX_ATTACK_RECALL_DROP
    recon_floor = (original[recon] == 1).mean() - MAX_RECON_RECALL_DROP
    margin = 0.
    for candidate in DECISION_GRID[1:]:
        predicted = decide(logits, alert_margin=candidate)
        if ((predicted[attack] != 0).mean() < attack_floor - 1e-12 or
                (predicted[recon] == 1).mean() < recon_floor - 1e-12):
            break
        margin = float(candidate)

    gated = decide(logits, alert_margin=margin)
    dos_recall = (gated[dos] == 2).mean()
    best_pair_recall = (dos_recall + (gated[ddos] == 3).mean()) / 2
    shift = 0.
    for candidate in DECISION_GRID[1:]:
        predicted = decide(logits, margin, candidate)
        candidate_dos_recall = (predicted[dos] == 2).mean()
        if candidate_dos_recall < dos_recall - MAX_DOS_RECALL_DROP - 1e-12:
            break
        pair_recall = (candidate_dos_recall + (predicted[ddos] == 3).mean()) / 2
        if pair_recall > best_pair_recall + 1e-12:
            shift, best_pair_recall = float(candidate), pair_recall
    return margin, shift


@torch.inference_mode()
def evaluate_offsets(data, checkpoint_path, dataset_id):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["dataset_id"] != dataset_id or checkpoint["seen"] != len(CLASSES):
        raise ValueError("Expected a matching final checkpoint")
    model = MLP(len(checkpoint["features"]), checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    val, test = data["val"], data["test"]
    val_logits = model(torch.from_numpy(data["x"][val])).numpy()
    margin, shift = select_offsets(val_logits, data["y"][val])
    test_logits = model(torch.from_numpy(data["x"][test])).numpy()
    results = []
    for rule, alert_margin, ddos_shift in [("argmax", 0., 0.), ("alert_margin", margin, 0.),
                                          ("alert_margin_ddos_shift", margin, shift)]:
        for split, labels, logits in [("val", data["y"][val], val_logits),
                                      ("test", data["y"][test], test_logits)]:
            predictions = decide(logits, alert_margin, ddos_shift)
            result, matrix = classification_metrics(labels, predictions, len(CLASSES))
            result.pop("support")
            results.append({"rule": rule, "split": split, "alert_margin": alert_margin,
                            "ddos_shift": ddos_shift, **result,
                            "attack_detection": float((predictions[labels != 0] != 0).mean())})
            save_json(checkpoint_path.parent / f"decision_{rule}_{split}.json",
                      {"classes": CLASSES, "matrix": matrix})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Original processed data directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/default.json"), type=Path)
    parser.add_argument("--split-seeds", default=[2027, 2028], nargs="+", type=int)
    args = parser.parse_args()
    if len(set(args.split_seeds)) != len(args.split_seeds):
        parser.error("Split seeds must be distinct")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg["device"] = "cpu"
    torch.set_num_threads(cfg["threads"])
    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    dataset_path = args.data / "dataset.npz"
    if file_sha256(dataset_path) != metadata["dataset_id"]:
        raise ValueError("Source dataset hash differs from saved metadata")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        keep = unique_input_rows(dataset["raw"], dataset["y"])
        removed = np.setdiff1d(np.arange(len(dataset["y"])), keep)
        source = {key: dataset[key][keep] for key in ("raw", "y", "ids")}
        removed_ids = dataset["ids"][removed].tolist()

    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    save_json(args.out / "protocol.json", {"configuration": cfg, "split_seeds": args.split_seeds,
              "source_dataset_id": metadata["dataset_id"], "removed_ids": removed_ids,
              "methods": METHODS, "decision_grid": DECISION_GRID.tolist(),
              "max_validation_attack_recall_drop": MAX_ATTACK_RECALL_DROP,
              "max_validation_recon_recall_drop": MAX_RECON_RECALL_DROP,
              "max_validation_dos_recall_drop": MAX_DOS_RECALL_DROP,
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "torch": str(torch.__version__), "numpy": np.__version__,
                              "sklearn": sklearn.__version__, "pandas": pd.__version__},
              "source_hashes": {name: file_sha256(root / name) for name in (
                  "src/data.py", "src/train.py", "src/model.py", "src/protocol.py", "src/replay.py",
                  "scripts/check_robustness.py")}})
    evaluations, decisions, final = [], [], []
    for split_seed in args.split_seeds:
        print(f"Split {split_seed}: {len(keep)} rows after dropping {len(removed)}", flush=True)
        split_root = args.out / f"split_{split_seed}"
        data, experiment = prepare_split(source, metadata, split_seed, split_root / "processed")
        runs = split_root / "runs"
        for seed in cfg["seeds"]:
            for method, capacity in METHODS:
                records = run(data, experiment, cfg, seed, method, capacity, runs)
                evaluations.extend({"split_seed": split_seed, **record} for record in records)
                forgetting = None if method == "joint" else class_forgetting(records)
                final.append({"split_seed": split_seed, **records[-1], "forgetting": forgetting})
                if method in {"er", "er_balanced"}:
                    checkpoint = runs / f"{method}_b{capacity}_s{seed}" / "T4.pt"
                    decisions.extend({"split_seed": split_seed, "seed": seed, "method": method, **row}
                                     for row in evaluate_offsets(data, checkpoint, experiment["dataset_id"]))
        pd.DataFrame(evaluations).to_csv(args.out / "task_metrics.csv", index=False)
        pd.DataFrame(decisions).to_csv(args.out / "decision_metrics.csv", index=False)
        pd.DataFrame(final).to_csv(args.out / "final_metrics.csv", index=False)

    metrics = ["macro_f1", "benign_false_alarm_rate", "forgetting", *[f"recall_{c}" for c in CLASSES]]
    pd.DataFrame(final).groupby(["split_seed", "method"])[metrics].mean().to_csv(args.out / "split_means.csv")
    print(f"Completed {len(final)} runs. Results at {args.out}")


if __name__ == "__main__":
    main()
