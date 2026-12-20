import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from .data import CLASSES, TASKS, save_json
from .model import MLP
from .replay import update_buffer
from .protocol import audit_splits, class_forgetting, file_sha256


def predict(model, x, ids, seen, device, batch=1024):
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            inputs = torch.as_tensor(x[ids[start:start+batch]], device=device)
            result.extend(model(inputs)[:, :seen].argmax(1).cpu().tolist())
    return np.asarray(result, dtype=np.int64)


def evaluate(model, data, split, seen, device):
    ids = data[split][data["y"][data[split]] < seen]
    actual = data["y"][ids]
    pred = predict(model, data["x"], ids, seen, device)
    return classification_metrics(actual, pred, seen)


def classification_metrics(actual, pred, seen):
    recalls = recall_score(actual, pred, labels=list(range(seen)), average=None, zero_division=0)
    result = {"macro_f1": float(f1_score(actual, pred, labels=list(range(seen)), average="macro", zero_division=0)),
              "benign_false_alarm_rate": float(np.mean(pred[actual == 0] != 0)),
              "support": np.bincount(actual, minlength=5).tolist()}
    result.update({f"recall_{CLASSES[c]}": float(recalls[c]) for c in range(seen)})
    return result, confusion_matrix(actual, pred, labels=list(range(seen))).tolist()


def fit(model, optimizer, data, current, buffer, seen, cfg, rng, device, replay_rng=None,
        balance_replay=False):
    replay_rng = rng if replay_rng is None else replay_rng
    best_score, best_state, stale, history = -1., None, 0, []
    updates = processed = 0
    start = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.
        order = rng.permutation(current)
        for start_idx in range(0, len(order), cfg["batch_size"]):
            current_batch = order[start_idx:start_idx+cfg["batch_size"]]
            idx = current_batch
            if len(buffer):
                replay = replay_rng.choice(buffer, min(len(buffer), cfg["replay_batch_size"]), replace=False)
                idx = np.concatenate([idx, replay])
            inputs = torch.as_tensor(data["x"][idx], device=device)
            target = torch.as_tensor(data["y"][idx], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)[:, :seen]
            if balance_replay and len(buffer):
                # After T1, one new class competes with seen - 1 replayed classes.
                per_sample = torch.nn.functional.cross_entropy(logits, target, reduction="none")
                new_loss = per_sample[:len(current_batch)].mean()
                old_loss = per_sample[len(current_batch):].mean()
                loss = (new_loss + (seen - 1) * old_loss) / seen
            else:
                loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss; inspect feature ranges and preprocessing before continuing")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
            updates += 1
            processed += len(idx)
        metrics, _ = evaluate(model, data, "val", seen, device)
        score = metrics["macro_f1"]
        history.append({"epoch": epoch+1, "val_macro_f1": score, "loss_sum": total_loss})
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            best_epoch, stale = epoch+1, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {"train_seconds": time.perf_counter()-start, "updates": updates,
            "samples_processed": processed, "best_epoch": best_epoch,
            "epochs_run": len(history), "best_val_macro_f1": best_score}, history


def run(data, metadata, cfg, seed, method, capacity, out):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    replay_rng = np.random.default_rng(seed+1000)
    buffer_rng = np.random.default_rng(seed+2000)
    device = torch.device(cfg["device"])
    model = MLP(data["x"].shape[1], cfg["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    directory = out / f"{method}_b{capacity}_s{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    buffer = np.array([], dtype=np.int64)
    records = []
    tasks = [list(range(5))] if method == "joint" else TASKS
    for task, new_classes in enumerate(tasks, 1):
        seen = max(new_classes)+1
        current = data["train"][np.isin(data["y"][data["train"]], new_classes)]
        stats, history = fit(model, optimizer, data, current, buffer, seen, cfg, rng, device, replay_rng,
                             balance_replay=method == "er_balanced")
        # Evaluate test after checkpoint selection; never used by fit.
        metrics, cm = evaluate(model, data, "test", seen, device)
        task_number = 4 if method == "joint" else task
        checkpoint = directory / f"T{task_number}.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "features": metadata["features"], "hidden": cfg["hidden"], "seen": seen,
                    "method": method, "seed": seed, "capacity": capacity,
                    "dataset_id": metadata["dataset_id"],
                    "synthetic": metadata["synthetic"], "task": task_number}, checkpoint)
        if method in {"er", "er_balanced"}:
            buffer = update_buffer(buffer, current, data["y"], capacity, seen, buffer_rng)
            assert set(buffer).issubset(set(data["train"]))
            np.savez(directory / f"buffer_T{task}.npz", indices=buffer, ids=data["ids"][buffer])
        save_json(directory / f"history_T{task_number}.json", history)
        save_json(directory / f"confusion_T{task_number}.json", {"classes": CLASSES[:seen], "matrix": cm})
        # Warm-up + repeated inference timings, including batching and output transfer.
        bench = data["test"][data["y"][data["test"]] < seen][:1000]
        predict(model, data["x"], bench, seen, device, batch=128)
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(5):
            predict(model, data["x"], bench, seen, device, batch=128)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency = (time.perf_counter()-begin)*1000/(len(bench)*5)
        record = {"method": method, "buffer": capacity, "seed": seed, "task": task_number,
                  "synthetic": metadata["synthetic"], **stats, **metrics,
                  "inference_ms_per_sample": latency, "timing_samples": len(bench),
                  "timing_batch_size": 128, "timing_repeats": 5}
        records.append(record)
        save_json(directory / "metrics.json", records)
        print(f"{directory.name} T{task_number}: macro-F1={metrics['macro_f1']:.4f}", flush=True)
    if method != "joint":
        # Class-wise max recall at any earlier valid checkpoint minus final recall.
        forgetting = class_forgetting(records)
        save_json(directory / "forgetting.json", {"class_recall_forgetting": float(forgetting),
                  "old_classes": CLASSES[:4], "definition": "mean(max earlier recall - T4 recall); negative means improvement"})
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/default.json")
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if any(cfg[k] <= 0 for k in ["epochs", "patience", "batch_size", "replay_batch_size", "lr", "threads"]):
        p.error("Training parameters must be positive")
    if not cfg["seeds"] or not cfg["buffers"] or any(b <= 0 for b in cfg["buffers"]):
        p.error("Need seeds and positive buffer sizes")
    torch.set_num_threads(cfg["threads"])
    directory = Path(args.data)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if file_sha256(directory / "dataset.npz") != metadata["dataset_id"]:
        raise ValueError("Dataset hash differs from preparation metadata")
    with np.load(directory / "dataset.npz", allow_pickle=False) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    audit_splits(data["train"], data["val"], data["test"], data["background"], data["y"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "config.json", cfg)
    import importlib.metadata
    save_json(out / "environment.json", {"python": platform.python_version(), "platform": platform.platform(),
              "processor": platform.processor(), "device": cfg["device"],
              "gpu": torch.cuda.get_device_name(0) if cfg["device"].startswith("cuda") else None,
              "packages": {name: importlib.metadata.version(name) for name in ["torch", "numpy", "pandas", "scikit-learn", "shap", "matplotlib"]},
              "data_directory": str(directory.resolve()), "data_metadata": metadata})
    code_root = Path(__file__).resolve().parents[1]
    save_json(out / "source_hashes.json", {str(path.relative_to(code_root)): file_sha256(path)
              for folder in ["src", "scripts", "configs"] for path in sorted((code_root/folder).glob("*"))
              if path.is_file() and path.suffix in [".py", ".json"]})
    all_records = []
    for seed in cfg["seeds"]:
        for method, capacity in [("finetune", 0), ("joint", 0)] + [("er", b) for b in cfg["buffers"]]:
            all_records.extend(run(data, metadata, cfg, seed, method, capacity, out))
            pd.DataFrame(all_records).to_csv(out / "metrics.csv", index=False)
    print(f"Saved experiments to {out}")


if __name__ == "__main__":
    main()
