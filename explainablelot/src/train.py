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

from .cl_methods import EWCState, estimate_memory_bytes, freeze_teacher, kd_loss
from .data import CLASSES, TASKS, save_json
from .model import MLP, build_model, count_parameters
from .replay import sample_class_balanced, update_buffer, update_derpp_buffer, update_reservoir_buffer
from .protocol import audit_splits, class_forgetting, file_sha256


def _resolve_seen_classes(seen, seen_classes=None):
    if seen_classes is None:
        return list(range(seen))
    return list(seen_classes)


def predict(model, x, ids, seen, device, batch=1024, seen_classes=None):
    model.eval()
    classes = _resolve_seen_classes(seen, seen_classes)
    is_prefix = classes == list(range(len(classes)))
    result = []
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            inputs = torch.as_tensor(x[ids[start:start+batch]], device=device)
            logits = model(inputs)
            if is_prefix:
                preds = logits[:, :len(classes)].argmax(1).cpu().tolist()
            else:
                local_preds = logits[:, classes].argmax(1).cpu().tolist()
                preds = [classes[i] for i in local_preds]
            result.extend(preds)
    return np.asarray(result, dtype=np.int64)


def evaluate(model, data, split, seen, device, seen_classes=None, subset_ids=None):
    classes = _resolve_seen_classes(seen, seen_classes)
    if subset_ids is not None:
        ids = np.asarray(subset_ids, dtype=np.int64)
    else:
        pool = data[split]
        if classes == list(range(len(classes))):
            ids = pool[data["y"][pool] < len(classes)]
        else:
            ids = pool[np.isin(data["y"][pool], classes)]
    actual = data["y"][ids]
    pred = predict(model, data["x"], ids, len(classes), device,
                   seen_classes=None if classes == list(range(len(classes))) else classes)
    return classification_metrics(actual, pred, len(classes), seen_classes=classes)


def classification_metrics(actual, pred, seen, seen_classes=None):
    classes = _resolve_seen_classes(seen, seen_classes)
    recalls = recall_score(actual, pred, labels=classes, average=None, zero_division=0)
    benign_mask = actual == 0
    far = float(np.mean(pred[benign_mask] != 0)) if np.any(benign_mask) else float("nan")
    result = {"macro_f1": float(f1_score(actual, pred, labels=classes, average="macro", zero_division=0)),
              "benign_false_alarm_rate": far,
              "support": np.bincount(actual, minlength=len(CLASSES)).tolist()}
    result.update({f"recall_{CLASSES[c]}": float(recalls[i]) for i, c in enumerate(classes)})
    return result, confusion_matrix(actual, pred, labels=classes).tolist()


def collect_logits(model, x, ids, device, batch=1024):
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            inputs = torch.as_tensor(x[ids[start:start+batch]], device=device)
            chunks.append(model(inputs).cpu().numpy())
    if not chunks:
        return np.empty((0, len(CLASSES)), dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def fit(model, optimizer, data, current, buffer, seen, cfg, rng, device, replay_rng=None,
        balance_replay=False, class_balanced_batch=False, derpp_state=None,
        derpp_alpha=0.2, derpp_beta=1.0, seen_classes=None, val_mode="all_seen",
        val_ids=None, ewc_state=None, ewc_lambda=100.0, teacher=None,
        old_classes=None, kd_lambda=1.0, kd_temp=2.0, grad_clip=None,
        use_cosine_lr=False):
    replay_rng = rng if replay_rng is None else replay_rng
    classes = _resolve_seen_classes(seen, seen_classes)
    is_prefix = classes == list(range(len(classes)))
    class_to_local = {c: i for i, c in enumerate(classes)}
    best_score, best_state, best_optimizer, stale, history = -1., None, None, 0, []
    updates = processed = 0
    start = time.perf_counter()
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.1)
        if use_cosine_lr else None
    )

    # For DER++, map buffer sample index -> position in derpp_state for O(1) lookup.
    derpp_pos = None
    if derpp_state is not None and len(derpp_state["indices"]) > 0:
        derpp_pos = {int(idx): i for i, idx in enumerate(derpp_state["indices"])}

    def select_logits_and_targets(raw_logits, raw_targets):
        if is_prefix:
            return raw_logits[:, :len(classes)], raw_targets
        mapped = torch.tensor([class_to_local[int(v)] for v in raw_targets.tolist()],
                              dtype=torch.long, device=device)
        return raw_logits[:, classes], mapped

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.
        order = rng.permutation(current)
        for start_idx in range(0, len(order), cfg["batch_size"]):
            current_batch = order[start_idx:start_idx+cfg["batch_size"]]
            idx = current_batch
            replay = np.array([], dtype=np.int64)
            if len(buffer):
                if class_balanced_batch:
                    replay = sample_class_balanced(buffer, data["y"], cfg["replay_batch_size"], replay_rng)
                else:
                    replay = replay_rng.choice(buffer, min(len(buffer), cfg["replay_batch_size"]), replace=False)
                idx = np.concatenate([idx, replay])
            inputs = torch.as_tensor(data["x"][idx], device=device)
            raw_target = torch.as_tensor(data["y"][idx], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            full_logits = model(inputs)
            logits, target = select_logits_and_targets(full_logits, raw_target)
            if derpp_pos is not None and len(replay):
                n_new = len(current_batch)
                new_loss = torch.nn.functional.cross_entropy(logits[:n_new], target[:n_new])
                replay_ce = torch.nn.functional.cross_entropy(logits[n_new:], target[n_new:])
                positions = np.array([derpp_pos[int(r)] for r in replay], dtype=np.int64)
                saved_logits = torch.as_tensor(derpp_state["logits"][positions], device=device)
                saved_mask = torch.as_tensor(derpp_state["mask"][positions], device=device)
                diff = (full_logits[n_new:] - saved_logits) * saved_mask.to(full_logits.dtype)
                denom = saved_mask.sum().clamp(min=1).to(full_logits.dtype)
                distill_loss = (diff * diff).sum() / denom
                loss = new_loss + derpp_beta * replay_ce + derpp_alpha * distill_loss
            elif (balance_replay or class_balanced_batch) and len(replay):
                # After T1, one new class competes with len(classes) - 1 replayed classes.
                per_sample = torch.nn.functional.cross_entropy(logits, target, reduction="none")
                new_loss = per_sample[:len(current_batch)].mean()
                old_loss = per_sample[len(current_batch):].mean()
                n_seen = len(classes)
                loss = (new_loss + (n_seen - 1) * old_loss) / n_seen
            else:
                loss = torch.nn.functional.cross_entropy(logits, target)

            if ewc_state is not None and ewc_state.active:
                loss = loss + float(ewc_lambda) * ewc_state.penalty(model)

            if teacher is not None and old_classes:
                with torch.no_grad():
                    teacher_logits = teacher(inputs)
                loss = loss + float(kd_lambda) * kd_loss(full_logits, teacher_logits, old_classes, temperature=kd_temp)

            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss; inspect feature ranges and preprocessing before continuing")
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            total_loss += loss.item() * len(idx)
            updates += 1
            processed += len(idx)
        if scheduler is not None:
            scheduler.step()

        if val_mode == "last_epoch":
            score = float(epoch + 1)
            history.append({"epoch": epoch+1, "val_macro_f1": None, "loss_sum": total_loss})
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            best_epoch = epoch + 1
            continue

        if val_ids is not None:
            metrics, _ = evaluate(model, data, "val", len(classes), device,
                                  seen_classes=classes, subset_ids=val_ids)
        elif is_prefix:
            metrics, _ = evaluate(model, data, "val", len(classes), device)
        else:
            metrics, _ = evaluate(model, data, "val", len(classes), device, seen_classes=classes)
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
            "epochs_run": len(history),
            "best_val_macro_f1": None if val_mode == "last_epoch" else best_score}, history


def run(data, metadata, cfg, seed, method, capacity, out, tasks=None,
        val_mode="all_seen", derpp_alpha=0.2, derpp_beta=1.0,
        buffer_strategy="random_balanced", arch="mlp", dropout=0.0,
        weight_decay=0.0, grad_clip=None, use_cosine_lr=False,
        ewc_lambda=100.0, kd_lambda=1.0, kd_temp=2.0, dir_name=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)
    replay_rng = np.random.default_rng(seed+1000)
    buffer_rng = np.random.default_rng(seed+2000)
    val_rng = np.random.default_rng(seed+3000)
    device = torch.device(cfg["device"])
    model = build_model(arch=arch, features=data["x"].shape[1], hidden=cfg["hidden"], dropout=dropout).to(device)
    num_params = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=float(weight_decay))
    directory = out / (dir_name if dir_name else f"{method}_b{capacity}_s{seed}")
    directory.mkdir(parents=True, exist_ok=False)
    buffer = np.array([], dtype=np.int64)
    reservoir_seen = 0
    derpp_state = None
    ewc_state = EWCState(gamma=1.0) if method == "ewc" else None
    teacher = None
    records = []
    schedule = [list(range(len(CLASSES)))] if method == "joint" else (TASKS if tasks is None else tasks)
    seen_classes = []
    for task, new_classes in enumerate(schedule, 1):
        old_classes = list(seen_classes)
        for c in new_classes:
            if c not in seen_classes:
                seen_classes.append(c)
        seen = len(seen_classes)
        is_prefix = seen_classes == list(range(seen))
        current = data["train"][np.isin(data["y"][data["train"]], new_classes)]

        # In strict_buffer mode, never touch old-class validation rows:
        # hold out 15% of the replay buffer per old class + current-task validation.
        fit_buffer = buffer
        fit_derpp = derpp_state
        val_ids = None
        if val_mode == "strict_buffer":
            cur_val = data["val"][np.isin(data["y"][data["val"]], new_classes)]
            if len(buffer):
                buf_val_parts, buf_train_parts = [], []
                for c in np.unique(data["y"][buffer]):
                    pool = buffer[data["y"][buffer] == c]
                    perm = val_rng.permutation(pool)
                    n_val = max(1, int(round(0.15 * len(perm)))) if len(perm) > 1 else 0
                    buf_val_parts.append(perm[:n_val])
                    buf_train_parts.append(perm[n_val:])
                buf_val = np.concatenate(buf_val_parts) if buf_val_parts else np.array([], dtype=np.int64)
                fit_buffer = np.concatenate(buf_train_parts) if buf_train_parts else np.array([], dtype=np.int64)
                val_ids = np.concatenate([cur_val, buf_val])
                if derpp_state is not None:
                    keep = np.isin(derpp_state["indices"], fit_buffer)
                    fit_derpp = {k: v[keep] for k, v in derpp_state.items()}
            else:
                val_ids = cur_val

        stats, history = fit(
            model, optimizer, data, current, fit_buffer, seen, cfg, rng, device, replay_rng,
            balance_replay=method == "er_balanced",
            class_balanced_batch=method in {"er_class_balanced", "derpp"},
            derpp_state=fit_derpp if method == "derpp" else None,
            derpp_alpha=derpp_alpha, derpp_beta=derpp_beta,
            seen_classes=None if is_prefix else seen_classes,
            val_mode=val_mode, val_ids=val_ids,
            ewc_state=ewc_state, ewc_lambda=ewc_lambda,
            teacher=teacher if method in {"lwf", "er_kd"} else None,
            old_classes=old_classes, kd_lambda=kd_lambda, kd_temp=kd_temp,
            grad_clip=grad_clip, use_cosine_lr=use_cosine_lr,
        )
        # Evaluate test after checkpoint selection; never used by fit.
        metrics, cm = evaluate(model, data, "test", seen, device,
                               seen_classes=None if is_prefix else seen_classes)
        task_number = 4 if method == "joint" else task
        checkpoint = directory / f"T{task_number}.pt"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "features": metadata["features"], "hidden": cfg["hidden"], "arch": arch,
                    "dropout": dropout, "seen": seen,
                    "seen_classes": list(seen_classes),
                    "method": method, "buffer_strategy": buffer_strategy,
                    "seed": seed, "capacity": capacity,
                    "dataset_id": metadata["dataset_id"],
                    "synthetic": metadata["synthetic"], "task": task_number}, checkpoint)
        if method in {"er", "er_balanced", "er_class_balanced", "er_kd"}:
            if buffer_strategy == "reservoir":
                buffer, reservoir_seen = update_reservoir_buffer(buffer, current, capacity, reservoir_seen, buffer_rng)
            else:
                buffer = update_buffer(buffer, current, data["y"], capacity, seen, buffer_rng,
                                       seen_classes=seen_classes, strategy=buffer_strategy,
                                       x=data["x"], model=model, device=device)
            assert set(buffer).issubset(set(data["train"]))
            np.savez(directory / f"buffer_T{task}.npz", indices=buffer, ids=data["ids"][buffer])
        elif method == "derpp":
            cur_logits = collect_logits(model, data["x"], current, device)
            cur_mask = np.zeros((len(current), len(CLASSES)), dtype=bool)
            cur_mask[:, seen_classes] = True
            derpp_state = update_derpp_buffer(
                derpp_state, current, cur_logits, cur_mask,
                data["y"], capacity, seen_classes, buffer_rng,
            )
            buffer = derpp_state["indices"]
            assert set(buffer).issubset(set(data["train"]))
            np.savez(directory / f"buffer_T{task}.npz", indices=buffer, ids=data["ids"][buffer],
                     logits=derpp_state["logits"], mask=derpp_state["mask"])
        if method == "ewc":
            ewc_state.consolidate(model, data["x"], data["y"], current, seen_classes, device)
        if method in {"lwf", "er_kd"}:
            teacher = freeze_teacher(model)
        save_json(directory / f"history_T{task_number}.json", history)
        save_json(directory / f"confusion_T{task_number}.json",
                  {"classes": [CLASSES[c] for c in seen_classes], "matrix": cm})
        # Warm-up + repeated inference timings, including batching and output transfer.
        bench = data["test"][np.isin(data["y"][data["test"]], seen_classes)][:1000]
        predict(model, data["x"], bench, seen, device, batch=128,
                seen_classes=None if is_prefix else seen_classes)
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(5):
            predict(model, data["x"], bench, seen, device, batch=128,
                    seen_classes=None if is_prefix else seen_classes)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency = (time.perf_counter()-begin)*1000/(len(bench)*5)
        mem = estimate_memory_bytes(num_params, data["x"].shape[1], len(buffer), method, n_classes=len(CLASSES))
        record = {"method": method, "arch": arch, "num_params": num_params,
                  "buffer": capacity, "buffer_actual": int(len(buffer)),
                  "buffer_strategy": buffer_strategy,
                  "seed": seed, "task": task_number,
                  "val_mode": val_mode,
                  "checkpoint_kb": round(checkpoint.stat().st_size / 1024.0, 2),
                  "memory_total_kb": mem["total_kb"],
                  "synthetic": metadata["synthetic"], **stats, **metrics,
                  "inference_ms_per_sample": latency, "timing_samples": len(bench),
                  "timing_batch_size": 128, "timing_repeats": 5}
        records.append(record)
        save_json(directory / "metrics.json", records)
        print(f"{directory.name} T{task_number}: macro-F1={metrics['macro_f1']:.4f}", flush=True)
    if method != "joint":
        # Class-wise max recall at any earlier valid checkpoint minus final recall.
        old_classes_final = [CLASSES[c] for task_cls in schedule[:-1] for c in task_cls]
        forgetting = class_forgetting(records, old_classes=old_classes_final)
        save_json(directory / "forgetting.json", {"class_recall_forgetting": float(forgetting),
                  "old_classes": old_classes_final, "definition": "mean(max earlier recall - T4 recall); negative means improvement"})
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
