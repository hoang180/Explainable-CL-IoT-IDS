"""Comprehensive Classification, IDS, Continual Learning (BWT/AIA/Stability/Plasticity),
Threshold Trade-off, and Statistical Analysis metrics for Member 3.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from .calibration import evaluate_calibration, softmax_np
from .protocol import CLASSES, TASKS


def full_classification_and_ids_metrics(actual, pred, probs=None, classes=None):
    """Compute unified Classification + IDS metrics on held-out evaluation data."""
    actual = np.asarray(actual, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    lbls = list(range(len(CLASSES))) if classes is None else list(classes)

    cm = confusion_matrix(actual, pred, labels=lbls)
    per_prec = precision_score(actual, pred, labels=lbls, average=None, zero_division=0)
    per_rec = recall_score(actual, pred, labels=lbls, average=None, zero_division=0)
    per_f1 = f1_score(actual, pred, labels=lbls, average=None, zero_division=0)

    # Binary IDS view: class 0 = Benign, classes >= 1 = Attack
    y_bin = (actual != 0).astype(np.int64)
    p_bin = (pred != 0).astype(np.int64)
    benign_mask = actual == 0
    attack_mask = actual != 0
    fpr = float(np.mean(p_bin[benign_mask] == 1)) if np.any(benign_mask) else float("nan")
    fnr = float(np.mean(p_bin[attack_mask] == 0)) if np.any(attack_mask) else float("nan")
    adr = 1.0 - fnr if np.isfinite(fnr) else float("nan")
    att_prec = float(precision_score(y_bin, p_bin, zero_division=0))
    fa_per_10k = fpr * 10000.0 if np.isfinite(fpr) else float("nan")

    roc_auc = float("nan")
    pr_auc = float("nan")
    if probs is not None and len(np.unique(y_bin)) == 2:
        attack_score = 1.0 - np.asarray(probs, dtype=np.float64)[:, 0]
        roc_auc = float(roc_auc_score(y_bin, attack_score))
        pr_auc = float(average_precision_score(y_bin, attack_score))

    res = {
        "accuracy": float(accuracy_score(actual, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, pred)),
        "macro_f1": float(f1_score(actual, pred, labels=lbls, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, pred, labels=lbls, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(actual, pred, labels=lbls, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(actual, pred, labels=lbls, average="macro", zero_division=0)),
        "fpr_benign": fpr,
        "fnr_attack": fnr,
        "attack_detection_rate": adr,
        "attack_precision": att_prec,
        "roc_auc_attack": roc_auc,
        "pr_auc_attack": pr_auc,
        "false_alarms_per_10k_benign": fa_per_10k,
        "false_alarm_count": int(np.sum((actual == 0) & (pred != 0))),
        "missed_attack_count": int(np.sum((actual != 0) & (pred == 0))),
        "confusion_matrix": cm.tolist(),
    }
    for i, c in enumerate(lbls):
        name = CLASSES[c]
        res[f"precision_{name}"] = float(per_prec[i])
        res[f"recall_{name}"] = float(per_rec[i])
        res[f"f1_{name}"] = float(per_f1[i])
    return res


def continual_learning_matrix_metrics(task_models, x_test, y_test, schedule=None, device=None):
    """Evaluate T1..T4 checkpoints to compute exact R_{i,j} task accuracy matrix,
    BWT, Average Incremental Accuracy (AIA), Stability, Plasticity, and Class Forgetting.

    task_models: list of (model, seen_classes) for tasks 1..T.
    """
    schedule = TASKS if schedule is None else schedule
    device = torch.device("cpu") if device is None else device
    n_tasks = len(task_models)
    r_matrix = np.full((n_tasks, n_tasks), np.nan, dtype=np.float64)
    inc_accs = []
    class_recalls_by_task = []

    for i, (model, seen_classes) in enumerate(task_models):
        model.eval()
        seen = list(seen_classes)
        with torch.no_grad():
            logits = model(torch.as_tensor(x_test, dtype=torch.float32, device=device)).cpu().numpy()
        local_preds = logits[:, seen].argmax(axis=1)
        preds = np.array([seen[p] for p in local_preds], dtype=np.int64)

        # Average incremental accuracy over all classes seen up to task i
        seen_mask = np.isin(y_test, seen)
        inc_accs.append(float(np.mean(preds[seen_mask] == y_test[seen_mask])))

        # Per-class recall for forgetting
        rec_map = {}
        for c in seen:
            cmask = y_test == c
            rec_map[c] = float(np.mean(preds[cmask] == c)) if np.any(cmask) else float("nan")
        class_recalls_by_task.append(rec_map)

        # R_{i, j}: accuracy on task j's classes after learning task i
        for j in range(i + 1):
            t_classes = schedule[j]
            t_mask = np.isin(y_test, t_classes)
            r_matrix[i, j] = float(np.mean(preds[t_mask] == y_test[t_mask]))

    bwt = float(np.mean([r_matrix[n_tasks - 1, j] - r_matrix[j, j] for j in range(n_tasks - 1)]))
    aia = float(np.mean(inc_accs))
    stability = float(np.mean([r_matrix[n_tasks - 1, j] for j in range(n_tasks - 1)]))
    plasticity = float(np.mean([r_matrix[j, j] for j in range(n_tasks)]))

    old_classes = [c for grp in schedule[:-1] for c in grp]
    forgetting_vals = []
    for c in old_classes:
        prev = [rec[c] for rec in class_recalls_by_task[:-1] if c in rec]
        forgetting_vals.append(max(prev) - class_recalls_by_task[-1][c])
    class_forgetting = float(np.mean(forgetting_vals))

    return {
        "r_matrix": r_matrix.tolist(),
        "incremental_accuracies": inc_accs,
        "average_incremental_accuracy": aia,
        "bwt": bwt,
        "stability": stability,
        "plasticity": plasticity,
        "class_recall_forgetting": class_forgetting,
        "fwt_note": "Undefined in masked-head CIL (unseen class logits are masked out; no zero-shot head).",
    }


def select_calibrated_alert_threshold(val_logits, val_labels, max_adr_drop=0.01):
    """Fit temperature on validation and select attack probability threshold on validation only.

    Rule: predict Attack (argmax over classes 1..4) iff P_cal(Attack) = 1 - P_cal(Benign) >= tau,
    else Benign. Selects highest tau (lowest FAR) whose validation ADR drops by at most max_adr_drop.
    """
    val_labels = np.asarray(val_labels, dtype=np.int64)
    cal = evaluate_calibration(val_logits, val_labels, val_logits, val_labels)
    temp = cal["temperature"]
    val_probs = softmax_np(val_logits, temperature=temp)
    base_pred = val_probs.argmax(axis=1)
    att_mask = val_labels != 0
    base_adr = float(np.mean(base_pred[att_mask] != 0))
    adr_floor = base_adr - float(max_adr_drop)

    p_attack = 1.0 - val_probs[:, 0]
    best_tau = 0.5
    best_far = float(np.mean(base_pred[val_labels == 0] != 0))
    for tau in np.linspace(0.50, 0.95, 46):
        pred = np.where(p_attack >= tau, 1 + val_probs[:, 1:].argmax(axis=1), 0)
        adr = float(np.mean(pred[att_mask] != 0))
        far = float(np.mean(pred[val_labels == 0] != 0))
        if adr >= adr_floor - 1e-12 and far <= best_far + 1e-12:
            best_far = far
            best_tau = float(tau)
    return temp, best_tau


def apply_calibrated_threshold(logits, temperature, tau):
    probs = softmax_np(logits, temperature=temperature)
    p_attack = 1.0 - probs[:, 0]
    pred = np.where(p_attack >= tau, 1 + probs[:, 1:].argmax(axis=1), 0)
    return pred, probs


def paired_comparison_stats(scores_a, scores_b, n_boot=2000, seed=2026):
    """Paired statistical comparison between two methods across matched seeds."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Need matched arrays with >= 2 pairs")
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    cohens_d = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0
    t_stat, p_val = stats.ttest_rel(a, b)
    rng = np.random.default_rng(seed)
    boot_means = [float(np.mean(rng.choice(diff, size=len(diff), replace=True))) for _ in range(n_boot)]
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_pairs": int(len(diff)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": mean_diff,
        "std_diff": std_diff,
        "cohens_d": cohens_d,
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "paired_p_value": float(p_val) if np.isfinite(p_val) else 1.0,
        "bootstrap_95ci_low": float(ci_low),
        "bootstrap_95ci_high": float(ci_high),
    }
