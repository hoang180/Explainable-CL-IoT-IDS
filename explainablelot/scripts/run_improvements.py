"""Run the four technical improvement experiments on a prepared dataset."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.calibration import evaluate_calibration
from src.data import save_json
from src.explain_drift import drift_metrics, expected_gradients
from src.model import MLP, SeenProbabilities
from src.protocol import CLASSES, TASKS, audit_splits, file_sha256
from src.train import collect_logits, run

TASK_ORDERS = {
    "default_dos_ddos_mirai": TASKS,
    "ddos_before_dos": [[0, 1], [3], [2], [4]],
    "mirai_first": [[0, 1], [4], [2], [3]],
}


def load_checkpoint(path, n_features):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = MLP(n_features, ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def mean_std(series):
    vals = np.asarray(series, dtype=np.float64)
    if len(vals) <= 1:
        return f"{vals.mean():.4f}"
    return f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared processed/ directory")
    parser.add_argument("--baseline-runs", type=Path, help="Optional existing runs/ dir containing finetune_b0_s* and er_b2000_s*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--drift-samples", type=int, default=100, help="Total Benign+Recon test samples for SHAP drift")
    parser.add_argument("--drift-nsamples", type=int, default=200, help="Expected Gradients Monte Carlo samples")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["threads"])
    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    if file_sha256(args.data / "dataset.npz") != metadata["dataset_id"]:
        raise ValueError("Dataset hash differs from preparation metadata")
    with np.load(args.data / "dataset.npz", allow_pickle=False) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    audit_splits(data["train"], data["val"], data["test"], data["background"], data["y"])

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "config.json", {"train_cfg": cfg, "data": str(args.data.resolve()),
                                    "drift_samples": args.drift_samples, "drift_nsamples": args.drift_nsamples})

    t0 = time.perf_counter()
    seeds = cfg["seeds"]
    capacity = 2000

    # --- Experiment A: Class-Balanced Replay & DER++ (same split & seeds) ---
    print("=== [1/4] Training er_class_balanced and derpp (buffer=2000) ===", flush=True)
    exp_a_dir = out / "methods"
    exp_a_dir.mkdir()
    method_rows = []
    for seed in seeds:
        for method in ("er_class_balanced", "derpp"):
            recs = run(data, metadata, cfg, seed, method, capacity, exp_a_dir)
            forgetting = json.loads((exp_a_dir / f"{method}_b{capacity}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            final["forgetting"] = forgetting
            method_rows.append(final)
    # Also collect baseline finetune & er_b2000 & joint if provided, else train er_b2000 + finetune
    baseline_dirs = {}
    for seed in seeds:
        if args.baseline_runs and (args.baseline_runs / f"er_b{capacity}_s{seed}/T4.pt").exists():
            for method, cap in [("finetune", 0), ("er", capacity), ("joint", 0)]:
                d = args.baseline_runs / f"{method}_b{cap}_s{seed}"
                if d.exists():
                    baseline_dirs[(method, seed)] = d
                    recs = json.loads((d / "metrics.json").read_text())
                    final = dict(recs[-1])
                    f_path = d / "forgetting.json"
                    final["forgetting"] = json.loads(f_path.read_text())["class_recall_forgetting"] if f_path.exists() else np.nan
                    method_rows.append(final)
        else:
            for method, cap in [("finetune", 0), ("er", capacity)]:
                recs = run(data, metadata, cfg, seed, method, cap, exp_a_dir)
                d = exp_a_dir / f"{method}_b{cap}_s{seed}"
                baseline_dirs[(method, seed)] = d
                final = dict(recs[-1])
                final["forgetting"] = json.loads((d / "forgetting.json").read_text())["class_recall_forgetting"]
                method_rows.append(final)
        baseline_dirs[("er_class_balanced", seed)] = exp_a_dir / f"er_class_balanced_b{capacity}_s{seed}"
        baseline_dirs[("derpp", seed)] = exp_a_dir / f"derpp_b{capacity}_s{seed}"

    methods_df = pd.DataFrame(method_rows)
    methods_df.to_csv(out / "methods_t4.csv", index=False)

    # --- Experiment B: Post-hoc Temperature Scaling & Calibration (ECE, NLL, Brier) ---
    print("=== [2/4] Evaluating Temperature Scaling & Calibration ===", flush=True)
    cal_rows = []
    temperatures = {}
    device = torch.device(cfg["device"])
    for (method, seed), directory in sorted(baseline_dirs.items()):
        if method == "finetune":
            continue
        model, ckpt = load_checkpoint(directory / "T4.pt", data["x"].shape[1])
        val_logits = collect_logits(model, data["x"], data["val"], device)
        test_logits = collect_logits(model, data["x"], data["test"], device)
        cal = evaluate_calibration(val_logits, data["y"][data["val"]], test_logits, data["y"][data["test"]])
        temperatures[(method, seed)] = cal["temperature"]
        cal_rows.append({"method": method, "seed": seed, **cal})
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out / "calibration.csv", index=False)

    # --- Experiment C: Quantitative SHAP Explanation Drift (T1 -> T4) ---
    print("=== [3/4] Computing Quantitative SHAP Explanation Drift ===", flush=True)
    bg = data["x"][data["background"]]
    test_ids = data["test"]
    per_cls = args.drift_samples // 2
    sel_benign = test_ids[data["y"][test_ids] == 0][:per_cls]
    sel_recon = test_ids[data["y"][test_ids] == 1][:per_cls]
    drift_idx = np.concatenate([sel_benign, sel_recon])
    x_drift = data["x"][drift_idx]
    save_json(out / "drift_sample_ids.json", data["ids"][drift_idx].tolist())

    drift_rows = []
    for method in ("finetune", "er", "er_class_balanced", "derpp"):
        for seed in seeds:
            directory = baseline_dirs[(method, seed)]
            m1, c1 = load_checkpoint(directory / "T1.pt", data["x"].shape[1])
            m4, c4 = load_checkpoint(directory / "T4.pt", data["x"].shape[1])
            p1 = SeenProbabilities(m1, c1["seen"], temperature=1.0)
            p4 = SeenProbabilities(m4, c4["seen"], temperature=1.0)
            for target_cls, target_name in [(0, "Benign"), (1, "Recon")]:
                a1 = expected_gradients(p1, x_drift, bg, target_cls, nsamples=args.drift_nsamples, seed=2026)
                a4 = expected_gradients(p4, x_drift, bg, target_cls, nsamples=args.drift_nsamples, seed=2026)
                dm = drift_metrics(a1, a4, top_k=10)
                drift_rows.append({"method": method, "seed": seed, "target": target_name, "calibrated": False, **dm})
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(out / "explanation_drift.csv", index=False)

    # --- Experiment D1: Task-Order Sensitivity ---
    print("=== [4a/4] Running Task-Order Sensitivity ===", flush=True)
    order_dir = out / "task_orders"
    order_dir.mkdir()
    order_rows = []
    for order_name, schedule in TASK_ORDERS.items():
        if order_name == "default_dos_ddos_mirai":
            for method in ("er", "derpp"):
                for seed in seeds:
                    row = methods_df[(methods_df["method"] == method) & (methods_df["seed"] == seed)].iloc[0].to_dict()
                    order_rows.append({"order": order_name, "schedule": str(schedule), **row})
            continue
        sub = order_dir / order_name
        sub.mkdir()
        for method in ("er", "derpp"):
            for seed in seeds:
                recs = run(data, metadata, cfg, seed, method, capacity, sub, tasks=schedule)
                forgetting = json.loads((sub / f"{method}_b{capacity}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
                final = dict(recs[-1])
                final["forgetting"] = forgetting
                order_rows.append({"order": order_name, "schedule": str(schedule), **final})
    order_df = pd.DataFrame(order_rows)
    order_df.to_csv(out / "task_order_sensitivity.csv", index=False)

    # --- Experiment D2: Strict-CL Validation Ablation (no old-class val) ---
    print("=== [4b/4] Running Strict-CL Validation Ablation ===", flush=True)
    val_dir = out / "strict_val"
    val_dir.mkdir()
    val_rows = []
    for method in ("er", "derpp"):
        for seed in seeds:
            # Copy all_seen baseline row
            base_row = methods_df[(methods_df["method"] == method) & (methods_df["seed"] == seed)].iloc[0].to_dict()
            base_row["val_mode"] = "all_seen"
            val_rows.append(base_row)
            # Run strict_buffer mode
            recs = run(data, metadata, cfg, seed, method, capacity, val_dir, val_mode="strict_buffer")
            forgetting = json.loads((val_dir / f"{method}_b{capacity}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            final["forgetting"] = forgetting
            val_rows.append(final)
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(out / "strict_val_ablation.csv", index=False)

    # --- Build concise Markdown summary ---
    lines = ["# Tổng hợp Kết quả 4 Mục Cải tiến Kỹ thuật", ""]
    lines.append(f"- Thời gian chạy: `{time.perf_counter() - t0:.1f}s` | Seeds: `{seeds}` | Buffer: `{capacity}`")
    lines.append("")
    lines.append("## 1. So sánh Phương pháp CL (ER-2000 vs ER Class-Balanced vs DER++)")
    lines.append("| Phương pháp | Macro-F1 T4 | Forgetting | FAR Benign | Recall DoS | Recall DDoS |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for method in ("finetune", "er", "er_class_balanced", "derpp", "joint"):
        sub = methods_df[methods_df["method"] == method]
        if sub.empty:
            continue
        fgt = "—" if method == "joint" else mean_std(sub["forgetting"])
        lines.append(
            f"| {method} | {mean_std(sub['macro_f1'])} | {fgt} | "
            f"{mean_std(sub['benign_false_alarm_rate'])} | {mean_std(sub['recall_DoS'])} | {mean_std(sub['recall_DDoS'])} |"
        )

    lines.append("")
    lines.append("## 2. Hiệu chuẩn Xác suất bằng Temperature Scaling (T4)")
    lines.append("| Phương pháp | Nhiệt độ T | ECE trước | ECE sau | NLL trước | NLL sau |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for method in ("er", "er_class_balanced", "derpp", "joint"):
        sub = cal_df[cal_df["method"] == method]
        if sub.empty:
            continue
        lines.append(
            f"| {method} | {mean_std(sub['temperature'])} | {mean_std(sub['test_ece_before'])} | "
            f"{mean_std(sub['test_ece_after'])} | {mean_std(sub['test_nll_before'])} | {mean_std(sub['test_nll_after'])} |"
        )

    lines.append("")
    lines.append(f"## 3. Định lượng Explanation Drift bằng SHAP Expected Gradients ({args.drift_samples} mẫu test, T1 → T4)")
    lines.append("| Phương pháp | Lớp giải thích | Global Cosine ↑ | Spearman ρ ↑ | Top-10 Jaccard ↑ | TVD Shift ↓ | Sample Cosine ↑ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for method in ("finetune", "er", "er_class_balanced", "derpp"):
        for target_name in ("Benign", "Recon"):
            sub = drift_df[(drift_df["method"] == method) & (drift_df["target"] == target_name)]
            if sub.empty:
                continue
            lines.append(
                f"| {method} | {target_name} | {mean_std(sub['global_cosine_similarity'])} | "
                f"{mean_std(sub['global_spearman_rho'])} | {mean_std(sub['top_k_jaccard'])} | "
                f"{mean_std(sub['tvd_importance_shift'])} | {mean_std(sub['sample_cosine_mean'])} |"
            )

    lines.append("")
    lines.append("## 4a. Độ nhạy theo Thứ tự Task (Buffer = 2.000)")
    lines.append("| Thứ tự Task | Phương pháp | Macro-F1 T4 | Forgetting | FAR Benign |")
    lines.append("|---|---|---:|---:|---:|")
    for order_name in TASK_ORDERS:
        for method in ("er", "derpp"):
            sub = order_df[(order_df["order"] == order_name) & (order_df["method"] == method)]
            lines.append(
                f"| {order_name} | {method} | {mean_std(sub['macro_f1'])} | "
                f"{mean_std(sub['forgetting'])} | {mean_std(sub['benign_false_alarm_rate'])} |"
            )

    lines.append("")
    lines.append("## 4b. Ablation Chọn Checkpoint không dùng Validation Lớp cũ (`strict_buffer` vs `all_seen`)")
    lines.append("| Phương pháp | Chế độ Validation | Macro-F1 T4 | Forgetting | FAR Benign |")
    lines.append("|---|---|---:|---:|---:|")
    for method in ("er", "derpp"):
        for mode in ("all_seen", "strict_buffer"):
            sub = val_df[(val_df["method"] == method) & (val_df["val_mode"] == mode)]
            lines.append(
                f"| {method} | {mode} | {mean_std(sub['macro_f1'])} | "
                f"{mean_std(sub['forgetting'])} | {mean_std(sub['benign_false_alarm_rate'])} |"
            )

    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"All 4 improvements completed in {time.perf_counter() - t0:.1f}s. Summary: {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
