"""Member 3 Comprehensive Evaluation, XAI Drift (T1->T4), Fidelity, Calibration,
Statistical Analysis, and System Benchmarking Suite.
"""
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
import psutil
from sklearn.metrics import precision_recall_curve
import torch

from src.calibration import evaluate_calibration, softmax_np
from src.cl_methods import estimate_memory_bytes
from src.data import save_json
from src.evaluation import (
    apply_calibrated_threshold,
    continual_learning_matrix_metrics,
    full_classification_and_ids_metrics,
    paired_comparison_stats,
    select_calibrated_alert_threshold,
)
from src.explain_drift import (
    RawLogitOutput,
    drift_metrics,
    evaluate_fidelity,
    expected_gradients,
    integrated_gradients,
    permutation_importance,
)
from src.model import SeenProbabilities, build_model, count_parameters
from src.preprocessing import transform_with_pipeline
from src.protocol import CLASSES, TASKS, file_sha256


def load_ckpt_model(ckpt_path, n_features):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = ckpt.get("arch", "mlp")
    dropout = ckpt.get("dropout", 0.0)
    model = build_model(arch=arch, features=n_features, hidden=tuple(ckpt["hidden"]), dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_dataset(data_dir):
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    with np.load(data_dir / "dataset.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    return data, meta


def fmt(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return f"{arr.mean():.4f}"
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/member3_eval_xai_v1"))
    parser.add_argument("--drift-samples", type=int, default=80)
    parser.add_argument("--nsamples", type=int, default=150)
    args = parser.parse_args()

    t0 = time.perf_counter()
    art = args.artifacts
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)

    # Load datasets (frozen v1 baseline + Member 1 v2 clean datasets)
    v1_dir = art / "real_20261114_170843_824653/processed"
    v1_data, v1_meta = load_dataset(v1_dir)
    v2_rob_dir = art / "member1_data_upgrade_v1/experiments/datasets/v2_robust_s2026"
    v2_rob_data, v2_rob_meta = load_dataset(v2_rob_dir)
    v2_nn_dir = art / "member1_data_upgrade_v1/experiments/datasets/v2_no_number_corr95_s2026"
    v2_nn_data, v2_nn_meta = load_dataset(v2_nn_dir)

    seeds = [42, 43, 44]
    m2_root = art / "member2_cl_upgrade_v1"
    v1_runs = art / "real_20261114_170843_824653/runs"

    # Model registry to evaluate uniformly
    model_specs = [
        ("finetune_v1", v1_data, v1_meta, v1_runs, "finetune_b0_s{s}", "finetune", 0),
        ("ewc_v1", v1_data, v1_meta, m2_root / "cl_algorithms", "ewc_b0_s{s}", "ewc", 0),
        ("lwf_v1", v1_data, v1_meta, m2_root / "cl_algorithms", "lwf_b0_s{s}", "lwf", 0),
        ("er2000_v1", v1_data, v1_meta, m2_root / "cl_algorithms", "er_b2000_s{s}", "er", 2000),
        ("er_kd_v1", v1_data, v1_meta, m2_root / "cl_algorithms", "er_kd_b2000_s{s}", "er_kd", 2000),
        ("derpp_v1", v1_data, v1_meta, m2_root / "cl_algorithms", "derpp_b2000_s{s}", "derpp", 2000),
        ("v2_robust_derpp", v2_rob_data, v2_rob_meta, m2_root / "integration_member1_v2", "v2_robust_s2026_derpp_s{s}", "derpp", 2000),
        ("v2_no_number_corr95_derpp", v2_nn_data, v2_nn_meta, m2_root / "integration_member1_v2", "v2_no_number_corr95_s2026_derpp_s{s}", "derpp", 2000),
    ]

    # --- 1. Comprehensive Classification + IDS + Continual Learning Metrics (BWT, AIA, Stability, Plasticity) ---
    print("=== [1/5] Evaluating Comprehensive Classification, IDS & CL Metrics (BWT/AIA) ===", flush=True)
    metric_rows = []
    cal_rows = []
    pr_curves_data = {}
    reliability_data = {}
    error_analysis = {}

    for name, data, meta, run_root, pattern, method_key, buf_cap in model_specs:
        x_val, y_val = data["x"][data["val"]], data["y"][data["val"]]
        x_test, y_test = data["x"][data["test"]], data["y"][data["test"]]
        for seed in seeds:
            run_dir = run_root / pattern.format(s=seed)
            task_models = []
            for t in (1, 2, 3, 4):
                m_t, ckpt_t = load_ckpt_model(run_dir / f"T{t}.pt", data["x"].shape[1])
                sc = ckpt_t.get("seen_classes", list(range(ckpt_t["seen"])))
                task_models.append((m_t, sc))
            cl_m = continual_learning_matrix_metrics(task_models, x_test, y_test, schedule=TASKS)

            m4 = task_models[-1][0]
            with torch.no_grad():
                val_logits = m4(torch.as_tensor(x_val, dtype=torch.float32)).numpy()
                test_logits = m4(torch.as_tensor(x_test, dtype=torch.float32)).numpy()
            raw_probs = softmax_np(test_logits, temperature=1.0)
            raw_pred = raw_probs.argmax(axis=1)
            cls_ids = full_classification_and_ids_metrics(y_test, raw_pred, probs=raw_probs)

            metric_rows.append({
                "model": name, "seed": seed, "dim": data["x"].shape[1],
                "accuracy": cls_ids["accuracy"], "balanced_accuracy": cls_ids["balanced_accuracy"],
                "macro_f1": cls_ids["macro_f1"], "weighted_f1": cls_ids["weighted_f1"],
                "macro_precision": cls_ids["macro_precision"], "macro_recall": cls_ids["macro_recall"],
                "fpr_benign": cls_ids["fpr_benign"], "fnr_attack": cls_ids["fnr_attack"],
                "attack_detection_rate": cls_ids["attack_detection_rate"],
                "attack_precision": cls_ids["attack_precision"],
                "roc_auc_attack": cls_ids["roc_auc_attack"], "pr_auc_attack": cls_ids["pr_auc_attack"],
                "false_alarms_per_10k_benign": cls_ids["false_alarms_per_10k_benign"],
                "forgetting": cl_m["class_recall_forgetting"], "bwt": cl_m["bwt"],
                "aia": cl_m["average_incremental_accuracy"],
                "stability": cl_m["stability"], "plasticity": cl_m["plasticity"],
                "recall_Benign": cls_ids["recall_Benign"], "recall_Recon": cls_ids["recall_Recon"],
                "recall_DoS": cls_ids["recall_DoS"], "recall_DDoS": cls_ids["recall_DDoS"],
                "recall_Mirai": cls_ids["recall_Mirai"],
            })

            # Calibration & Validation-Selected Alert Threshold (skip collapsed replay-free models)
            if method_key not in {"finetune", "ewc", "lwf"}:
                cal = evaluate_calibration(val_logits, y_val, test_logits, y_test)
                temp, tau = select_calibrated_alert_threshold(val_logits, y_val, max_adr_drop=0.01)
                thr_pred, cal_probs = apply_calibrated_threshold(test_logits, temp, tau)
                thr_m = full_classification_and_ids_metrics(y_test, thr_pred, probs=cal_probs)
                cal_rows.append({
                    "model": name, "seed": seed, "temperature": temp, "val_tau": tau,
                    "ece_before": cal["test_ece_before"], "ece_after": cal["test_ece_after"],
                    "brier_before": cal["test_brier_before"], "brier_after": cal["test_brier_after"],
                    "nll_before": cal["test_nll_before"], "nll_after": cal["test_nll_after"],
                    "far_before": cls_ids["fpr_benign"], "far_after_thr": thr_m["fpr_benign"],
                    "adr_before": cls_ids["attack_detection_rate"], "adr_after_thr": thr_m["attack_detection_rate"],
                    "fnr_before": cls_ids["fnr_attack"], "fnr_after_thr": thr_m["fnr_attack"],
                    "macro_f1_before": cls_ids["macro_f1"], "macro_f1_after_thr": thr_m["macro_f1"],
                    "false_alarms_per_10k_before": cls_ids["false_alarms_per_10k_benign"],
                    "false_alarms_per_10k_after": thr_m["false_alarms_per_10k_benign"],
                })
                if seed == 42:
                    pr_curves_data[name] = (y_test != 0, 1.0 - cal_probs[:, 0])
                    if name in {"er2000_v1", "derpp_v1", "v2_robust_derpp"}:
                        reliability_data[name] = (y_test, raw_probs, cal_probs)
                    # False alarm & missed attack breakdown on seed 42
                    fa_preds = raw_pred[(y_test == 0) & (raw_pred != 0)]
                    ma_trues = y_test[(y_test != 0) & (raw_pred == 0)]
                    error_analysis[name] = {
                        "total_benign": int(np.sum(y_test == 0)),
                        "false_alarms_by_predicted_attack": {CLASSES[c]: int(np.sum(fa_preds == c)) for c in range(1, 5)},
                        "missed_attacks_by_true_class": {CLASSES[c]: int(np.sum(ma_trues == c)) for c in range(1, 5)},
                    }

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out / "full_metrics_table.csv", index=False)
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out / "calibration_and_threshold_tradeoff.csv", index=False)
    save_json(out / "error_analysis_seed42.json", error_analysis)

    # --- Plot 1: Precision-Recall Curve ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (y_bin, scores) in pr_curves_data.items():
        p, r, _ = precision_recall_curve(y_bin, scores)
        ax.plot(r, p, label=name)
    ax.set_xlabel("Attack Recall (Detection Rate)")
    ax.set_ylabel("Attack Precision")
    ax.set_title("Attack vs Benign Precision-Recall Curve (Seed 42, Calibrated)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Reliability Diagram (Before vs After Temperature Scaling) ---
    fig, axes = plt.subplots(1, len(reliability_data), figsize=(5 * len(reliability_data), 4.5), squeeze=False)
    edges = np.linspace(0, 1, 11)
    for ax, (name, (y_t, p_raw, p_cal)) in zip(axes[0], reliability_data.items()):
        ax.plot([0, 1], [0, 1], "k--", label="Perfect")
        for label, probs, color in [("Uncalibrated", p_raw, "#ef4444"), ("Temp Scaled", p_cal, "#2563eb")]:
            conf = probs.max(axis=1)
            acc = (probs.argmax(axis=1) == y_t).astype(float)
            bx, by = [], []
            for i in range(len(edges) - 1):
                m = (conf >= edges[i]) & (conf <= edges[i + 1]) if i == 0 else (conf > edges[i]) & (conf <= edges[i + 1])
                if np.any(m):
                    bx.append(conf[m].mean())
                    by.append(acc[m].mean())
            ax.plot(bx, by, marker="o", label=label, color=color)
        ax.set_title(name)
        ax.set_xlabel("Mean Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Reliability Diagrams Before vs After Post-hoc Temperature Scaling (Seed 42)")
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_diagram.png", dpi=150)
    plt.close(fig)

    # --- 2. T1 -> T2 -> T3 -> T4 Explanation Drift (Softmax Prob vs Raw Logit) ---
    print("=== [2/5] Computing T1->T4 Explanation Drift (Prob vs Raw Logit) ===", flush=True)
    drift_rows = []
    per_cls = args.drift_samples // 2
    for name, data, meta, run_root, pattern, method_key, _ in model_specs:
        if name == "v2_robust_derpp":
            continue  # evaluate v2_no_number_corr95_derpp + all 6 v1 models for clean comparison
        bg = data["x"][data["background"]]
        test_ids = data["test"]
        sel = np.concatenate([
            test_ids[data["y"][test_ids] == 0][:per_cls],
            test_ids[data["y"][test_ids] == 1][:per_cls],
        ])
        x_sel = data["x"][sel]
        y_sel = data["y"][sel]
        run_dir = run_root / pattern.format(s=42)
        models = [load_ckpt_model(run_dir / f"T{t}.pt", data["x"].shape[1]) for t in (1, 2, 3, 4)]

        # T1 baseline predictions & attributions
        m1, c1 = models[0]
        with torch.no_grad():
            pred_t1 = m1(torch.as_tensor(x_sel, dtype=torch.float32))[:, :c1["seen"]].argmax(1).numpy()
        for output_mode in ("prob", "logit"):
            wrap1 = SeenProbabilities(m1, c1["seen"]) if output_mode == "prob" else RawLogitOutput(m1)
            a1 = expected_gradients(wrap1, x_sel, bg, target_class=0, nsamples=args.nsamples, seed=2026)
            for t_idx in (2, 3, 4):
                mt, ct = models[t_idx - 1]
                with torch.no_grad():
                    pred_t = mt(torch.as_tensor(x_sel, dtype=torch.float32))[:, :ct["seen"]].argmax(1).numpy()
                pred_agree = float(np.mean(pred_t == pred_t1))
                benign_rec = float(np.mean(pred_t[y_sel == 0] == 0))
                wrapt = SeenProbabilities(mt, ct["seen"]) if output_mode == "prob" else RawLogitOutput(mt)
                at = expected_gradients(wrapt, x_sel, bg, target_class=0, nsamples=args.nsamples, seed=2026)
                dm = drift_metrics(a1, at, top_k=10)
                drift_rows.append({
                    "model": name, "output_mode": output_mode, "task": f"T{t_idx}",
                    "pred_consistency_vs_T1": pred_agree, "benign_recall_subset": benign_rec,
                    **dm,
                })
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(out / "t1_t4_explanation_drift.csv", index=False)

    # Plot 3: T1->T4 Explanation Drift Trajectory (Logit vs Prob)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mode, title in [
        (axes[0], "prob", "Softmax Probability Output (class count 2→5)"),
        (axes[1], "logit", "Raw Logit Output (fixed Benign logit)"),
    ]:
        for name in ("finetune_v1", "ewc_v1", "lwf_v1", "er2000_v1", "er_kd_v1", "derpp_v1", "v2_no_number_corr95_derpp"):
            sub = drift_df[(drift_df["model"] == name) & (drift_df["output_mode"] == mode)]
            if sub.empty:
                continue
            xs = [1, 2, 3, 4]
            ys = [1.0] + sub["global_cosine_similarity"].tolist()
            ax.plot(xs, ys, marker="o", label=name)
        ax.set_xticks([1, 2, 3, 4], ["T1", "T2", "T3", "T4"])
        ax.set_ylim(0.5, 1.02)
        ax.set_ylabel("Global Cosine Similarity vs T1")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Explanation Drift Trajectory T1 → T4 (Output Benign, 80 Test Samples)")
    fig.tight_layout()
    fig.savefig(fig_dir / "explanation_drift_trajectory.png", dpi=150)
    plt.close(fig)

    # --- 3. XAI Quality: Integrated Gradients vs Expected Gradients, Fidelity, Permutation Importance ---
    print("=== [3/5] Evaluating XAI Fidelity, Integrated Gradients & Permutation Importance ===", flush=True)
    fidelity_rows = []
    perm_summary = {}
    for label, data, meta, ckpt_path in [
        ("derpp_v1_39f", v1_data, v1_meta, m2_root / "cl_algorithms/derpp_b2000_s42/T4.pt"),
        ("v2_no_number_corr95_derpp_29f", v2_nn_data, v2_nn_meta, m2_root / "integration_member1_v2/v2_no_number_corr95_s2026_derpp_s42/T4.pt"),
    ]:
        model, ckpt = load_ckpt_model(ckpt_path, data["x"].shape[1])
        prob_m = SeenProbabilities(model, ckpt["seen"])
        bg = data["x"][data["background"]]
        ref_med = np.median(data["x"][data["train"][data["y"][data["train"]] < 2]], axis=0)
        sel = data["test"][data["y"][data["test"]] == 0][:60]
        x_sel = data["x"][sel]

        eg = expected_gradients(prob_m, x_sel, bg, target_class=0, nsamples=args.nsamples, seed=2026)
        ig = integrated_gradients(prob_m, x_sel, bg.mean(axis=0), target_class=0, steps=50)
        eg_ig_agree = drift_metrics(eg, ig, top_k=10)

        fid_eg = evaluate_fidelity(prob_m, x_sel, eg, ref_med, target_class=0, ks=(1, 3, 5, 10))
        fid_ig = evaluate_fidelity(prob_m, x_sel, ig, ref_med, target_class=0, ks=(1, 3, 5, 10))
        for r in fid_eg:
            fidelity_rows.append({"model": label, "explainer": "expected_gradients",
                                  "eg_vs_ig_cosine": eg_ig_agree["global_cosine_similarity"], **r})
        for r in fid_ig:
            fidelity_rows.append({"model": label, "explainer": "integrated_gradients",
                                  "eg_vs_ig_cosine": eg_ig_agree["global_cosine_similarity"], **r})

        base_f1, perm_rows = permutation_importance(
            model, data["x"][data["test"]], data["y"][data["test"]], meta["features"], n_repeats=3, seed=2026
        )
        perm_summary[label] = {"base_test_macro_f1": base_f1, "top10_permutation_features": perm_rows[:10]}
    fid_df = pd.DataFrame(fidelity_rows)
    fid_df.to_csv(out / "xai_fidelity.csv", index=False)
    save_json(out / "permutation_importance.json", perm_summary)

    # --- 4. Statistical Analysis (Paired Comparison & Variance Decomposition) ---
    print("=== [4/5] Running Statistical Analysis ===", flush=True)
    stat_report = {
        "caveat": "Training seeds n=3 on same split (small sample); splits 2026/2027/2028/2029 resample from same 50k source pool so splits are NOT strictly independent.",
        "paired_tests": {
            "derpp_v1_vs_er2000_v1_macro_f1": paired_comparison_stats(
                metrics_df[metrics_df["model"] == "derpp_v1"]["macro_f1"].values,
                metrics_df[metrics_df["model"] == "er2000_v1"]["macro_f1"].values,
            ),
            "v2_robust_derpp_vs_er2000_v1_macro_f1": paired_comparison_stats(
                metrics_df[metrics_df["model"] == "v2_robust_derpp"]["macro_f1"].values,
                metrics_df[metrics_df["model"] == "er2000_v1"]["macro_f1"].values,
            ),
            "v2_no_number_corr95_derpp_vs_er2000_v1_macro_f1": paired_comparison_stats(
                metrics_df[metrics_df["model"] == "v2_no_number_corr95_derpp"]["macro_f1"].values,
                metrics_df[metrics_df["model"] == "er2000_v1"]["macro_f1"].values,
            ),
        },
        "variance_sources_macro_f1_std": {
            "training_seed_std_er2000": float(metrics_df[metrics_df["model"] == "er2000_v1"]["macro_f1"].std(ddof=1)),
            "training_seed_std_derpp": float(metrics_df[metrics_df["model"] == "derpp_v1"]["macro_f1"].std(ddof=1)),
            "across_4_task_orders_std_er": float(pd.read_csv(m2_root / "task_orders_comparison.csv").query("method=='er'").groupby("order")["test_macro_f1"].mean().std(ddof=1)),
            "across_4_task_orders_std_derpp": float(pd.read_csv(m2_root / "task_orders_comparison.csv").query("method=='derpp'").groupby("order")["test_macro_f1"].mean().std(ddof=1)),
            "across_11_preprocessing_configs_std": float(pd.read_csv(art / "member1_data_upgrade_v1/experiments/preprocessing_and_ablation_split2026.csv").query("config!='baseline_v1_leaky_50k'").groupby("config")["test_macro_f1"].mean().std(ddof=1)),
        },
    }
    save_json(out / "statistical_analysis.json", stat_report)

    # --- 5. System Benchmarking (Separated Preprocessing / Single-Sample / Batch / SHAP / RAM) ---
    print("=== [5/5] Running System Benchmarking (psutil RAM & Separated Latencies) ===", flush=True)
    proc = psutil.Process()
    bench_rows = []
    for label, data, ds_dir, ckpt_path, method_key, buf_cap in [
        ("er2000_v1", v1_data, v1_dir, m2_root / "cl_algorithms/er_b2000_s42/T4.pt", "er", 2000),
        ("derpp_v1", v1_data, v1_dir, m2_root / "cl_algorithms/derpp_b2000_s42/T4.pt", "derpp", 2000),
        ("v2_robust_derpp", v2_rob_data, v2_rob_dir, m2_root / "integration_member1_v2/v2_robust_s2026_derpp_s42/T4.pt", "derpp", 2000),
        ("v2_no_number_corr95_derpp", v2_nn_data, v2_nn_dir, m2_root / "integration_member1_v2/v2_no_number_corr95_s2026_derpp_s42/T4.pt", "derpp", 2000),
    ]:
        pipeline = joblib.load(ds_dir / "pipeline.joblib")
        model, ckpt = load_ckpt_model(ckpt_path, data["x"].shape[1])
        prob_m = SeenProbabilities(model, ckpt["seen"])
        raw_df_100 = pd.DataFrame(data["raw"][:100], columns=pipeline["features"])
        # Preprocessing latency (single sample & 100-row batch)
        t_p0 = time.perf_counter()
        for _ in range(20):
            if "pipeline_version" in pipeline:
                transform_with_pipeline(raw_df_100.iloc[:1], pipeline)
            else:
                from src.data import transform as legacy_transform
                legacy_transform(raw_df_100.iloc[:1], pipeline)
        prep_single_ms = (time.perf_counter() - t_p0) * 1000.0 / 20.0

        # True single-sample inference latency (batch=1, NOT batch average!)
        x_one = torch.as_tensor(data["x"][:1], dtype=torch.float32)
        with torch.no_grad():
            for _ in range(20):
                model(x_one)
            t_s0 = time.perf_counter()
            for _ in range(500):
                model(x_one)
            single_inf_ms = (time.perf_counter() - t_s0) * 1000.0 / 500.0

        # Batch throughput (batch=128)
        x_batch = torch.as_tensor(data["x"][:1024], dtype=torch.float32)
        with torch.no_grad():
            t_b0 = time.perf_counter()
            for _ in range(50):
                for s in range(0, 1024, 128):
                    model(x_batch[s:s + 128])
            batch_sec = time.perf_counter() - t_b0
        batch_throughput = (1024 * 50) / batch_sec

        # SHAP (Expected Gradients) single-sample explanation latency
        bg = data["x"][data["background"]]
        t_e0 = time.perf_counter()
        expected_gradients(prob_m, data["x"][:5], bg, target_class=0, nsamples=200, seed=2026)
        shap_single_ms = (time.perf_counter() - t_e0) * 1000.0 / 5.0

        mem = estimate_memory_bytes(count_parameters(model), data["x"].shape[1], buf_cap, method_key)
        bench_rows.append({
            "model": label, "num_params": count_parameters(model),
            "checkpoint_kb": round(ckpt_path.stat().st_size / 1024.0, 2),
            "total_memory_kb": mem["total_kb"],
            "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
            "prep_single_ms": round(prep_single_ms, 4),
            "inference_single_ms": round(single_inf_ms, 4),
            "batch128_throughput_samples_per_s": round(batch_throughput, 1),
            "shap_eg_single_ms": round(shap_single_ms, 2),
        })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out / "system_benchmark.csv", index=False)

    # --- Consolidated Markdown Report ---
    md = [
        "# Báo cáo Đánh giá Toàn diện, XAI, Calibration & Benchmarking (Thành viên 3)",
        "",
        f"- Thời gian chạy: `{time.perf_counter() - t0:.1f}s` | Seeds: `{seeds}` | Đánh giá đồng bộ từ checkpoint thật TV1 & TV2.",
        "",
        "## 1. Bảng Chỉ số Toàn diện (Classification + IDS + Continual Learning)",
        "| Mô hình | Macro-F1 | Bal. Acc | FAR Benign | ADR (Attack) | PR-AUC | FA/10k Benign | Forgetting | BWT | AIA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [s[0] for s in model_specs]:
        sub = metrics_df[metrics_df["model"] == name]
        md.append(
            f"| `{name}` | **{fmt(sub['macro_f1'])}** | {fmt(sub['balanced_accuracy'])} | "
            f"{fmt(sub['fpr_benign'])} | {fmt(sub['attack_detection_rate'])} | {fmt(sub['pr_auc_attack'])} | "
            f"{sub['false_alarms_per_10k_benign'].mean():.0f} | {fmt(sub['forgetting'])} | "
            f"{fmt(sub['bwt'])} | {fmt(sub['aia'])} |"
        )

    md.extend([
        "",
        "## 2. Hiệu chuẩn Xác suất (Temperature Scaling) & Ngưỡng Cảnh báo (chọn trên Validation)",
        "| Mô hình | T | ECE trước→sau | Brier trước→sau | FAR trước→sau ngưỡng | ADR trước→sau ngưỡng | Macro-F1 trước→sau |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name in cal_df["model"].unique():
        sub = cal_df[cal_df["model"] == name]
        md.append(
            f"| `{name}` | {sub['temperature'].mean():.2f} | "
            f"{sub['ece_before'].mean():.4f}→{sub['ece_after'].mean():.4f} | "
            f"{sub['brier_before'].mean():.4f}→{sub['brier_after'].mean():.4f} | "
            f"**{sub['far_before'].mean()*100:.2f}%→{sub['far_after_thr'].mean()*100:.2f}%** | "
            f"{sub['adr_before'].mean()*100:.2f}%→{sub['adr_after_thr'].mean()*100:.2f}% | "
            f"{sub['macro_f1_before'].mean():.4f}→{sub['macro_f1_after_thr'].mean():.4f} |"
        )

    md.extend([
        "",
        "## 3. Explanation Drift T1 → T4: Softmax Probability vs Raw Logit (Output Benign, Seed 42)",
        "| Mô hình | Output | Cosine T1→T4 ↑ | Spearman ρ T1→T4 ↑ | Top-10 Jaccard ↑ | Pred Consistency vs T1 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    t4_drift = drift_df[drift_df["task"] == "T4"]
    for _, r in t4_drift.iterrows():
        md.append(
            f"| `{r['model']}` | `{r['output_mode']}` | **{r['global_cosine_similarity']:.4f}** | "
            f"{r['global_spearman_rho']:.4f} | {r['top_k_jaccard']:.4f} | {r['pred_consistency_vs_T1']:.4f} |"
        )

    md.extend([
        "",
        "## 4. Độ trung thực Giải thích (Top-k Feature Removal Fidelity, thay bằng Median Train-T1)",
        "| Mô hình | Explainer | k | Top-k Prob Shift | Random-k Prob Shift | Fidelity Gain ↑ | EG vs IG Cosine |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in fid_df[fid_df["k"].isin([3, 10])].iterrows():
        md.append(
            f"| `{r['model']}` | `{r['explainer']}` | {int(r['k'])} | {r['top_k_abs_prob_shift']:.4f} | "
            f"{r['random_k_abs_prob_shift']:.4f} | **+{r['fidelity_gain']:.4f}** | {r['eg_vs_ig_cosine']:.4f} |"
        )

    md.extend([
        "",
        "## 5. System Benchmarking (Tách riêng Preprocessing / Single-Sample / Batch / SHAP / RAM)",
        "| Mô hình | Params | Ckpt (KB) | Mem (KB) | RAM (MB) | Prep 1-mẫu (ms) | Infer 1-mẫu (ms) | Batch-128 (mẫu/s) | SHAP 1-mẫu (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in bench_df.iterrows():
        md.append(
            f"| `{r['model']}` | {int(r['num_params']):,} | {r['checkpoint_kb']} | {r['total_memory_kb']} | "
            f"{r['process_rss_mb']} | {r['prep_single_ms']} | {r['inference_single_ms']} | "
            f"{r['batch128_throughput_samples_per_s']:,.0f} | {r['shap_eg_single_ms']} |"
        )

    (out / "member3_evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"MEMBER3_EVAL_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
