"""Member 3 Official Final Verification, Calibration Export (calibration.json),
XAI Case Explanations (Correct/Wrong/FA/Missed), Drift, and Fidelity on Member 2's Pareto Models.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import evaluate_calibration, softmax_np
from src.data import save_json
from src.evaluation import (
    apply_calibrated_threshold,
    continual_learning_matrix_metrics,
    full_classification_and_ids_metrics,
    select_calibrated_alert_threshold,
)
from src.explain_drift import (
    RawLogitOutput,
    drift_metrics,
    evaluate_fidelity,
    expected_gradients,
    integrated_gradients,
)
from src.model import SeenProbabilities, build_model
from src.protocol import CLASSES, TASKS, file_sha256


def load_strict_bundle(ds_dir, run_dir, task=4):
    meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
    pipe = joblib.load(ds_dir / "pipeline.joblib")
    ckpt_path = run_dir / f"T{task}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt["dataset_id"] != meta["dataset_id"] or ckpt["dataset_id"] != pipe["dataset_id"]:
        raise ValueError(f"Incompatible dataset_id between checkpoint {ckpt_path} and dataset {ds_dir}")
    if ckpt["features"] != meta["features"]:
        raise ValueError(f"Incompatible feature schema between checkpoint {ckpt_path} and dataset {ds_dir}")
    model = build_model(
        arch=ckpt.get("arch", "mlp"),
        features=len(ckpt["features"]),
        hidden=tuple(ckpt["hidden"]),
        dropout=ckpt.get("dropout", 0.0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, meta, ckpt_path


def fmt(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return f"{arr.mean():.4f}"
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/member3_handover_v2_final"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    art = args.artifacts
    out = args.out
    cal_dir = out / "calibrations"
    cal_dir.mkdir(parents=True, exist_ok=True)

    m1 = art / "member1_handover_v2_final"
    m2 = art / "member2_handover_v2_final"
    v1_ds = art / "real_20261114_170843_824653/processed"
    v1_runs = art / "real_20261114_170843_824653/runs"

    specs = [
        ("v1_frozen_er2000", v1_ds, v1_runs, "er_b2000_s{s}"),
        ("v2_robust_derpp_a05_b15", m1 / "v2_robust_s2026", m2 / "stageB_forgetting_opt", "v2_robust_derpp_a05_b15_s{s}"),
        ("v2_robust_er_class_balanced", m1 / "v2_robust_s2026", m2 / "stageB_forgetting_opt", "v2_robust_er_class_balanced_s{s}"),
        ("v2_robust_erkd2000", m1 / "v2_robust_s2026", m2 / "stageA_dev2026_benchmark", "v2_robust_erkd2000_s{s}"),
        ("v2_robust_derpp500_iot", m1 / "v2_robust_s2026", m2 / "stageA_dev2026_benchmark", "v2_robust_derpp500_iot_s{s}"),
        ("v2_robust_c2029_val_selected", m1 / "v2_robust_s2029", m2 / "stageD_confirm2029", "v2_robust_c2029_val_selected_s{s}"),
        ("v2_robust_c2029_erkd2000", m1 / "v2_robust_s2029", m2 / "stageD_confirm2029", "v2_robust_c2029_erkd2000_s{s}"),
        ("v2_no_number_corr95_c2029_val_selected", m1 / "v2_no_number_corr95_s2029", m2 / "stageD_confirm2029", "v2_no_number_corr95_c2029_val_selected_s{s}"),
    ]

    seeds = [42, 43, 44]
    eval_rows = []
    cal_rows = []
    cal_registry = {}

    for model_id, ds_dir, run_root, pat in specs:
        with np.load(ds_dir / "dataset.npz", allow_pickle=False) as loaded:
            data = {k: loaded[k] for k in loaded.files}
        x_val, y_val = data["x"][data["val"]], data["y"][data["val"]]
        x_test, y_test = data["x"][data["test"]], data["y"][data["test"]]

        for seed in seeds:
            run_dir = run_root / pat.format(s=seed)
            task_models = []
            for t in (1, 2, 3, 4):
                mt, ckpt_t, meta, _ = load_strict_bundle(ds_dir, run_dir, task=t)
                sc = ckpt_t.get("seen_classes", list(range(ckpt_t["seen"])))
                task_models.append((mt, sc))
            m4, ckpt4, meta, ckpt4_path = load_strict_bundle(ds_dir, run_dir, task=4)

            # Verify recomputed test Macro-F1 matches saved metrics.json
            saved_m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))[-1]
            with torch.no_grad():
                val_logits = m4(torch.as_tensor(x_val, dtype=torch.float32)).numpy()
                test_logits = m4(torch.as_tensor(x_test, dtype=torch.float32)).numpy()
            raw_probs = softmax_np(test_logits, temperature=1.0)
            raw_pred = raw_probs.argmax(axis=1)
            cls_ids = full_classification_and_ids_metrics(y_test, raw_pred, probs=raw_probs)
            assert abs(cls_ids["macro_f1"] - saved_m["macro_f1"]) < 1e-5, f"Mismatch for {model_id} s{seed}"

            cl_m = continual_learning_matrix_metrics(task_models, x_test, y_test, schedule=TASKS)

            # Calibration + Validation-selected threshold (frozen before evaluating test)
            cal = evaluate_calibration(val_logits, y_val, test_logits, y_test)
            temp, tau = select_calibrated_alert_threshold(val_logits, y_val, max_adr_drop=0.01)
            thr_pred, cal_probs = apply_calibrated_threshold(test_logits, temp, tau)
            thr_m = full_classification_and_ids_metrics(y_test, thr_pred, probs=cal_probs)

            cal_payload = {
                "model_identifier": model_id,
                "training_seed": seed,
                "dataset_id": meta["dataset_id"],
                "dataset_dir": str(ds_dir.resolve()),
                "checkpoint_path": str(ckpt4_path.resolve()),
                "checkpoint_sha256": file_sha256(ckpt4_path),
                "temperature": float(temp),
                "alert_threshold": float(tau),
                "validation_protocol": "all_seen_validation_split",
                "selection_criteria": "Temperature minimizes validation NLL; alert_threshold minimizes validation FAR with max_adr_drop <= 0.01.",
                "test_metrics_before": {
                    "ece": cal["test_ece_before"], "brier": cal["test_brier_before"],
                    "macro_f1": cls_ids["macro_f1"], "far_benign": cls_ids["fpr_benign"],
                    "fnr_attack": cls_ids["fnr_attack"], "adr": cls_ids["attack_detection_rate"],
                },
                "test_metrics_after": {
                    "ece": cal["test_ece_after"], "brier": cal["test_brier_after"],
                    "macro_f1": thr_m["macro_f1"], "far_benign": thr_m["fpr_benign"],
                    "fnr_attack": thr_m["fnr_attack"], "adr": thr_m["attack_detection_rate"],
                },
            }
            cal_file = cal_dir / f"{model_id}_s{seed}_calibration.json"
            save_json(cal_file, cal_payload)
            if seed == 42:
                cal_registry[model_id] = str(cal_file.relative_to(art))

            eval_rows.append({
                "model": model_id, "seed": seed, "dim": len(meta["features"]),
                "macro_f1": cls_ids["macro_f1"], "accuracy": cls_ids["accuracy"],
                "balanced_accuracy": cls_ids["balanced_accuracy"],
                "fpr_benign": cls_ids["fpr_benign"], "fnr_attack": cls_ids["fnr_attack"],
                "adr": cls_ids["attack_detection_rate"], "pr_auc": cls_ids["pr_auc_attack"],
                "forgetting": cl_m["class_recall_forgetting"], "bwt": cl_m["bwt"],
                "aia": cl_m["average_incremental_accuracy"],
                "recall_DoS": cls_ids["recall_DoS"], "recall_DDoS": cls_ids["recall_DDoS"],
            })
            cal_rows.append({
                "model": model_id, "seed": seed, "temperature": temp, "tau": tau,
                "ece_before": cal["test_ece_before"], "ece_after": cal["test_ece_after"],
                "brier_before": cal["test_brier_before"], "brier_after": cal["test_brier_after"],
                "macro_f1_before": cls_ids["macro_f1"], "macro_f1_after": thr_m["macro_f1"],
                "far_before": cls_ids["fpr_benign"], "far_after": thr_m["fpr_benign"],
                "fnr_before": cls_ids["fnr_attack"], "fnr_after": thr_m["fnr_attack"],
                "adr_before": cls_ids["attack_detection_rate"], "adr_after": thr_m["attack_detection_rate"],
            })

    eval_df = pd.DataFrame(eval_rows)
    cal_df = pd.DataFrame(cal_rows)
    eval_df.to_csv(out / "final_verified_metrics.csv", index=False)
    cal_df.to_csv(out / "final_calibration_tradeoff.csv", index=False)
    save_json(out / "calibration_registry.json", cal_registry)

    # --- XAI Local Cases (Benign Correct, Attack Correct, False Alarm, Missed Attack) + Drift + Fidelity ---
    xai_cases = {}
    drift_rows = []
    fid_rows = []
    for model_id, ds_dir, run_root, pat in [
        ("v2_robust_derpp_a05_b15", m1 / "v2_robust_s2026", m2 / "stageB_forgetting_opt", "v2_robust_derpp_a05_b15_s{s}"),
        ("v2_robust_er_class_balanced", m1 / "v2_robust_s2026", m2 / "stageB_forgetting_opt", "v2_robust_er_class_balanced_s{s}"),
        ("v2_no_number_corr95_c2029_val_selected", m1 / "v2_no_number_corr95_s2029", m2 / "stageD_confirm2029", "v2_no_number_corr95_c2029_val_selected_s{s}"),
    ]:
        with np.load(ds_dir / "dataset.npz", allow_pickle=False) as loaded:
            data = {k: loaded[k] for k in loaded.files}
        run_dir = run_root / pat.format(s=42)
        cal_cfg = json.loads((cal_dir / f"{model_id}_s42_calibration.json").read_text(encoding="utf-8"))
        m4, ckpt4, meta, _ = load_strict_bundle(ds_dir, run_dir, task=4)
        prob_cal = SeenProbabilities(m4, ckpt4["seen"], temperature=cal_cfg["temperature"])
        bg = data["x"][data["background"]]

        test_ids = data["test"]
        x_test, y_test = data["x"][test_ids], data["y"][test_ids]
        with torch.no_grad():
            logits = m4(torch.as_tensor(x_test, dtype=torch.float32)).numpy()
        preds, probs = apply_calibrated_threshold(logits, cal_cfg["temperature"], cal_cfg["alert_threshold"])

        # Pick 1 representative from each of the 4 diagnostic categories
        cat_masks = {
            "benign_correct": (y_test == 0) & (preds == 0),
            "attack_correct": (y_test != 0) & (preds == y_test),
            "false_alarm": (y_test == 0) & (preds != 0),
            "missed_attack": (y_test != 0) & (preds == 0),
        }
        cases = {}
        for cname, mask in cat_masks.items():
            idxs = np.flatnonzero(mask)
            if len(idxs) == 0:
                continue
            pos = int(idxs[0])
            target_c = int(preds[pos])
            eg = expected_gradients(prob_cal, x_test[pos:pos + 1], bg, target_class=target_c, nsamples=150, seed=2026)[0]
            top5 = np.argsort(np.abs(eg))[-5:][::-1]
            cases[cname] = {
                "sample_id": str(data["ids"][test_ids[pos]]),
                "true_class": CLASSES[int(y_test[pos])],
                "predicted_class": CLASSES[int(preds[pos])],
                "calibrated_attack_prob": float(1.0 - probs[pos, 0]),
                "explained_class": CLASSES[target_c],
                "top5_contributions": [
                    {"feature": meta["features"][j], "contribution": float(eg[j])} for j in top5
                ],
            }
        xai_cases[model_id] = cases

        # T1 -> T4 Drift (Prob vs Raw Logit) on 60 Benign+Recon test samples
        sel = np.concatenate([test_ids[data["y"][test_ids] == 0][:30], test_ids[data["y"][test_ids] == 1][:30]])
        x_sel = data["x"][sel]
        m1_t, ckpt1, _, _ = load_strict_bundle(ds_dir, run_dir, task=1)
        for mode in ("prob", "logit"):
            w1 = SeenProbabilities(m1_t, ckpt1["seen"]) if mode == "prob" else RawLogitOutput(m1_t)
            w4 = SeenProbabilities(m4, ckpt4["seen"]) if mode == "prob" else RawLogitOutput(m4)
            a1 = expected_gradients(w1, x_sel, bg, target_class=0, nsamples=120, seed=2026)
            a4 = expected_gradients(w4, x_sel, bg, target_class=0, nsamples=120, seed=2026)
            dm = drift_metrics(a1, a4, top_k=10)
            drift_rows.append({"model": model_id, "output_mode": mode, **dm})

        # Fidelity (EG vs IG)
        ref_med = np.median(data["x"][data["train"][data["y"][data["train"]] < 2]], axis=0)
        x_f = data["x"][test_ids[data["y"][test_ids] == 0][:40]]
        eg_f = expected_gradients(prob_cal, x_f, bg, target_class=0, nsamples=120, seed=2026)
        ig_f = integrated_gradients(prob_cal, x_f, bg.mean(axis=0), target_class=0, steps=40)
        agree = drift_metrics(eg_f, ig_f, top_k=10)["global_cosine_similarity"]
        for r in evaluate_fidelity(prob_cal, x_f, eg_f, ref_med, target_class=0, ks=(3, 10)):
            fid_rows.append({"model": model_id, "eg_vs_ig_cosine": agree, **r})

    save_json(out / "local_explanations_cases.json", xai_cases)
    pd.DataFrame(drift_rows).to_csv(out / "final_xai_drift.csv", index=False)
    pd.DataFrame(fid_rows).to_csv(out / "final_xai_fidelity.csv", index=False)

    # Markdown Summary
    md = [
        "# Báo cáo Xác minh Cuối cùng, Calibration & XAI — Thành viên 3",
        "",
        f"- Thời gian chạy: `{time.perf_counter() - t0:.1f}s` | Toàn bộ checkpoint được xác minh khớp 100% `dataset_id`, `features` và Macro-F1 tính lại.",
        "",
        "## 1. Bảng Metrics Xác minh trên Các Mô hình Pareto Chính thức (3 seed)",
        "| Mô hình | Dim | Macro-F1 | BWT | Forgetting | AIA | PR-AUC | FAR trước→sau | ADR sau (%) | ECE trước→sau |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in [s[0] for s in specs]:
        e = eval_df[eval_df["model"] == model_id]
        c = cal_df[cal_df["model"] == model_id]
        md.append(
            f"| `{model_id}` | {int(e['dim'].iloc[0])} | **{fmt(e['macro_f1'])}** | {fmt(e['bwt'])} | "
            f"{fmt(e['forgetting'])} | {fmt(e['aia'])} | {e['pr_auc'].mean():.4f} | "
            f"**{c['far_before'].mean()*100:.2f}%→{c['far_after'].mean()*100:.2f}%** | "
            f"{c['adr_after'].mean()*100:.2f}% | {c['ece_before'].mean():.4f}→{c['ece_after'].mean():.4f} |"
        )
    (out / "member3_final_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"MEMBER3_FINAL_HANDOVER_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
