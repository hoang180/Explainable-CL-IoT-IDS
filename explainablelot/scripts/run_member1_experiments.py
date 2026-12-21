"""Run Member 1 data upgrade experiments: leakage fix, preprocessing, Number ablation,
feature selection, held-out confirmation split, dataset size sensitivity, and imbalanced eval.

Keeps MLP (hidden=[128, 64]) and Experience Replay (ER-2000) untouched to isolate data effects.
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
from sklearn.metrics import f1_score, precision_score, recall_score
import torch

from src.data import save_json, stratified_split
from src.leakage import audit_dataset_leakage, deduplicate_clean_indices
from src.model import MLP
from src.preprocessing import fit_flexible_pipeline, transform_with_pipeline
from src.protocol import CLASSES, audit_splits, file_sha256
from src.train import predict, run


CONFIGS = [
    {"name": "v2_clean_standard", "method": "standard"},
    {"name": "v2_minmax", "method": "minmax"},
    {"name": "v2_robust", "method": "robust"},
    {"name": "v2_log_standard", "method": "log_standard"},
    {"name": "v2_standard_clip10", "method": "standard_clip", "clip_value": 10.0},
    {"name": "v2_standard_clip5", "method": "standard_clip", "clip_value": 5.0},
    {"name": "v2_pca95", "method": "standard", "pca_variance": 0.95},
    {"name": "v2_no_number_standard", "method": "standard", "drop_features": ["Number"]},
    {"name": "v2_no_number_log_standard", "method": "log_standard", "drop_features": ["Number"]},
    {"name": "v2_corr_prune95", "method": "standard", "corr_threshold": 0.95},
    {"name": "v2_no_number_corr95", "method": "standard", "drop_features": ["Number"], "corr_threshold": 0.95},
]


def build_versioned_dataset(raw_arr, y_arr, ids_arr, features, split_seed, cfg_spec, out_dir):
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = stratified_split(y_arr, split_seed)
    t1 = train[y_arr[train] < 2]
    raw_df = pd.DataFrame(raw_arr, columns=features)
    pipeline = fit_flexible_pipeline(
        raw_df,
        t1,
        method=cfg_spec["method"],
        clip_value=cfg_spec.get("clip_value"),
        drop_features=cfg_spec.get("drop_features"),
        corr_threshold=cfg_spec.get("corr_threshold"),
        pca_variance=cfg_spec.get("pca_variance"),
        seed=split_seed,
    )
    x = transform_with_pipeline(raw_df, pipeline)
    rng = np.random.default_rng(split_seed)
    background = np.concatenate([
        rng.choice(train[y_arr[train] == c], min(50, int((y_arr[train] == c).sum())), replace=False)
        for c in (0, 1)
    ])
    audit_splits(train, val, test, background, y_arr)
    # Fail-fast leakage audit on transformed inputs (note: heavy clipping/PCA/drop may collapse vectors;
    # we audit raw float32 strictly fail-fast, and record transformed overlap transparently).
    raw_audit = audit_dataset_leakage(
        raw_arr, x, y_arr, train, val, test, background=background, fail_fast=False
    )
    if raw_audit["raw_float32_cross_split"]["total_cross_split"] > 0:
        raise ValueError(f"Raw float32 cross-split leakage detected in {cfg_spec['name']}")

    npz_path = out_dir / "dataset.npz"
    np.savez_compressed(
        npz_path, x=x, y=y_arr, ids=ids_arr, train=train, val=val, test=test,
        background=background, raw=raw_df[pipeline["features"]].to_numpy(dtype=np.float64),
    )
    dataset_id = file_sha256(npz_path)
    pipeline["dataset_id"] = dataset_id
    joblib.dump(pipeline, out_dir / "pipeline.joblib")
    prep_seconds = time.perf_counter() - t0
    meta = {
        "name": cfg_spec["name"],
        "dataset_version": "v2_clean_float32",
        "dataset_id": dataset_id,
        "split_seed": split_seed,
        "synthetic": False,
        "config": cfg_spec,
        "features": pipeline["output_features"],
        "selected_raw_features": pipeline["features"],
        "dropped_explicit": pipeline["dropped_explicit"],
        "dropped_high_corr_t1": pipeline["dropped_high_corr_t1"],
        "output_dim": pipeline["output_dim"],
        "prep_seconds": prep_seconds,
        "dataset_mb": npz_path.stat().st_size / (1024 * 1024),
        "leakage_audit": raw_audit,
    }
    save_json(out_dir / "metadata.json", meta)
    data = {"x": x, "y": y_arr, "ids": ids_arr, "train": train, "val": val, "test": test, "background": background}
    return data, meta


def eval_imbalanced(checkpoint_path, data, device, benign_ratio=0.80, seed=2026):
    """Evaluate a T4 checkpoint on a realistic imbalanced test sample (80% Benign / 20% Attack)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = MLP(data["x"].shape[1], ckpt["hidden"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    test_ids = data["test"]
    y = data["y"]
    benign_ids = test_ids[y[test_ids] == 0]
    n_benign = len(benign_ids)
    # 80% benign => total attack = 0.25 * n_benign => each of 4 attack classes gets 1/16 * n_benign
    per_attack = max(1, int(round((n_benign * (1.0 - benign_ratio) / benign_ratio) / 4.0)))
    rng = np.random.default_rng(seed)
    chosen = [benign_ids]
    for c in range(1, 5):
        pool = test_ids[y[test_ids] == c]
        chosen.append(rng.choice(pool, min(per_attack, len(pool)), replace=False))
    eval_ids = np.concatenate(chosen)
    actual = y[eval_ids]
    pred = predict(model, data["x"], eval_ids, 5, device)
    bin_actual = (actual != 0).astype(int)
    bin_pred = (pred != 0).astype(int)
    return {
        "imbal_macro_f1": float(f1_score(actual, pred, average="macro", zero_division=0)),
        "imbal_attack_precision": float(precision_score(bin_actual, bin_pred, zero_division=0)),
        "imbal_attack_recall": float(recall_score(bin_actual, bin_pred, zero_division=0)),
        "imbal_attack_f1": float(f1_score(bin_actual, bin_pred, zero_division=0)),
        "imbal_far_benign": float(np.mean(pred[actual == 0] != 0)),
    }


def fmt(series):
    arr = np.asarray(series, dtype=np.float64)
    if len(arr) <= 1:
        return f"{arr.mean():.4f}"
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--baseline-runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, default=Path("configs/default.json"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    train_cfg = json.loads(args.train_config.read_text(encoding="utf-8"))
    torch.set_num_threads(train_cfg["threads"])
    device = torch.device(train_cfg["device"])
    seeds = train_cfg["seeds"]
    capacity = 2000

    src_meta = json.loads((args.source_data / "metadata.json").read_text(encoding="utf-8"))
    features = src_meta["features"]
    with np.load(args.source_data / "dataset.npz", allow_pickle=False) as loaded:
        raw_orig = loaded["raw"]
        y_orig = loaded["y"]
        ids_orig = loaded["ids"]

    # Clean float32 deduplication ONCE before any split (49,997 rows)
    clean_idx = deduplicate_clean_indices(raw_orig, y_orig, dtype=np.float32)
    raw_clean = raw_orig[clean_idx]
    y_clean = y_orig[clean_idx]
    ids_clean = ids_orig[clean_idx]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ds_root = out / "datasets"
    runs_root = out / "runs_split2026"
    runs_root.mkdir(exist_ok=True)

    # 0. Collect existing v1 leaky baseline (50,000 rows, split 2026)
    rows = []
    for seed in seeds:
        d = args.baseline_runs / f"er_b{capacity}_s{seed}"
        recs = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        fgt = json.loads((d / "forgetting.json").read_text(encoding="utf-8"))["class_recall_forgetting"]
        final = dict(recs[-1])
        rows.append({
            "config": "baseline_v1_leaky_50k",
            "split_seed": 2026,
            "seed": seed,
            "n_rows": int(len(y_orig)),
            "output_dim": len(features),
            "prep_seconds": 0.0,
            "dataset_mb": (args.source_data / "dataset.npz").stat().st_size / (1024 * 1024),
            "val_macro_f1": final["best_val_macro_f1"],
            "test_macro_f1": final["macro_f1"],
            "forgetting": fgt,
            "far_benign": final["benign_false_alarm_rate"],
            "recall_Benign": final["recall_Benign"],
            "recall_Recon": final["recall_Recon"],
            "recall_DoS": final["recall_DoS"],
            "recall_DDoS": final["recall_DDoS"],
            "recall_Mirai": final["recall_Mirai"],
            "train_seconds_t4": final["train_seconds"],
            "transformed_cross_split_overlap": 1,
        })

    # 1. Run all 11 preprocessing & ablation configs on split 2026
    built_datasets = {}
    for spec in CONFIGS:
        name = spec["name"]
        print(f"=== Running config: {name} (split 2026) ===", flush=True)
        data, meta = build_versioned_dataset(
            raw_clean, y_clean, ids_clean, features, 2026, spec, ds_root / f"{name}_s2026"
        )
        built_datasets[name] = (data, meta)
        cfg_run_dir = runs_root / name
        cfg_run_dir.mkdir(exist_ok=True)
        for seed in seeds:
            recs = run(data, meta, train_cfg, seed, "er", capacity, cfg_run_dir)
            fgt = json.loads((cfg_run_dir / f"er_b{capacity}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            rows.append({
                "config": name,
                "split_seed": 2026,
                "seed": seed,
                "n_rows": int(len(y_clean)),
                "output_dim": meta["output_dim"],
                "prep_seconds": meta["prep_seconds"],
                "dataset_mb": meta["dataset_mb"],
                "val_macro_f1": final["best_val_macro_f1"],
                "test_macro_f1": final["macro_f1"],
                "forgetting": fgt,
                "far_benign": final["benign_false_alarm_rate"],
                "recall_Benign": final["recall_Benign"],
                "recall_Recon": final["recall_Recon"],
                "recall_DoS": final["recall_DoS"],
                "recall_DDoS": final["recall_DDoS"],
                "recall_Mirai": final["recall_Mirai"],
                "train_seconds_t4": final["train_seconds"],
                "transformed_cross_split_overlap": meta["leakage_audit"]["transformed_float32_cross_split"]["total_cross_split"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out / "preprocessing_and_ablation_split2026.csv", index=False)

    # Select best preprocessing config strictly by MEAN VALIDATION Macro-F1 (never test!)
    val_ranking = (
        df[df["config"] != "baseline_v1_leaky_50k"]
        .groupby("config")["val_macro_f1"]
        .mean()
        .sort_values(ascending=False)
    )
    best_cfg_name = str(val_ranking.index[0])
    print(f"=== Validation-selected best config: {best_cfg_name} (val Macro-F1={val_ranking.iloc[0]:.4f}) ===", flush=True)

    # 2. Independent Confirmation Split (seed 2029) — NOT used for selection
    confirm_names = list(dict.fromkeys(["v2_clean_standard", best_cfg_name, "v2_no_number_standard"]))
    confirm_dir = out / "runs_confirm_split2029"
    confirm_dir.mkdir(exist_ok=True)
    confirm_rows = []
    spec_map = {s["name"]: s for s in CONFIGS}
    for name in confirm_names:
        print(f"=== Confirmation split 2029: {name} ===", flush=True)
        data, meta = build_versioned_dataset(
            raw_clean, y_clean, ids_clean, features, 2029, spec_map[name], ds_root / f"{name}_s2029"
        )
        sub_dir = confirm_dir / name
        sub_dir.mkdir(exist_ok=True)
        for seed in seeds:
            recs = run(data, meta, train_cfg, seed, "er", capacity, sub_dir)
            fgt = json.loads((sub_dir / f"er_b{capacity}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            imbal = eval_imbalanced(sub_dir / f"er_b{capacity}_s{seed}/T4.pt", data, device)
            confirm_rows.append({
                "config": name,
                "split_seed": 2029,
                "seed": seed,
                "val_macro_f1": final["best_val_macro_f1"],
                "test_macro_f1": final["macro_f1"],
                "forgetting": fgt,
                "far_benign": final["benign_false_alarm_rate"],
                "recall_DoS": final["recall_DoS"],
                "recall_DDoS": final["recall_DDoS"],
                **imbal,
            })
    confirm_df = pd.DataFrame(confirm_rows)
    confirm_df.to_csv(out / "confirmation_split2029_and_imbalanced.csv", index=False)

    # 3. Dataset Size Sensitivity (10,000 vs 25,000 vs 49,997) on v2_clean_standard
    size_dir = out / "runs_size_sensitivity"
    size_dir.mkdir(exist_ok=True)
    size_rows = []
    for per_cls in (2000, 5000):  # 10,000 and 25,000 total rows
        rng = np.random.default_rng(2026)
        sub_idx = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(y_clean == c), per_cls, replace=False) for c in range(5)
        ]))
        tag = f"size_{len(sub_idx)}"
        print(f"=== Size sensitivity: {tag} ===", flush=True)
        data, meta = build_versioned_dataset(
            raw_clean[sub_idx], y_clean[sub_idx], ids_clean[sub_idx],
            features, 2026, {"name": tag, "method": "standard"}, ds_root / tag
        )
        sub_run = size_dir / tag
        sub_run.mkdir(exist_ok=True)
        for seed in seeds:
            recs = run(data, meta, train_cfg, seed, "er", capacity, sub_run)
            fgt = json.loads((sub_run / f"er_b{capacity}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            size_rows.append({
                "dataset_size": len(sub_idx),
                "per_class": per_cls,
                "seed": seed,
                "test_macro_f1": final["macro_f1"],
                "forgetting": fgt,
                "far_benign": final["benign_false_alarm_rate"],
                "dataset_mb": meta["dataset_mb"],
                "prep_seconds": meta["prep_seconds"],
            })
    # Append full 49,997 size from v2_clean_standard
    for _, r in df[df["config"] == "v2_clean_standard"].iterrows():
        size_rows.append({
            "dataset_size": int(r["n_rows"]),
            "per_class": 10000,
            "seed": int(r["seed"]),
            "test_macro_f1": float(r["test_macro_f1"]),
            "forgetting": float(r["forgetting"]),
            "far_benign": float(r["far_benign"]),
            "dataset_mb": float(r["dataset_mb"]),
            "prep_seconds": float(r["prep_seconds"]),
        })
    size_df = pd.DataFrame(size_rows)
    size_df.to_csv(out / "dataset_size_sensitivity.csv", index=False)

    # --- Plot comparison chart ---
    summary_order = ["baseline_v1_leaky_50k"] + [s["name"] for s in CONFIGS]
    means = [df[df["config"] == c]["test_macro_f1"].mean() for c in summary_order]
    stds = [df[df["config"] == c]["test_macro_f1"].std(ddof=1) for c in summary_order]
    fars = [df[df["config"] == c]["far_benign"].mean() for c in summary_order]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    y_pos = np.arange(len(summary_order))
    axes[0].barh(y_pos, means, xerr=stds, color="#2563eb", alpha=0.85)
    axes[0].set_yticks(y_pos, summary_order, fontsize=8)
    axes[0].set_xlim(max(0.5, min(means) - 0.05), min(1.0, max(means) + 0.04))
    axes[0].set_xlabel("Test Macro-F1 (T4, ER-2000, 3 seeds)")
    axes[0].set_title("Preprocessing & Feature Ablation — Macro-F1")
    axes[1].barh(y_pos, [f * 100 for f in fars], color="#dc2626", alpha=0.8)
    axes[1].set_yticks(y_pos, [""] * len(summary_order))
    axes[1].set_xlabel("Benign False Alarm Rate (%)")
    axes[1].set_title("Benign FAR (%) Across Data Configurations")
    fig.tight_layout()
    fig.savefig(out / "preprocessing_ablation_comparison.png", dpi=150)
    plt.close(fig)

    # --- Markdown Summary Report ---
    md = [
        "# Báo cáo Thực nghiệm Nâng cấp Pipeline Dữ liệu (Thành viên 1)",
        "",
        f"- Thời gian chạy toàn bộ thực nghiệm: `{time.perf_counter() - t_start:.1f}s`",
        f"- Thuật toán giữ cố định: `MLP (hidden=[128, 64])` + `ER-2000`, 3 seeds `{seeds}`.",
        f"- Cấu hình được chọn theo **Validation Macro-F1** (split `2026`): **`{best_cfg_name}`** (`val Macro-F1 = {val_ranking.iloc[0]:.4f}`).",
        "",
        "## 1. Bảng So sánh Preprocessing, Sửa Float32 Leakage & Ablation Study (Split 2026)",
        "| Cấu hình | Dim | Val Macro-F1 | Test Macro-F1 | Forgetting | FAR Benign | Recall DoS | Recall DDoS | Overlap (x) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in summary_order:
        sub = df[df["config"] == name]
        md.append(
            f"| `{name}` | {int(sub['output_dim'].iloc[0])} | {fmt(sub['val_macro_f1'])} | "
            f"**{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} | "
            f"{fmt(sub['recall_DoS'])} | {fmt(sub['recall_DDoS'])} | {int(sub['transformed_cross_split_overlap'].iloc[0])} |"
        )

    md.extend([
        "",
        "## 2. Đánh giá Xác nhận Độc lập (Held-out Split `2029`) & Đánh giá Mất cân bằng (80% Benign / 20% Attack)",
        "| Cấu hình | Test Macro-F1 (Balanced) | Forgetting | FAR Benign | Imbalanced Macro-F1 | Imbalanced Attack Prec | Imbalanced Attack Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name in confirm_names:
        sub = confirm_df[confirm_df["config"] == name]
        md.append(
            f"| `{name}` | **{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} | "
            f"{fmt(sub['imbal_macro_f1'])} | {fmt(sub['imbal_attack_precision'])} | {fmt(sub['imbal_attack_recall'])} |"
        )

    md.extend([
        "",
        "## 3. Độ nhạy theo Kích thước Tập dữ liệu (`v2_clean_standard`, Split 2026)",
        "| Tổng số mẫu | Test Macro-F1 | Forgetting | FAR Benign | Kích thước NPZ (MB) | Thời gian prep (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for sz in sorted(size_df["dataset_size"].unique()):
        sub = size_df[size_df["dataset_size"] == sz]
        md.append(
            f"| {sz:,} | {fmt(sub['test_macro_f1'])} | {fmt(sub['forgetting'])} | "
            f"{fmt(sub['far_benign'])} | {sub['dataset_mb'].mean():.2f} | {sub['prep_seconds'].mean():.2f} |"
        )

    (out / "member1_experiments_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"MEMBER1_EXPERIMENTS_DONE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
