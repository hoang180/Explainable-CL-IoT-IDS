"""Member 2 Continual Learning Upgrade Experiment Suite.

Runs staged, controlled real-data experiments on CIC-IoT2023 without overwriting any v1 artifacts:
  1. Baseline reproducibility audit (re-run ER-2000 vs frozen v1 artifacts)
  2. CL Algorithms comparison (Fine-tuning, EWC, LwF, ER, ER+KD, DER++, Joint) + Memory Table
  3. 6 Replay Buffer Strategies + DER++ capacity sweep (500 / 2000 / 5000)
  4. 4 Task Orders (A, B, C, D) comparing ER vs DER++
  5. Backbone Architectures (MLP, DeepMLP, ResidualMLP) & Training Optimization (selected by Val)
  6. Controlled Integration with Member 1's v2 clean datasets (v2_robust, v2_no_number_corr95)
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.cl_methods import estimate_memory_bytes
from src.data import save_json
from src.protocol import CLASSES, TASKS, audit_splits, file_sha256
from src.train import run


TASK_ORDERS = {
    "A_BenignRecon_DoS_DDoS_Mirai": [[0, 1], [2], [3], [4]],
    "B_BenignRecon_Mirai_DoS_DDoS": [[0, 1], [4], [2], [3]],
    "C_BenignDoS_Recon_Mirai_DDoS": [[0, 2], [1], [4], [3]],
    "D_BenignDDoS_Mirai_Recon_DoS": [[0, 3], [4], [1], [2]],
}


def fmt(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return f"{arr.mean():.4f}"
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def git_version(root):
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def load_processed(data_dir):
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    if file_sha256(data_dir / "dataset.npz") != meta["dataset_id"]:
        raise ValueError(f"Dataset hash mismatch in {data_dir}")
    with np.load(data_dir / "dataset.npz", allow_pickle=False) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    audit_splits(data["train"], data["val"], data["test"], data["background"], data["y"])
    return data, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-data", type=Path, required=True)
    parser.add_argument("--baseline-runs", type=Path, required=True)
    parser.add_argument("--member1-datasets", type=Path, help="Optional Member 1 v2 datasets directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["threads"])
    seeds = cfg["seeds"]

    data, meta = load_processed(args.baseline_data)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)

    # Save 12-field Experiment Manifest
    env_meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": cfg["device"],
        "packages": {p: importlib.metadata.version(p) for p in ["torch", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib"]},
    }
    manifest = {
        "experiment_id": out.name,
        "dataset_id": meta["dataset_id"],
        "source_code_version": git_version(Path(__file__).resolve().parents[2]),
        "model_configuration": {"default_arch": "mlp", "hidden": cfg["hidden"], "lr": cfg["lr"],
                                "batch_size": cfg["batch_size"], "replay_batch_size": cfg["replay_batch_size"],
                                "epochs": cfg["epochs"], "patience": cfg["patience"]},
        "training_seeds": seeds,
        "split_seed": meta.get("seed", 2026),
        "task_orders": TASK_ORDERS,
        "replay_strategies": ["random_balanced", "reservoir", "herding", "kmeans", "diversity", "uncertainty"],
        "buffer_capacities": [0, 500, 2000, 5000],
        "environment_metadata": env_meta,
    }
    save_json(out / "experiment_manifest.json", manifest)

    # Helper to load stored v1 baseline metrics
    stored_v1 = pd.read_csv(args.baseline_runs / "metrics.csv")

    # --- PART 1 & 2: Baseline Reproducibility + CL Algorithms Comparison ---
    print("=== [1/6] Reproducibility Check & CL Algorithms (EWC, LwF, ER, ER+KD, DER++) ===", flush=True)
    cl_dir = out / "cl_algorithms"
    cl_dir.mkdir(exist_ok=True)
    cl_rows = []
    per_task_curves = {}  # method -> {task: [f1_per_seed]}

    # Include frozen finetune & joint from v1
    for m, cap in [("finetune", 0), ("joint", 0)]:
        per_task_curves[m] = {t: [] for t in (1, 2, 3, 4)}
        for seed in seeds:
            d = args.baseline_runs / f"{m}_b{cap}_s{seed}"
            recs = json.loads((d / "metrics.json").read_text())
            for r in recs:
                per_task_curves[m][r["task"]].append(r["macro_f1"])
            fgt = json.loads((d / "forgetting.json").read_text())["class_recall_forgetting"] if m != "joint" else np.nan
            final = dict(recs[-1])
            mem = estimate_memory_bytes(13701, data["x"].shape[1], 0, m)
            cl_rows.append({
                "method": m, "buffer": cap, "seed": seed,
                "val_macro_f1": final["best_val_macro_f1"], "test_macro_f1": final["macro_f1"],
                "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                "recall_DoS": final["recall_DoS"], "recall_DDoS": final["recall_DDoS"],
                "train_seconds_total": sum(r["train_seconds"] for r in recs),
                "inference_ms": final["inference_ms_per_sample"],
                **mem,
            })

    algo_specs = [
        ("er", 2000, {}),
        ("ewc", 0, {"ewc_lambda": 100.0}),
        ("lwf", 0, {"kd_lambda": 1.0, "kd_temp": 2.0}),
        ("er_kd", 2000, {"kd_lambda": 0.5, "kd_temp": 2.0}),
        ("derpp", 2000, {"derpp_alpha": 0.2, "derpp_beta": 1.0}),
    ]
    for method, cap, kwargs in algo_specs:
        per_task_curves[method] = {t: [] for t in (1, 2, 3, 4)}
        for seed in seeds:
            recs = run(data, meta, cfg, seed, method, cap, cl_dir, **kwargs)
            for r in recs:
                per_task_curves[method][r["task"]].append(r["macro_f1"])
            fgt = json.loads((cl_dir / f"{method}_b{cap}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            mem = estimate_memory_bytes(final["num_params"], data["x"].shape[1], final["buffer_actual"], method)
            cl_rows.append({
                "method": method, "buffer": cap, "seed": seed,
                "val_macro_f1": final["best_val_macro_f1"], "test_macro_f1": final["macro_f1"],
                "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                "recall_DoS": final["recall_DoS"], "recall_DDoS": final["recall_DDoS"],
                "train_seconds_total": sum(r["train_seconds"] for r in recs),
                "inference_ms": final["inference_ms_per_sample"],
                **mem,
            })
    cl_df = pd.DataFrame(cl_rows)
    cl_df.to_csv(out / "cl_algorithms_comparison.csv", index=False)

    # Reproducibility diff of ER-2000 vs stored v1
    v1_er = stored_v1[(stored_v1["method"] == "er") & (stored_v1["buffer"] == 2000) & (stored_v1["task"] == 4)]["macro_f1"].mean()
    repro_er = cl_df[cl_df["method"] == "er"]["test_macro_f1"].mean()
    repro_info = {
        "v1_stored_er2000_macro_f1": float(v1_er),
        "reproduced_er2000_macro_f1": float(repro_er),
        "abs_diff": float(abs(v1_er - repro_er)),
        "v1_env": "Python 3.13.13, torch 2.15.0, numpy 2.5.4",
        "current_env": f"Python {env_meta['python']}, torch {env_meta['packages']['torch']}, numpy {env_meta['packages']['numpy']}",
    }
    save_json(out / "reproducibility_audit.json", repro_info)

    # --- PART 3: 6 Replay Buffer Strategies (ER-2000) + DER++ Buffer Capacity Sweep (500/2000/5000) ---
    print("=== [2/6] Comparing 6 Replay Buffer Strategies (ER-2000) & DER++ Capacities ===", flush=True)
    buf_dir = out / "buffer_strategies"
    buf_dir.mkdir(exist_ok=True)
    buf_rows = []
    # Reuse random_balanced from cl_df ("er")
    for _, r in cl_df[cl_df["method"] == "er"].iterrows():
        buf_rows.append({"strategy": "random_balanced", "seed": int(r["seed"]),
                         "val_macro_f1": r["val_macro_f1"], "test_macro_f1": r["test_macro_f1"],
                         "forgetting": r["forgetting"], "far_benign": r["far_benign"],
                         "recall_DDoS": r["recall_DDoS"], "train_seconds_total": r["train_seconds_total"]})
    for strat in ("reservoir", "herding", "kmeans", "diversity", "uncertainty"):
        for seed in seeds:
            recs = run(data, meta, cfg, seed, "er", 2000, buf_dir,
                       buffer_strategy=strat, dir_name=f"er_{strat}_b2000_s{seed}")
            fgt = json.loads((buf_dir / f"er_{strat}_b2000_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            buf_rows.append({
                "strategy": strat, "seed": seed,
                "val_macro_f1": final["best_val_macro_f1"], "test_macro_f1": final["macro_f1"],
                "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                "recall_DDoS": final["recall_DDoS"],
                "train_seconds_total": sum(r["train_seconds"] for r in recs),
            })
    buf_df = pd.DataFrame(buf_rows)
    buf_df.to_csv(out / "buffer_strategies_comparison.csv", index=False)

    # Capacity sweep for DER++ (500, 2000, 5000) vs stored ER (500, 2000, 5000)
    cap_dir = out / "capacity_sweep"
    cap_dir.mkdir(exist_ok=True)
    cap_rows = []
    for cap in (500, 2000, 5000):
        # Stored ER
        for seed in seeds:
            d = args.baseline_runs / f"er_b{cap}_s{seed}"
            recs = json.loads((d / "metrics.json").read_text())
            fgt = json.loads((d / "forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            mem = estimate_memory_bytes(13701, data["x"].shape[1], cap, "er")
            cap_rows.append({"method": "er", "buffer": cap, "seed": seed, "test_macro_f1": final["macro_f1"],
                             "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                             "memory_total_kb": mem["total_kb"]})
        # DER++
        if cap == 2000:
            for _, r in cl_df[cl_df["method"] == "derpp"].iterrows():
                cap_rows.append({"method": "derpp", "buffer": 2000, "seed": int(r["seed"]),
                                 "test_macro_f1": r["test_macro_f1"], "forgetting": r["forgetting"],
                                 "far_benign": r["far_benign"], "memory_total_kb": r["total_kb"]})
        else:
            for seed in seeds:
                recs = run(data, meta, cfg, seed, "derpp", cap, cap_dir, derpp_alpha=0.2, derpp_beta=1.0)
                fgt = json.loads((cap_dir / f"derpp_b{cap}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
                final = dict(recs[-1])
                mem = estimate_memory_bytes(final["num_params"], data["x"].shape[1], final["buffer_actual"], "derpp")
                cap_rows.append({"method": "derpp", "buffer": cap, "seed": seed, "test_macro_f1": final["macro_f1"],
                                 "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                                 "memory_total_kb": mem["total_kb"]})
    cap_df = pd.DataFrame(cap_rows)
    cap_df.to_csv(out / "buffer_capacity_sweep.csv", index=False)

    # --- PART 4: 4 Task Orders (A, B, C, D) comparing ER vs DER++ ---
    print("=== [3/6] Evaluating 4 Task Orders (A, B, C, D) for ER vs DER++ ===", flush=True)
    ord_dir = out / "task_orders"
    ord_dir.mkdir(exist_ok=True)
    ord_rows = []
    for order_name, schedule in TASK_ORDERS.items():
        if order_name.startswith("A_"):
            for method in ("er", "derpp"):
                for _, r in cl_df[cl_df["method"] == method].iterrows():
                    ord_rows.append({"order": order_name, "method": method, "seed": int(r["seed"]),
                                     "test_macro_f1": r["test_macro_f1"], "forgetting": r["forgetting"],
                                     "far_benign": r["far_benign"]})
            continue
        sub = ord_dir / order_name
        sub.mkdir(exist_ok=True)
        for method in ("er", "derpp"):
            for seed in seeds:
                recs = run(data, meta, cfg, seed, method, 2000, sub, tasks=schedule)
                fgt = json.loads((sub / f"{method}_b2000_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
                final = dict(recs[-1])
                ord_rows.append({"order": order_name, "method": method, "seed": seed,
                                 "test_macro_f1": final["macro_f1"], "forgetting": fgt,
                                 "far_benign": final["benign_false_alarm_rate"]})
    ord_df = pd.DataFrame(ord_rows)
    ord_df.to_csv(out / "task_orders_comparison.csv", index=False)

    # --- PART 5: Backbone Architectures & Training Optimization (ER-2000 & DER++) ---
    print("=== [4/6] Comparing Architectures (MLP, DeepMLP, ResMLP) & Training Reg ===", flush=True)
    arch_dir = out / "architectures"
    arch_dir.mkdir(exist_ok=True)
    arch_rows = []
    # Reuse baseline MLP (derpp)
    for _, r in cl_df[cl_df["method"] == "derpp"].iterrows():
        arch_rows.append({"spec": "mlp_baseline", "arch": "mlp", "num_params": 13701, "seed": int(r["seed"]),
                          "val_macro_f1": r["val_macro_f1"], "test_macro_f1": r["test_macro_f1"],
                          "forgetting": r["forgetting"], "far_benign": r["far_benign"],
                          "train_seconds_total": r["train_seconds_total"], "inference_ms": r["inference_ms"],
                          "memory_total_kb": r["total_kb"]})
    arch_specs = [
        ("mlp_opt_reg", "mlp", {"dropout": 0.1, "weight_decay": 1e-4, "grad_clip": 1.0, "use_cosine_lr": True}),
        ("deep_mlp", "deep_mlp", {"dropout": 0.1, "weight_decay": 1e-4, "grad_clip": 1.0}),
        ("res_mlp", "res_mlp", {"dropout": 0.1, "weight_decay": 1e-4, "grad_clip": 1.0}),
    ]
    for spec_name, arch, kwargs in arch_specs:
        for seed in seeds:
            recs = run(data, meta, cfg, seed, "derpp", 2000, arch_dir,
                       arch=arch, dir_name=f"{spec_name}_derpp_s{seed}", **kwargs)
            fgt = json.loads((arch_dir / f"{spec_name}_derpp_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
            final = dict(recs[-1])
            arch_rows.append({
                "spec": spec_name, "arch": arch, "num_params": final["num_params"], "seed": seed,
                "val_macro_f1": final["best_val_macro_f1"], "test_macro_f1": final["macro_f1"],
                "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                "train_seconds_total": sum(r["train_seconds"] for r in recs),
                "inference_ms": final["inference_ms_per_sample"],
                "memory_total_kb": final["memory_total_kb"],
            })
    arch_df = pd.DataFrame(arch_rows)
    arch_df.to_csv(out / "architectures_comparison.csv", index=False)

    # --- PART 6: Controlled Integration with Member 1's v2 Clean Datasets ---
    int_rows = []
    if args.member1_datasets and args.member1_datasets.exists():
        print("=== [5/6] Controlled Integration with Member 1 v2 Datasets (ER vs DER++) ===", flush=True)
        int_dir = out / "integration_member1_v2"
        int_dir.mkdir(exist_ok=True)
        for ds_name in ("v2_robust_s2026", "v2_no_number_corr95_s2026"):
            ds_path = args.member1_datasets / ds_name
            if not ds_path.exists():
                continue
            d_v2, m_v2 = load_processed(ds_path)
            for method in ("er", "derpp"):
                for seed in seeds:
                    recs = run(d_v2, m_v2, cfg, seed, method, 2000, int_dir,
                               dir_name=f"{ds_name}_{method}_s{seed}")
                    fgt = json.loads((int_dir / f"{ds_name}_{method}_s{seed}/forgetting.json").read_text())["class_recall_forgetting"]
                    final = dict(recs[-1])
                    int_rows.append({
                        "dataset": ds_name, "dim": d_v2["x"].shape[1], "method": method, "seed": seed,
                        "val_macro_f1": final["best_val_macro_f1"], "test_macro_f1": final["macro_f1"],
                        "forgetting": fgt, "far_benign": final["benign_false_alarm_rate"],
                        "recall_DoS": final["recall_DoS"], "recall_DDoS": final["recall_DDoS"],
                    })
        int_df = pd.DataFrame(int_rows)
        int_df.to_csv(out / "integration_member1_v2.csv", index=False)
    else:
        int_df = pd.DataFrame()

    # --- PART 7: Plots & Markdown Report ---
    print("=== [6/6] Generating Charts & Member 2 Report ===", flush=True)
    # Plot 1: CL methods across T1..T4
    fig, ax = plt.subplots(figsize=(9, 5))
    tasks_x = [1, 2, 3, 4]
    for method, label in [("finetune", "Fine-tuning"), ("ewc", "EWC (λ=100)"),
                          ("lwf", "LwF (T=2)"), ("er", "ER-2000"),
                          ("er_kd", "ER-2000 + KD"), ("derpp", "DER++-2000")]:
        means = [np.mean(per_task_curves[method][t]) for t in tasks_x]
        stds = [np.std(per_task_curves[method][t], ddof=1) for t in tasks_x]
        ax.errorbar(tasks_x, means, yerr=stds, marker="o", capsize=3, label=label)
    ax.axhline(cl_df[cl_df["method"] == "joint"]["test_macro_f1"].mean(), ls="--", color="black", label="Joint (Offline)")
    ax.set_xticks(tasks_x, ["T1\n(Benign+Recon)", "T2\n(+DoS)", "T3\n(+DDoS)", "T4\n(+Mirai)"])
    ax.set_ylabel("Test Macro-F1 (seen classes)")
    ax.set_title("Continual Learning Algorithms Across Tasks (CIC-IoT2023, 3 seeds)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "cl_methods_by_task.png", dpi=150)
    plt.close(fig)

    # Plot 2: 4 Task Orders ER vs DER++
    fig, ax = plt.subplots(figsize=(9, 5))
    orders = list(TASK_ORDERS.keys())
    short_labels = ["Order A\n(Default)", "Order B\n(Mirai 1st)", "Order C\n(DoS in T1)", "Order D\n(DDoS in T1)"]
    x_pos = np.arange(len(orders))
    er_m = [ord_df[(ord_df["order"] == o) & (ord_df["method"] == "er")]["test_macro_f1"].mean() for o in orders]
    er_s = [ord_df[(ord_df["order"] == o) & (ord_df["method"] == "er")]["test_macro_f1"].std(ddof=1) for o in orders]
    dp_m = [ord_df[(ord_df["order"] == o) & (ord_df["method"] == "derpp")]["test_macro_f1"].mean() for o in orders]
    dp_s = [ord_df[(ord_df["order"] == o) & (ord_df["method"] == "derpp")]["test_macro_f1"].std(ddof=1) for o in orders]
    ax.bar(x_pos - 0.18, er_m, 0.35, yerr=er_s, capsize=3, label="ER-2000", color="#3b82f6")
    ax.bar(x_pos + 0.18, dp_m, 0.35, yerr=dp_s, capsize=3, label="DER++-2000", color="#10b981")
    ax.set_xticks(x_pos, short_labels)
    ax.set_ylim(0.65, 0.85)
    ax.set_ylabel("Final Test Macro-F1 (T4)")
    ax.set_title("Task-Order Sensitivity Across 4 Class Permutations (ER-2000 vs DER++-2000)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "task_orders_comparison.png", dpi=150)
    plt.close(fig)

    # Markdown Report
    md = [
        "# Báo cáo Nâng cấp Hệ thống Continual Learning (Thành viên 2)",
        "",
        f"- Thời gian chạy: `{time.perf_counter() - t0:.1f}s` | Git commit: `{manifest['source_code_version']}` | Seeds: `{seeds}`",
        f"- Kiểm tra tái lập ER-2000 trên baseline đóng băng: lưu trữ v1 = `{repro_info['v1_stored_er2000_macro_f1']:.4f}` vs chạy lại = `{repro_info['reproduced_er2000_macro_f1']:.4f}` (chênh lệch tuyệt đối `{repro_info['abs_diff']:.4f}`, khác phiên bản `{repro_info['v1_env']}` vs `{repro_info['current_env']}`).",
        "",
        "## 1. So sánh Các Thuật toán Continual Learning & Chi phí Bộ nhớ (Baseline MLP 13.701 tham số)",
        "| Thuật toán | Buffer | Test Macro-F1 | Forgetting | FAR Benign | Recall DoS | Recall DDoS | Train (s) | Tổng Bộ nhớ (KB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ("finetune", "ewc", "lwf", "er", "er_kd", "derpp", "joint"):
        sub = cl_df[cl_df["method"] == m]
        fgt = "—" if m == "joint" else fmt(sub["forgetting"])
        md.append(
            f"| `{m}` | {int(sub['buffer'].iloc[0])} | **{fmt(sub['test_macro_f1'])}** | {fgt} | "
            f"{fmt(sub['far_benign'])} | {fmt(sub['recall_DoS'])} | {fmt(sub['recall_DDoS'])} | "
            f"{sub['train_seconds_total'].mean():.1f} | {sub['total_kb'].iloc[0]:.1f} |"
        )

    md.extend([
        "",
        "## 2. So sánh 6 Chiến lược Replay Buffer (ER-2000)",
        "| Chiến lược Buffer | Val Macro-F1 | Test Macro-F1 | Forgetting | FAR Benign | Recall DDoS | Train (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for strat in ("random_balanced", "reservoir", "herding", "kmeans", "diversity", "uncertainty"):
        sub = buf_df[buf_df["strategy"] == strat]
        md.append(
            f"| `{strat}` | {fmt(sub['val_macro_f1'])} | **{fmt(sub['test_macro_f1'])}** | "
            f"{fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} | {fmt(sub['recall_DDoS'])} | {sub['train_seconds_total'].mean():.1f} |"
        )

    md.extend([
        "",
        "## 3. Ảnh hưởng Dung lượng Buffer (`500 / 2.000 / 5.000`) — ER vs DER++",
        "| Phương pháp | Buffer | Test Macro-F1 | Forgetting | FAR Benign | Tổng Bộ nhớ (KB) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cap in (500, 2000, 5000):
        for m in ("er", "derpp"):
            sub = cap_df[(cap_df["method"] == m) & (cap_df["buffer"] == cap)]
            md.append(
                f"| `{m}` | {cap} | **{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | "
                f"{fmt(sub['far_benign'])} | {sub['memory_total_kb'].iloc[0]:.1f} |"
            )

    md.extend([
        "",
        "## 4. Độ nhạy trên 4 Thứ tự Task (A, B, C, D — Buffer 2.000)",
        "| Thứ tự Task | Phương pháp | Test Macro-F1 | Forgetting | FAR Benign |",
        "|---|---|---:|---:|---:|",
    ])
    for order_name in TASK_ORDERS:
        for m in ("er", "derpp"):
            sub = ord_df[(ord_df["order"] == order_name) & (ord_df["method"] == m)]
            md.append(
                f"| `{order_name}` | `{m}` | **{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} |"
            )

    md.extend([
        "",
        "## 5. So sánh Kiến trúc Mô hình & Tối ưu Huấn luyện (trên DER++-2000)",
        "| Cấu hình | Tham số | Val Macro-F1 | Test Macro-F1 | Forgetting | FAR Benign | Latency (ms/mẫu) | Bộ nhớ (KB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for spec in ("mlp_baseline", "mlp_opt_reg", "deep_mlp", "res_mlp"):
        sub = arch_df[arch_df["spec"] == spec]
        md.append(
            f"| `{spec}` | {int(sub['num_params'].iloc[0]):,} | {fmt(sub['val_macro_f1'])} | "
            f"**{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} | "
            f"{sub['inference_ms'].mean():.4f} | {sub['memory_total_kb'].iloc[0]:.1f} |"
        )

    if not int_df.empty:
        md.extend([
            "",
            "## 6. Tích hợp Có kiểm soát với Dataset Sạch v2 của Thành viên 1 (Giai đoạn 3 Preview)",
            "| Dataset TV1 | Dim | Phương pháp | Val Macro-F1 | Test Macro-F1 | Forgetting | FAR Benign | Recall DDoS |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        for ds_name in int_df["dataset"].unique():
            for m in ("er", "derpp"):
                sub = int_df[(int_df["dataset"] == ds_name) & (int_df["method"] == m)]
                md.append(
                    f"| `{ds_name}` | {int(sub['dim'].iloc[0])} | `{m}` | {fmt(sub['val_macro_f1'])} | "
                    f"**{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} | {fmt(sub['recall_DDoS'])} |"
                )

    (out / "member2_cl_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"MEMBER2_EXPERIMENTS_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
