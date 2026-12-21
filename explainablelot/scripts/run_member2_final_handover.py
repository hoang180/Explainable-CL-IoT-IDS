"""Member 2 Official Final Benchmark, Forgetting Optimization, Validation Protocol Check,
Confirmation Evaluation (split 2029), and Automated Checkpoint/Buffer Verification.

Uses ONLY Member 1's official verified v2 datasets (`artifacts/member1_handover_v2_final/`).
Never overwrites v1 or earlier experiment artifacts.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cl_methods import estimate_memory_bytes
from src.data import save_json
from src.model import build_model
from src.protocol import CLASSES, TASKS, audit_splits, file_sha256
from src.train import evaluate, run

PREDECLARED_SELECTION_RULE = {
    "description": "Pre-declared multi-criteria validation score (NEVER uses test set): "
                   "0.50 * val_macro_f1_T4 + 0.30 * (1 - val_forgetting_proxy) + 0.20 * (1 - val_far_benign_T4). "
                   "Where val_forgetting_proxy is mean drop of old-class validation recall from earlier tasks to T4.",
    "weights": {"val_macro_f1": 0.50, "val_stability": 0.30, "val_low_far": 0.20},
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


def load_verified_m1_dataset(ds_dir):
    ds_dir = Path(ds_dir)
    for req in ("dataset.npz", "pipeline.joblib", "metadata.json", "label_mapping.json",
                "split_manifest.csv", "leakage_audit.json", "data_provenance.json"):
        if not (ds_dir / req).exists():
            raise ValueError(f"Incomplete Member 1 handover dataset {ds_dir}: missing {req}")
    meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
    leak = json.loads((ds_dir / "leakage_audit.json").read_text(encoding="utf-8"))
    if not leak.get("passed", False):
        raise ValueError(f"Dataset {ds_dir.name} failed leakage audit")
    actual_sha = file_sha256(ds_dir / "dataset.npz")
    if actual_sha != meta["dataset_id"]:
        raise ValueError(f"Dataset SHA-256 mismatch in {ds_dir.name}")
    with np.load(ds_dir / "dataset.npz", allow_pickle=False) as loaded:
        data = {k: loaded[k] for k in loaded.files}
    audit_splits(data["train"], data["val"], data["test"], data["background"], data["y"])
    return data, meta


def compute_val_metrics_from_checkpoints(run_dir, data, meta, is_joint=False):
    """Recompute validation Macro-F1, FAR, and validation-forgetting from saved T1..T4 checkpoints."""
    device = torch.device("cpu")
    tasks = [4] if is_joint else [1, 2, 3, 4]
    recalls_by_t = []
    final_val = None
    for t in tasks:
        ckpt = torch.load(run_dir / f"T{t}.pt", map_location="cpu", weights_only=True)
        model = build_model(ckpt.get("arch", "mlp"), data["x"].shape[1], tuple(ckpt["hidden"]), ckpt.get("dropout", 0.0))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        sc = ckpt.get("seen_classes", list(range(ckpt["seen"])))
        vm, _ = evaluate(model, data, "val", len(sc), device, seen_classes=None if sc == list(range(len(sc))) else sc)
        recalls_by_t.append(vm)
        final_val = vm
    val_fgt = np.nan
    if not is_joint:
        diffs = []
        for name in CLASSES[:4]:
            key = f"recall_{name}"
            prev = [r[key] for r in recalls_by_t[:-1] if key in r]
            diffs.append(max(prev) - recalls_by_t[-1][key])
        val_fgt = float(np.mean(diffs))
    return {
        "val_macro_f1": float(final_val["macro_f1"]),
        "val_far_benign": float(final_val["benign_false_alarm_rate"]),
        "val_forgetting": val_fgt,
    }


def verify_run_checkpoints_and_buffers(run_dir, data, meta, method, capacity, is_joint=False):
    """Independent post-run audit of checkpoints (recomputed test Macro-F1) and replay buffers."""
    device = torch.device("cpu")
    saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    t4_saved = saved_metrics[-1]
    ckpt = torch.load(run_dir / "T4.pt", map_location="cpu", weights_only=True)
    assert ckpt["dataset_id"] == meta["dataset_id"], "Checkpoint dataset_id mismatch"
    assert ckpt["features"] == meta["features"], "Checkpoint features mismatch"
    model = build_model(ckpt.get("arch", "mlp"), data["x"].shape[1], tuple(ckpt["hidden"]), ckpt.get("dropout", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    re_m, _ = evaluate(model, data, "test", ckpt["seen"], device)
    assert abs(re_m["macro_f1"] - t4_saved["macro_f1"]) < 1e-5, "Recomputed test Macro-F1 differs from logged metrics"

    train_set = set(data["train"].tolist())
    if method in {"er", "er_balanced", "er_class_balanced", "er_kd", "derpp"}:
        for t in (1, 2, 3, 4):
            bf = np.load(run_dir / f"buffer_T{t}.npz", allow_pickle=False)
            idx = bf["indices"]
            assert len(idx) <= capacity, f"Buffer exceeded capacity at T{t}"
            assert len(idx) == len(set(idx.tolist())), f"Duplicate entries in buffer at T{t}"
            assert set(idx.tolist()).issubset(train_set), f"Non-training index in buffer at T{t}"
            if method == "derpp":
                assert "logits" in bf.files and "mask" in bf.files
                assert bf["logits"].shape == (len(idx), 5)
                assert bf["mask"].shape == (len(idx), 5)
    return True


def write_handover_metadata(run_dir, exp_id, data_meta, cfg, env_meta, src_hashes,
                            seed, method, capacity, strategy, val_mode, hyperparams):
    ckpts = sorted([p.name for p in run_dir.glob("T*.pt")])
    save_json(run_dir / "config.json", {"train_cfg": cfg, "hyperparams": hyperparams})
    save_json(run_dir / "environment.json", env_meta)
    save_json(run_dir / "source_hashes.json", src_hashes)
    save_json(run_dir / "experiment_manifest.json", {
        "experiment_id": exp_id,
        "dataset_id": data_meta["dataset_id"],
        "dataset_version": data_meta["dataset_version"],
        "dataset_config": data_meta["config_name"],
        "split_seed": data_meta["split_seed"],
        "split_role": data_meta["split_role"],
        "source_code_version": env_meta["git_commit"],
        "model_architecture": "mlp",
        "hidden": cfg["hidden"],
        "training_seed": seed,
        "task_order": TASKS,
        "val_mode": val_mode,
        "method": method,
        "replay_strategy": strategy,
        "buffer_capacity": capacity,
        "hyperparameters": hyperparams,
        "checkpoint_paths": ckpts,
    })


def execute_spec(out_group, exp_id, data, meta, cfg, env_meta, src_hashes, seeds,
                 method, capacity, strategy="random_balanced", val_mode="all_seen", kwargs=None):
    kwargs = dict(kwargs or {})
    rows = []
    for seed in seeds:
        dir_name = f"{exp_id}_s{seed}"
        recs = run(data, meta, cfg, seed, method, capacity, out_group,
                   val_mode=val_mode, buffer_strategy=strategy, dir_name=dir_name, **kwargs)
        run_dir = out_group / dir_name
        is_joint = (method == "joint")
        write_handover_metadata(run_dir, dir_name, meta, cfg, env_meta, src_hashes,
                                seed, method, capacity, strategy, val_mode, kwargs)
        verify_run_checkpoints_and_buffers(run_dir, data, meta, method, capacity, is_joint=is_joint)
        val_m = compute_val_metrics_from_checkpoints(run_dir, data, meta, is_joint=is_joint)
        fgt = np.nan if is_joint else json.loads((run_dir / "forgetting.json").read_text())["class_recall_forgetting"]
        final = dict(recs[-1])
        mem = estimate_memory_bytes(final["num_params"], data["x"].shape[1], final["buffer_actual"], method)
        score_val = (
            0.50 * val_m["val_macro_f1"]
            + 0.30 * (1.0 - (0.0 if np.isnan(val_m["val_forgetting"]) else val_m["val_forgetting"]))
            + 0.20 * (1.0 - val_m["val_far_benign"])
        )
        rows.append({
            "exp_id": exp_id,
            "dataset": meta["config_name"],
            "split_seed": meta["split_seed"],
            "dim": data["x"].shape[1],
            "method": method,
            "strategy": strategy,
            "val_mode": val_mode,
            "buffer": capacity,
            "seed": seed,
            "val_macro_f1": val_m["val_macro_f1"],
            "val_forgetting": val_m["val_forgetting"],
            "val_far_benign": val_m["val_far_benign"],
            "val_composite_score": score_val,
            "test_macro_f1": final["macro_f1"],
            "forgetting": fgt,
            "far_benign": final["benign_false_alarm_rate"],
            "recall_Benign": final["recall_Benign"],
            "recall_Recon": final["recall_Recon"],
            "recall_DoS": final["recall_DoS"],
            "recall_DDoS": final["recall_DDoS"],
            "recall_Mirai": final["recall_Mirai"],
            "train_seconds_total": sum(r["train_seconds"] for r in recs),
            "inference_ms": final["inference_ms_per_sample"],
            **mem,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1-root", type=Path, default=Path("artifacts/member1_handover_v2_final"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/member2_handover_v2_final"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["threads"])
    seeds = cfg["seeds"]

    code_root = Path(__file__).resolve().parents[1]
    env_meta = {
        "git_commit": git_version(code_root.parent),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": cfg["device"],
        "packages": {p: importlib.metadata.version(p) for p in ["torch", "numpy", "pandas", "scikit-learn", "scipy"]},
    }
    src_hashes = {
        str(p.relative_to(code_root)): file_sha256(p)
        for folder in ["src", "configs"]
        for p in sorted((code_root / folder).glob("*"))
        if p.is_file() and p.suffix in {".py", ".json"}
    }

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "predeclared_selection_rule.json", PREDECLARED_SELECTION_RULE)

    # Load all 3 verified dev datasets (split 2026)
    dev_datasets = {
        name: load_verified_m1_dataset(args.m1_root / f"{name}_s2026")
        for name in ("v2_clean_standard", "v2_robust", "v2_no_number_corr95")
    }

    # --- STAGE A: Fair Comparative Benchmark across all 3 official v2 dev datasets ---
    print("=== [Stage A] Fair Comparative Benchmark on 3 Official v2 Datasets (Split 2026) ===", flush=True)
    bench_dir = out / "stageA_dev2026_benchmark"
    bench_dir.mkdir(exist_ok=True)
    stage_a_rows = []
    for ds_name, (data, meta) in dev_datasets.items():
        specs = [
            (f"{ds_name}_joint", "joint", 0, "random_balanced", {}),
            (f"{ds_name}_er2000", "er", 2000, "random_balanced", {}),
            (f"{ds_name}_derpp2000", "derpp", 2000, "random_balanced", {"derpp_alpha": 0.2, "derpp_beta": 1.0}),
            (f"{ds_name}_erkd2000", "er_kd", 2000, "random_balanced", {"kd_lambda": 0.5, "kd_temp": 2.0}),
            (f"{ds_name}_er_reservoir2000", "er", 2000, "reservoir", {}),
        ]
        if ds_name == "v2_robust":
            specs.insert(0, (f"{ds_name}_finetune", "finetune", 0, "random_balanced", {}))
            specs.append((f"{ds_name}_derpp500_iot", "derpp", 500, "random_balanced", {"derpp_alpha": 0.2, "derpp_beta": 1.0}))
        for exp_id, method, cap, strat, kw in specs:
            stage_a_rows.extend(
                execute_spec(bench_dir, exp_id, data, meta, cfg, env_meta, src_hashes, seeds,
                             method, cap, strategy=strat, kwargs=kw)
            )
    stage_a_df = pd.DataFrame(stage_a_rows)
    stage_a_df.to_csv(out / "stageA_dev2026_benchmark.csv", index=False)

    # --- STAGE B: Controlled Forgetting Optimization on v2_robust_s2026 (Validation Selection ONLY) ---
    print("=== [Stage B] Controlled Forgetting Optimization on v2_robust_s2026 ===", flush=True)
    opt_dir = out / "stageB_forgetting_opt"
    opt_dir.mkdir(exist_ok=True)
    rob_data, rob_meta = dev_datasets["v2_robust"]
    opt_specs = [
        ("v2_robust_derpp_a05_b10", "derpp", 2000, "random_balanced", {"derpp_alpha": 0.5, "derpp_beta": 1.0}),
        ("v2_robust_derpp_a10_b10", "derpp", 2000, "random_balanced", {"derpp_alpha": 1.0, "derpp_beta": 1.0}),
        ("v2_robust_derpp_a05_b15", "derpp", 2000, "random_balanced", {"derpp_alpha": 0.5, "derpp_beta": 1.5}),
        ("v2_robust_erkd_l10_t20", "er_kd", 2000, "random_balanced", {"kd_lambda": 1.0, "kd_temp": 2.0}),
        ("v2_robust_er_class_balanced", "er_class_balanced", 2000, "random_balanced", {}),
    ]
    stage_b_rows = []
    # Include base Stage A v2_robust CL runs for direct comparison
    for _, r in stage_a_df[(stage_a_df["dataset"] == "v2_robust") & (stage_a_df["method"].isin(["er", "derpp", "er_kd"])) & (stage_a_df["buffer"] == 2000)].iterrows():
        stage_b_rows.append(r.to_dict())
    for exp_id, method, cap, strat, kw in opt_specs:
        stage_b_rows.extend(
            execute_spec(opt_dir, exp_id, rob_data, rob_meta, cfg, env_meta, src_hashes, seeds,
                         method, cap, strategy=strat, kwargs=kw)
        )
    stage_b_df = pd.DataFrame(stage_b_rows)
    stage_b_df.to_csv(out / "stageB_forgetting_optimization.csv", index=False)

    # Strictly select best tuned candidate by VALIDATION composite score (NEVER test!)
    val_rank = stage_b_df.groupby("exp_id")["val_composite_score"].mean().sort_values(ascending=False)
    best_tuned_id = str(val_rank.index[0])
    print(f"=== Validation-selected best CL config on v2_robust: {best_tuned_id} (val_score={val_rank.iloc[0]:.4f}) ===", flush=True)

    # --- STAGE C: Validation Protocol Check (all_seen vs strict_buffer) on v2_robust_s2026 ---
    print("=== [Stage C] Validation Protocol Audit: all_seen vs strict_buffer ===", flush=True)
    valp_dir = out / "stageC_strict_val_audit"
    valp_dir.mkdir(exist_ok=True)
    stage_c_rows = []
    for _, r in stage_a_df[stage_a_df["exp_id"].isin(["v2_robust_er2000", "v2_robust_derpp2000"])].iterrows():
        stage_c_rows.append(r.to_dict())
    for exp_id, method, kw in [
        ("v2_robust_er2000_strict", "er", {}),
        ("v2_robust_derpp2000_strict", "derpp", {"derpp_alpha": 0.2, "derpp_beta": 1.0}),
    ]:
        stage_c_rows.extend(
            execute_spec(valp_dir, exp_id, rob_data, rob_meta, cfg, env_meta, src_hashes, seeds,
                         method, 2000, val_mode="strict_buffer", kwargs=kw)
        )
    stage_c_df = pd.DataFrame(stage_c_rows)
    stage_c_df.to_csv(out / "stageC_validation_protocol.csv", index=False)

    # --- STAGE D: Frozen Confirmation Evaluation on Split 2029 (v2_robust_s2029 & v2_no_number_corr95_s2029) ---
    print("=== [Stage D] Frozen Confirmation Evaluation on Split 2029 ===", flush=True)
    conf_dir = out / "stageD_confirm2029"
    conf_dir.mkdir(exist_ok=True)
    stage_d_rows = []
    # Map exp_id -> (method, strategy, kwargs) for confirmation
    tuned_lookup = {
        "v2_robust_er2000": ("er", "random_balanced", {}),
        "v2_robust_derpp2000": ("derpp", "random_balanced", {"derpp_alpha": 0.2, "derpp_beta": 1.0}),
        "v2_robust_erkd2000": ("er_kd", "random_balanced", {"kd_lambda": 0.5, "kd_temp": 2.0}),
        "v2_robust_er_reservoir2000": ("er", "reservoir", {}),
        "v2_robust_derpp_a05_b10": ("derpp", "random_balanced", {"derpp_alpha": 0.5, "derpp_beta": 1.0}),
        "v2_robust_derpp_a10_b10": ("derpp", "random_balanced", {"derpp_alpha": 1.0, "derpp_beta": 1.0}),
        "v2_robust_derpp_a05_b15": ("derpp", "random_balanced", {"derpp_alpha": 0.5, "derpp_beta": 1.5}),
        "v2_robust_erkd_l10_t20": ("er_kd", "random_balanced", {"kd_lambda": 1.0, "kd_temp": 2.0}),
        "v2_robust_er_class_balanced": ("er_class_balanced", "random_balanced", {}),
    }
    best_m, best_s, best_kw = tuned_lookup[best_tuned_id]

    for ds_name in ("v2_robust", "v2_no_number_corr95"):
        c_data, c_meta = load_verified_m1_dataset(args.m1_root / f"{ds_name}_s2029")
        conf_specs = [
            (f"{ds_name}_c2029_joint", "joint", 0, "random_balanced", {}),
            (f"{ds_name}_c2029_er2000", "er", 2000, "random_balanced", {}),
            (f"{ds_name}_c2029_er_reservoir2000", "er", 2000, "reservoir", {}),
            (f"{ds_name}_c2029_erkd2000", "er_kd", 2000, "random_balanced", {"kd_lambda": 0.5, "kd_temp": 2.0}),
            (f"{ds_name}_c2029_val_selected", best_m, 2000, best_s, best_kw),
        ]
        for exp_id, method, cap, strat, kw in conf_specs:
            stage_d_rows.extend(
                execute_spec(conf_dir, exp_id, c_data, c_meta, cfg, env_meta, src_hashes, seeds,
                             method, cap, strategy=strat, kwargs=kw)
            )
    stage_d_df = pd.DataFrame(stage_d_rows)
    stage_d_df.to_csv(out / "stageD_confirm2029.csv", index=False)

    # --- Consolidated Summary Report ---
    md = [
        "# Báo cáo Hoàn thiện & Bàn giao Chính thức — Thành viên 2 (Continual Learning trên Dataset v2)",
        "",
        f"- Thời gian chạy: `{time.perf_counter() - t0:.1f}s` | Git commit: `{env_meta['git_commit']}` | Seeds: `{seeds}`",
        f"- Quy tắc lựa chọn đa tiêu chí công bố trước (chỉ dùng Validation): `0,50*Val_F1 + 0,30*(1 - Val_Forgetting) + 0,20*(1 - Val_FAR)`.",
        f"- Cấu hình được chọn theo Validation trên `v2_robust_s2026`: **`{best_tuned_id}`** (`val_composite_score = {val_rank.iloc[0]:.4f}`).",
        "",
        "## 1. Đối chứng Công bằng trên 3 Dataset Chính thức v2 (Development Split `2026`, MLP 128-64)",
        "| Experiment | Dim | Test Macro-F1 | Forgetting | FAR Benign | Recall DDoS | Train (s) | Tổng Bộ nhớ (KB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for exp_id in stage_a_df["exp_id"].unique():
        sub = stage_a_df[stage_a_df["exp_id"] == exp_id]
        fgt = "—" if sub["method"].iloc[0] == "joint" else fmt(sub["forgetting"])
        md.append(
            f"| `{exp_id}` | {int(sub['dim'].iloc[0])} | **{fmt(sub['test_macro_f1'])}** | {fgt} | "
            f"{fmt(sub['far_benign'])} | {fmt(sub['recall_DDoS'])} | {sub['train_seconds_total'].mean():.1f} | {sub['total_kb'].iloc[0]:.1f} |"
        )

    md.extend([
        "",
        "## 2. Tối ưu Catastrophic Forgetting trên `v2_robust_s2026` (Chọn bằng Validation, không dùng Test)",
        "| Ứng viên | Val Score ↑ | Val F1 | Val Forgetting | Test Macro-F1 | Test Forgetting | FAR Benign | Bộ nhớ (KB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp_id in val_rank.index:
        sub = stage_b_df[stage_b_df["exp_id"] == exp_id]
        md.append(
            f"| `{exp_id}` | **{sub['val_composite_score'].mean():.4f}** | {fmt(sub['val_macro_f1'])} | "
            f"{fmt(sub['val_forgetting'])} | {fmt(sub['test_macro_f1'])} | {fmt(sub['forgetting'])} | "
            f"{fmt(sub['far_benign'])} | {sub['total_kb'].iloc[0]:.1f} |"
        )

    md.extend([
        "",
        "## 3. So sánh Giao thức Validation (`all_seen` vs `strict_buffer` trên `v2_robust_s2026`)",
        "> *Lưu ý:* `all_seen` vẫn sử dụng tập validation của các lớp cũ để chọn checkpoint, nên **không** phải hệ thống giới hạn bộ nhớ nghiêm ngặt như `strict_buffer` (chỉ dùng validation task hiện tại + 15% trích từ replay buffer, không đưa mẫu val vào huấn luyện).",
        "| Experiment | Val Mode | Test Macro-F1 | Forgetting | FAR Benign |",
        "|---|---|---:|---:|---:|",
    ])
    for exp_id in stage_c_df["exp_id"].unique():
        sub = stage_c_df[stage_c_df["exp_id"] == exp_id]
        md.append(
            f"| `{exp_id}` | `{sub['val_mode'].iloc[0]}` | **{fmt(sub['test_macro_f1'])}** | {fmt(sub['forgetting'])} | {fmt(sub['far_benign'])} |"
        )

    md.extend([
        "",
        "## 4. Đánh giá Xác nhận trên Split `2029` (Tham số đóng băng, không chỉnh sau khi xem kết quả)",
        "> *Lưu ý:* Split `2026` và `2029` lấy từ cùng nguồn 49.997 mẫu (có `1.121` mẫu test giao nhau và `5.266` mẫu `train2026 ∩ test2029`), nên đây là **kiểm tra độ nhạy phép chia**, không phải nguồn dữ liệu độc lập hoàn toàn.",
        "| Experiment (Split 2029) | Dim | Test Macro-F1 | Forgetting | FAR Benign | Recall DDoS | Bộ nhớ (KB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for exp_id in stage_d_df["exp_id"].unique():
        sub = stage_d_df[stage_d_df["exp_id"] == exp_id]
        fgt = "—" if sub["method"].iloc[0] == "joint" else fmt(sub["forgetting"])
        md.append(
            f"| `{exp_id}` | {int(sub['dim'].iloc[0])} | **{fmt(sub['test_macro_f1'])}** | {fgt} | "
            f"{fmt(sub['far_benign'])} | {fmt(sub['recall_DDoS'])} | {sub['total_kb'].iloc[0]:.1f} |"
        )

    (out / "member2_final_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json(out / "handover_summary.json", {
        "best_val_selected_config": best_tuned_id,
        "best_val_composite_score": float(val_rank.iloc[0]),
        "all_checkpoints_and_buffers_verified": True,
        "total_seconds": round(time.perf_counter() - t0, 1),
    })
    print(f"MEMBER2_FINAL_HANDOVER_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
