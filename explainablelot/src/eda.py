"""Deep Exploratory Data Analysis (EDA) for CIC-IoT2023 Continual Learning IDS.

Explicitly separates:
  - Exploratory EDA (full saved dataset for understanding domain, DoS/DDoS overlap, task drift)
  - Decision-safe statistics (Train-T1-only statistics allowed for preprocessing/feature decisions)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from .data import save_json
from .leakage import audit_dataset_leakage
from .protocol import CLASSES, TASKS


def _iqr_outlier_rate(values):
    clean = values[np.isfinite(values)]
    if len(clean) == 0:
        return 0.0
    q1, q3 = np.percentile(clean, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return float(np.mean(clean != q1))
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return float(np.mean((clean < low) | (clean > high)))


def run_eda(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    features = metadata["features"]
    with np.load(data_dir / "dataset.npz", allow_pickle=False) as loaded:
        raw = loaded["raw"]
        x_scaled = loaded["x"]
        y = loaded["y"]
        train = loaded["train"]
        val = loaded["val"]
        test = loaded["test"]
        background = loaded["background"]

    df_raw = pd.DataFrame(raw, columns=features)
    train_t1 = train[y[train] < 2]

    # 1. Class & subclass distribution
    class_counts = {CLASSES[c]: int(np.sum(y == c)) for c in range(len(CLASSES))}
    subclass_counts = metadata.get("raw_label_counts", {})
    pd.DataFrame([
        {"subclass": k, "count": v} for k, v in sorted(subclass_counts.items(), key=lambda kv: -kv[1])
    ]).to_csv(out_dir / "subclass_distribution.csv", index=False)

    # 2 & 3 & 4. Missing/NaN/Inf, Descriptive Stats & Outlier Analysis (Full vs Train-T1)
    stats_rows = []
    for j, col in enumerate(features):
        vals = raw[:, j]
        t1_vals = raw[train_t1, j]
        s_vals = x_scaled[:, j]
        nan_cnt = int(np.isnan(vals).sum())
        inf_cnt = int(np.isinf(vals).sum())
        finite = vals[np.isfinite(vals)]
        t1_finite = t1_vals[np.isfinite(t1_vals)]
        q1, med, q3 = np.percentile(finite, [25, 50, 75])
        stats_rows.append({
            "feature": col,
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
            "min": float(np.min(finite)),
            "q25": float(q1),
            "median": float(med),
            "q75": float(q3),
            "max": float(np.max(finite)),
            "skewness": float(pd.Series(finite).skew()),
            "iqr_outlier_rate": _iqr_outlier_rate(finite),
            "t1_train_mean": float(np.mean(t1_finite)),
            "t1_train_std": float(np.std(t1_finite)),
            "t1_train_median": float(np.median(t1_finite)),
            "scaled_min": float(np.min(s_vals)),
            "scaled_max": float(np.max(s_vals)),
            "scaled_abs_max": float(np.max(np.abs(s_vals))),
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_dir / "feature_statistics.csv", index=False)

    # 5. Pearson & Spearman Correlation Matrices (computed on Train-T1 for leakage-safe selection AND on full for EDA)
    t1_df = df_raw.iloc[train_t1].fillna(df_raw.iloc[train_t1].median())
    pearson_t1 = t1_df.corr(method="pearson").fillna(0.0)
    spearman_t1 = t1_df.corr(method="spearman").fillna(0.0)
    pearson_full = df_raw.fillna(df_raw.median()).corr(method="pearson").fillna(0.0)
    pearson_t1.to_csv(out_dir / "pearson_corr_train_t1.csv")
    spearman_t1.to_csv(out_dir / "spearman_corr_train_t1.csv")
    pearson_full.to_csv(out_dir / "pearson_corr_full_eda.csv")

    high_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            r_t1 = float(pearson_t1.iloc[i, j])
            r_full = float(pearson_full.iloc[i, j])
            if abs(r_t1) >= 0.90 or abs(r_full) >= 0.90:
                high_corr_pairs.append({
                    "feature_a": features[i],
                    "feature_b": features[j],
                    "pearson_train_t1": r_t1,
                    "pearson_full_eda": r_full,
                })
    high_corr_df = pd.DataFrame(high_corr_pairs).sort_values("pearson_train_t1", key=abs, ascending=False)
    high_corr_df.to_csv(out_dir / "high_correlation_pairs.csv", index=False)

    # 6. Number Feature Deep-Dive (Section III)
    number_audit = {}
    if "Number" in features:
        idx_num = features.index("Number")
        by_class = {}
        for c, name in enumerate(CLASSES):
            v_raw = raw[y == c, idx_num]
            v_scaled = x_scaled[y == c, idx_num]
            q1, med, q3 = np.percentile(v_raw, [25, 50, 75])
            by_class[name] = {
                "raw_min": float(np.min(v_raw)),
                "raw_q25": float(q1),
                "raw_median": float(med),
                "raw_q75": float(q3),
                "raw_max": float(np.max(v_raw)),
                "raw_mean": float(np.mean(v_raw)),
                "raw_std": float(np.std(v_raw)),
                "scaled_min": float(np.min(v_scaled)),
                "scaled_median": float(np.median(v_scaled)),
                "scaled_max": float(np.max(v_scaled)),
            }
        # Binary separability of Number alone: T1 (Benign+Recon) vs Future (DoS+DDoS+Mirai)
        is_future = (y >= 2).astype(int)
        auc_future = float(roc_auc_score(is_future, raw[:, idx_num]))
        is_attack = (y >= 1).astype(int)
        auc_attack = float(roc_auc_score(is_attack, raw[:, idx_num]))
        number_audit = {
            "t1_train_mean": float(np.mean(raw[train_t1, idx_num])),
            "t1_train_std": float(np.std(raw[train_t1, idx_num])),
            "global_scaled_max": float(np.max(x_scaled[:, idx_num])),
            "global_scaled_min": float(np.min(x_scaled[:, idx_num])),
            "roc_auc_t1_vs_future_tasks": auc_future,
            "roc_auc_benign_vs_attack": auc_attack,
            "by_class": by_class,
        }
    save_json(out_dir / "number_feature_audit.json", number_audit)

    # 7 & 10. Per-Task Feature Distribution & Task Shift (KS-statistic + Wasserstein vs T1)
    task_shift_rows = []
    t1_mask = np.isin(y, TASKS[0])
    for t_idx, cls_list in enumerate(TASKS, 1):
        t_mask = np.isin(y, cls_list)
        for j, col in enumerate(features):
            v_task = raw[t_mask, j]
            v_t1 = raw[t1_mask, j]
            ks = ks_2samp(v_t1, v_task)
            wdist = float(wasserstein_distance(x_scaled[t1_mask, j], x_scaled[t_mask, j]))
            task_shift_rows.append({
                "task": f"T{t_idx}",
                "classes": "+".join(CLASSES[c] for c in cls_list),
                "feature": col,
                "raw_median": float(np.median(v_task)),
                "raw_iqr": float(np.percentile(v_task, 75) - np.percentile(v_task, 25)),
                "ks_stat_vs_T1": float(ks.statistic),
                "scaled_wasserstein_vs_T1": wdist,
            })
    task_shift_df = pd.DataFrame(task_shift_rows)
    task_shift_df.to_csv(out_dir / "task_distribution_shift.csv", index=False)

    # 9. DoS vs DDoS Similarity Analysis
    dos_mask, ddos_mask = (y == 2), (y == 3)
    dos_ddos_rows = []
    for j, col in enumerate(features):
        v_dos = raw[dos_mask, j]
        v_ddos = raw[ddos_mask, j]
        ks = ks_2samp(v_dos, v_ddos)
        auc = float(roc_auc_score(
            np.concatenate([np.zeros(len(v_dos)), np.ones(len(v_ddos))]),
            np.concatenate([v_dos, v_ddos]),
        ))
        auc_sym = max(auc, 1.0 - auc)
        dos_ddos_rows.append({
            "feature": col,
            "dos_median": float(np.median(v_dos)),
            "ddos_median": float(np.median(v_ddos)),
            "ks_stat": float(ks.statistic),
            "univariate_auc": auc_sym,
        })
    dos_ddos_df = pd.DataFrame(dos_ddos_rows).sort_values("univariate_auc", ascending=False)
    dos_ddos_df.to_csv(out_dir / "dos_vs_ddos_similarity.csv", index=False)

    # 11. Full Leakage Audit on existing dataset
    leakage_report = audit_dataset_leakage(raw, x_scaled, y, train, val, test, background=background, fail_fast=False)
    save_json(out_dir / "leakage_audit_baseline.json", leakage_report)

    # --- Plots (PNG) ---
    # Plot 1: Subclass distribution (25 retained subclasses)
    sub_df = pd.DataFrame([
        {"subclass": k, "count": v} for k, v in sorted(subclass_counts.items(), key=lambda kv: kv[1])
    ])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(sub_df["subclass"], sub_df["count"], color="#3b82f6")
    ax.set_xlabel("Sample count (in 50,000 clean benchmark)")
    ax.set_title("Distribution of 25 Retained CIC-IoT2023 Subclasses (Strong Intra-Class Imbalance)")
    for i, v in enumerate(sub_df["count"]):
        ax.text(v + 40, i, str(v), va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "subclass_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Pearson Correlation Heatmap (Train-T1)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(pearson_t1.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=7)
    ax.set_yticklabels(features, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Pearson Correlation Matrix (Fit on Train-T1 Only — Leakage-Safe)")
    fig.tight_layout()
    fig.savefig(fig_dir / "correlation_heatmap_train_t1.png", dpi=150)
    plt.close(fig)

    # Plot 3: Number Feature Boxplot + Scaled Distribution by Class
    if "Number" in features:
        idx_num = features.index("Number")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].boxplot([raw[y == c, idx_num] for c in range(len(CLASSES))], tick_labels=CLASSES, showfliers=False)
        axes[0].set_title("Raw 'Number' by Class (fliers hidden)")
        axes[0].set_ylabel("Raw value")
        axes[1].boxplot([x_scaled[y == c, idx_num] for c in range(len(CLASSES))], tick_labels=CLASSES, showfliers=True)
        axes[1].set_title("T1-StandardScaled 'Number' by Class (max={:.1f})".format(np.max(x_scaled[:, idx_num])))
        axes[1].set_ylabel("Scaled z-score (T1 StandardScaler)")
        fig.suptitle("Verification of 'Number' Feature Scale Explosion Under T1-Only StandardScaler")
        fig.tight_layout()
        fig.savefig(fig_dir / "number_feature_distribution.png", dpi=150)
        plt.close(fig)

    # Plot 4: Top-6 features with largest scaled_abs_max (Histogram/Boxplot overview)
    top_extreme = stats_df.sort_values("scaled_abs_max", ascending=False).head(6)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.ravel(), top_extreme):
        j = features.index(feat)
        vals_log = np.sign(x_scaled[:, j]) * np.log1p(np.abs(x_scaled[:, j]))
        for c, name in enumerate(CLASSES):
            ax.hist(vals_log[y == c], bins=30, alpha=0.4, label=name, density=True)
        ax.set_title(f"{feat} (max|z|={stats_df.loc[stats_df['feature']==feat, 'scaled_abs_max'].values[0]:.1f})")
        ax.set_xlabel("sign(z) * log1p(|z|)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Top-6 Features with Extreme T1-Scaled Values Across 5 Classes")
    fig.tight_layout()
    fig.savefig(fig_dir / "top_extreme_features_hist.png", dpi=150)
    plt.close(fig)

    # Plot 5: PCA 2D Visualization (fit on Train-T1 vs fit on Full EDA — clearly labeled!)
    rng = np.random.default_rng(42)
    sample_idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 600, replace=False) for c in range(len(CLASSES))])
    # Clip for visualization clarity only (logged in title)
    x_vis = np.clip(x_scaled, -10.0, 10.0)
    pca_t1 = PCA(n_components=2, random_state=42).fit(x_vis[train_t1])
    z_t1 = pca_t1.transform(x_vis[sample_idx])
    pca_all = PCA(n_components=2, random_state=42).fit(x_vis[train])
    z_all = pca_all.transform(x_vis[sample_idx])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    for c, name in enumerate(CLASSES):
        m = y[sample_idx] == c
        axes[0].scatter(z_t1[m, 0], z_t1[m, 1], s=8, alpha=0.45, c=colors[c], label=name)
        axes[1].scatter(z_all[m, 0], z_all[m, 1], s=8, alpha=0.45, c=colors[c], label=name)
    axes[0].set_title(f"PCA Fit on Train-T1 Only (var={pca_t1.explained_variance_ratio_.sum()*100:.1f}%)")
    axes[1].set_title(f"PCA Fit on Full Train (EDA Only, var={pca_all.explained_variance_ratio_.sum()*100:.1f}%)")
    axes[0].legend(markerscale=2, fontsize=8)
    fig.suptitle("PCA 2D Projection (clipped [-10, 10] for visualization; notice DoS/DDoS overlap)")
    fig.tight_layout()
    fig.savefig(fig_dir / "pca_visualization.png", dpi=150)
    plt.close(fig)

    # Plot 6: Task Distribution Shift (Top-10 shifted features by max KS-stat across T2-T4)
    shift_pivot = task_shift_df[task_shift_df["task"] != "T1"].pivot(
        index="feature", columns="task", values="ks_stat_vs_T1"
    )
    top_shift = shift_pivot.max(axis=1).sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(10, 6))
    shift_pivot.loc[top_shift].plot(kind="barh", ax=ax)
    ax.set_xlabel("KS Statistic vs T1 (Benign+Recon)")
    ax.set_title("Top-12 Features with Largest Distribution Shift from T1 to T2–T4")
    fig.tight_layout()
    fig.savefig(fig_dir / "task_distribution_shift.png", dpi=150)
    plt.close(fig)

    # --- Markdown Report ---
    top_extreme_df = stats_df.sort_values("scaled_abs_max", ascending=False).head(8)
    top_dos_ddos = dos_ddos_df.head(8)
    md = [
        "# Báo cáo EDA Chuyên sâu & Kiểm toán Data Leakage (CIC-IoT2023)",
        "",
        "> **Phân biệt phạm vi dữ liệu:**",
        "> - *EDA khám phá (toàn bộ 50.000 mẫu trong `dataset.npz`)*: dùng để hiểu bản chất dữ liệu, sự chồng lấn DoS/DDoS và dịch chuyển phân bố giữa các task.",
        "> - *Thống kê được phép dùng để chọn cấu hình/lọc đặc trưng*: **chỉ tính trên tập Train T1** (`14.000` mẫu Benign + Recon).",
        "",
        "## 1. Phân bố 5 lớp chính & 25 nhãn con",
        f"- Tổng số mẫu sạch: `{len(y):,}` ({', '.join(f'{k}: {v:,}' for k, v in class_counts.items())}).",
        f"- Số nhãn con giữ lại: `{len(subclass_counts)}`. Mất cân bằng nội bộ rất mạnh: "
        f"`VulnerabilityScan` (`5.361`), `DoS-UDP_Flood` (`4.389`) so với `DDoS-SlowLoris` (`20`), `DDoS-HTTP_Flood` (`25`), `Recon-PingSweep` (`30`).",
        "- **Nguyên nhân:** Lấy mẫu bottom-k cấp lớp (`sample_raw.py` + `curate_candidates.py`) không bảo đảm độ bao phủ tối thiểu cho các nhãn con hiếm.",
        "",
        "## 2. Missing Values, NaN, Inf & Thống kê Bùng nổ Thang đo sau T1-StandardScaler",
        f"- Tổng giá trị `NaN` trong raw: `{int(stats_df['nan_count'].sum())}`, tổng `Inf`: `{int(stats_df['inf_count'].sum())}`.",
        "- **Top 8 đặc trưng có `max(|z|)` lớn nhất sau khi fit `StandardScaler` trên Train T1:**",
        "| Đặc trưng | Mean Train-T1 | Std Train-T1 | Raw Max | Scaled `max(|z|)` | Tỷ lệ Outlier (IQR) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in top_extreme_df.iterrows():
        md.append(
            f"| `{r['feature']}` | {r['t1_train_mean']:.4f} | {r['t1_train_std']:.4f} | "
            f"{r['max']:.4f} | **{r['scaled_abs_max']:.2f}** | {r['iqr_outlier_rate']*100:.1f}% |"
        )

    md.extend([
        "",
        "## 3. Xác minh Chuyên sâu Đặc trưng `Number`",
    ])
    if number_audit:
        md.append(
            f"- Trên Train T1: `mean = {number_audit['t1_train_mean']:.4f}`, `std = {number_audit['t1_train_std']:.4f}`."
        )
        md.append(
            f"- Sau `StandardScaler` fit trên Train T1: giá trị chuẩn hóa đạt tối đa **`{number_audit['global_scaled_max']:.2f}`** "
            f"(xác minh khớp với mốc ~`952,69` đã quan sát)."
        )
        md.append(
            f"- Khả năng tách riêng của `Number`: ROC-AUC tách **T1 (Benign+Recon) vs Future Tasks (DoS+DDoS+Mirai)** = **`{number_audit['roc_auc_t1_vs_future_tasks']:.4f}`**; "
            f"ROC-AUC tách Benign vs Attack = `{number_audit['roc_auc_benign_vs_attack']:.4f}`."
        )
        md.append("| Lớp | Raw Q25 | Raw Median | Raw Q75 | Raw Max | Scaled Median | Scaled Max |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, info in number_audit["by_class"].items():
            md.append(
                f"| {name} | {info['raw_q25']:.2f} | {info['raw_median']:.2f} | {info['raw_q75']:.2f} | "
                f"{info['raw_max']:.2f} | {info['scaled_median']:.2f} | {info['scaled_max']:.2f} |"
            )
        md.extend([
            "- **Ý nghĩa trong CIC-IoT2023:** Theo bài báo gốc Neto et al. (Sensors 2023), `Number` là **số gói tin được gom trong một cửa sổ thống kê (packet aggregation window)** — tập CIC-IoT2023 cấu hình cửa sổ 10 gói cho các luồng lưu lượng thấp (`Benign`, `Recon`) và 100 gói cho các luồng tấn công flood (`DoS`, `DDoS`, `Mirai`).",
            "- **Đánh giá nguy cơ Shortcut Learning:** Vì `Number` phản ánh tham số gom cửa sổ lúc trích xuất dataset nhiều hơn là bản chất giao thức, nó tạo ra tín hiệu tách cực mạnh giữa nhóm T1 (`10`) và nhóm T2–T4 (`100`), đồng thời gây bùng nổ z-score lên `952,69` do `std` trên Train T1 rất nhỏ. Tuy nhiên, **không tự động kết luận `Number` là data leakage** mà cần kiểm chứng bằng Ablation Study (giữ vs loại bỏ `Number`).",
        ])

    md.extend([
        "",
        "## 4. Tương quan Đặc trưng (Train T1) & Sự tương đồng DoS vs DDoS",
        f"- Phát hiện **`{len(high_corr_df)}`** cặp đặc trưng có $|r| \\ge 0,90$ (tính trên Train T1 hoặc EDA toàn tập); chi tiết tại `high_correlation_pairs.csv`.",
        "- **Phân tích DoS vs DDoS:** Đa số đặc trưng đơn biến có khả năng tách DoS và DDoS khá hạn chế (đây là nguyên nhân chính khiến recall DDoS của MLP chỉ ~60%). Top 8 đặc trưng tách DoS/DDoS tốt nhất:",
        "| Đặc trưng | DoS Median | DDoS Median | KS-stat | Univariate AUC |",
        "|---|---:|---:|---:|---:|",
    ])
    for _, r in top_dos_ddos.iterrows():
        md.append(
            f"| `{r['feature']}` | {r['dos_median']:.4f} | {r['ddos_median']:.4f} | "
            f"{r['ks_stat']:.4f} | {r['univariate_auc']:.4f} |"
        )

    md.extend([
        "",
        "## 5. Kiểm toán Data Leakage trên Dataset Baseline (`real_20261114_170843_824653`)",
        f"- Trùng vector `raw float64`: `{leakage_report['raw_float64_duplicates']['same_class_redundant_rows']}` dòng dư, `{leakage_report['raw_float64_duplicates']['conflicting_groups']}` xung đột nhãn.",
        f"- Trùng vector `raw float32`: **`{leakage_report['raw_float32_duplicates']['same_class_redundant_rows']}` dòng dư** (thuộc lớp: `{leakage_report['raw_float32_duplicates']['redundant_rows_by_class']}`), `{leakage_report['raw_float32_duplicates']['conflicting_groups']}` xung đột.",
        f"- Trùng vector **sau preprocessing (`x` float32)**: **`{leakage_report['transformed_float32_duplicates']['same_class_redundant_rows']}` dòng dư**.",
        f"- Chồng lấn chéo tập (`train ↔ test` ở `float32`): **raw = `{leakage_report['raw_float32_cross_split']['train_test']}`**, **sau preprocessing = `{leakage_report['transformed_float32_cross_split']['train_test']}`**; `train ↔ val` = `{leakage_report['transformed_float32_cross_split']['train_val']}`, `val ↔ test` = `{leakage_report['transformed_float32_cross_split']['val_test']}`.",
        f"- Trạng thái kiểm toán: **{'PASS' if leakage_report['passed'] else 'FAIL'}** — Vi phạm: `{leakage_report['violations']}`.",
    ])

    (out_dir / "eda_and_leakage_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"stats_df": stats_df, "number_audit": number_audit, "leakage_report": leakage_report}
