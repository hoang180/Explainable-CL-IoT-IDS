"""Interactive 8-Page Streamlit Dashboard for Explainable-CL-IoT-IDS (Member 3 Final Demo).

Security & Scientific Guarantees:
  - Loads ONLY trusted checkpoints/pipelines/calibrations from repository artifacts (never user pickles).
  - Verifies dataset_id, checkpoint_sha256, and feature schema dynamically (supports 29/38/39 features).
  - Applies validation-fitted Temperature Scaling & Alert Threshold from calibration.json by default.
  - Clearly distinguishes calibrated vs uncalibrated probabilities and manual demo threshold overrides.
  - Offline CSV traffic detection only — NOT a real-time packet-capture IDS/IPS.
"""
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import softmax_np
from src.data import transform as legacy_transform
from src.explain_drift import expected_gradients
from src.model import SeenProbabilities, build_model
from src.preprocessing import transform_with_pipeline
from src.protocol import CLASSES, file_sha256

ARTIFACTS = ROOT / "artifacts"
M1_FINAL = ARTIFACTS / "member1_handover_v2_final"
M2_FINAL = ARTIFACTS / "member2_handover_v2_final"
M3_FINAL = ARTIFACTS / "member3_handover_v2_final"

TRUSTED_MODELS = {
    "Pareto #1 (Balanced): v2_robust + DER++ (a=0.5, b=1.5) [39f]": {
        "dataset_dir": M1_FINAL / "v2_robust_s2026",
        "run_dir": M2_FINAL / "stageB_forgetting_opt/v2_robust_derpp_a05_b15_s42",
        "calibration_file": M3_FINAL / "calibrations/v2_robust_derpp_a05_b15_s42_calibration.json",
        "eval_key": "v2_robust_derpp_a05_b15",
    },
    "Pareto #2 (Low Forgetting, Val #1): v2_robust + ER Class-Balanced [39f]": {
        "dataset_dir": M1_FINAL / "v2_robust_s2026",
        "run_dir": M2_FINAL / "stageB_forgetting_opt/v2_robust_er_class_balanced_s42",
        "calibration_file": M3_FINAL / "calibrations/v2_robust_er_class_balanced_s42_calibration.json",
        "eval_key": "v2_robust_er_class_balanced",
    },
    "Pareto #3 (IoT Edge 145.8 KB): v2_robust + DER++-500 [39f]": {
        "dataset_dir": M1_FINAL / "v2_robust_s2026",
        "run_dir": M2_FINAL / "stageA_dev2026_benchmark/v2_robust_derpp500_iot_s42",
        "calibration_file": M3_FINAL / "calibrations/v2_robust_derpp500_iot_s42_calibration.json",
        "eval_key": "v2_robust_derpp500_iot",
    },
    "Compact 29f (Confirm 2029): v2_no_number_corr95 + ER Class-Balanced [29f]": {
        "dataset_dir": M1_FINAL / "v2_no_number_corr95_s2029",
        "run_dir": M2_FINAL / "stageD_confirm2029/v2_no_number_corr95_c2029_val_selected_s42",
        "calibration_file": M3_FINAL / "calibrations/v2_no_number_corr95_c2029_val_selected_s42_calibration.json",
        "eval_key": "v2_no_number_corr95_c2029_val_selected",
    },
    "Baseline v1 (Frozen): StandardScaler + ER-2000 [39f]": {
        "dataset_dir": ARTIFACTS / "real_20261114_170843_824653/processed",
        "run_dir": ARTIFACTS / "real_20261114_170843_824653/runs/er_b2000_s42",
        "calibration_file": M3_FINAL / "calibrations/v1_frozen_er2000_s42_calibration.json",
        "eval_key": "v1_frozen_er2000",
    },
}


def load_verified_bundle(ds_dir, run_dir, cal_file=None):
    """Strictly verify dataset_id, feature schema, and calibration checksum before loading."""
    ds_dir, run_dir = Path(ds_dir), Path(run_dir)
    meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(ds_dir / "pipeline.joblib")
    ckpt_path = run_dir / "T4.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt["dataset_id"] != pipeline["dataset_id"] or ckpt["dataset_id"] != meta["dataset_id"]:
        raise ValueError("Checkpoint dataset_id does not match preprocessing pipeline or metadata!")
    if ckpt["features"] != meta["features"]:
        raise ValueError("Checkpoint feature schema differs from dataset metadata!")

    cal_cfg = None
    if cal_file is not None and Path(cal_file).exists():
        loaded_cal = json.loads(Path(cal_file).read_text(encoding="utf-8"))
        if loaded_cal["dataset_id"] != ckpt["dataset_id"]:
            raise ValueError("Calibration dataset_id does not match checkpoint!")
        if loaded_cal["checkpoint_sha256"] != file_sha256(ckpt_path):
            raise ValueError("Calibration checkpoint_sha256 mismatch!")
        cal_cfg = loaded_cal

    model = build_model(
        arch=ckpt.get("arch", "mlp"),
        features=len(ckpt["features"]),
        hidden=tuple(ckpt["hidden"]),
        dropout=ckpt.get("dropout", 0.0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, pipeline, meta, cal_cfg


def predict_csv_dataframe(raw_df, model, pipeline, temperature=1.0, threshold=0.50):
    """Validate CSV schema, handle NaN/Inf via T1-only pipeline, and return calibrated predictions."""
    df = raw_df.copy()
    df.columns = df.columns.str.strip()
    required = pipeline["features"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Schema mismatch: missing {len(missing)} required columns: {missing[:10]}")
    if "pipeline_version" in pipeline:
        x_in = transform_with_pipeline(df, pipeline)
    else:
        x_in = legacy_transform(df, pipeline)
    with torch.no_grad():
        logits = model(torch.as_tensor(x_in, dtype=torch.float32)).numpy()
    raw_probs = softmax_np(logits, temperature=1.0)
    cal_probs = softmax_np(logits, temperature=float(temperature))
    p_attack_cal = 1.0 - cal_probs[:, 0]
    preds = np.where(p_attack_cal >= float(threshold), 1 + cal_probs[:, 1:].argmax(axis=1), 0)
    out = pd.DataFrame({
        "row": np.arange(len(preds)),
        "predicted_class": [CLASSES[int(p)] for p in preds],
        "alert": preds != 0,
        "p_attack_calibrated": np.round(p_attack_cal, 4),
        "p_attack_uncalibrated": np.round(1.0 - raw_probs[:, 0], 4),
    })
    for c_idx, c_name in enumerate(CLASSES):
        out[f"prob_{c_name}"] = np.round(cal_probs[:, c_idx], 4)
    return out, x_in, preds, cal_probs


@st.cache_resource
def _cached_bundle(label):
    spec = TRUSTED_MODELS[label]
    return load_verified_bundle(spec["dataset_dir"], spec["run_dir"], spec.get("calibration_file"))


@st.cache_data
def _cached_test_logits(label):
    spec = TRUSTED_MODELS[label]
    model, ckpt, pipe, meta, cal_cfg = _cached_bundle(label)
    with np.load(spec["dataset_dir"] / "dataset.npz", allow_pickle=False) as loaded:
        test_ids = loaded["test"]
        x_test = loaded["x"][test_ids]
        y_test = loaded["y"][test_ids]
    with torch.no_grad():
        logits = model(torch.as_tensor(x_test, dtype=torch.float32)).numpy()
    return logits, y_test


def _plot_shap_bar(features, values, title):
    order = np.argsort(np.abs(values))[-10:]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#ef4444" if values[j] > 0 else "#10b981" for j in order]
    ax.barh([features[j] for j in order], [values[j] for j in order], color=colors)
    ax.axvline(0, color="#374151", lw=0.8)
    ax.set_xlabel("Expected Gradients (SHAP) contribution | Red = tăng xác suất lớp dự đoán, Green = giảm")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Explainable-CL-IoT-IDS Dashboard", layout="wide")
    st.sidebar.title("Explainable-CL-IoT-IDS")
    st.sidebar.caption("Offline Research & Demo Dashboard (CIC-IoT2023)")

    available_models = [k for k, v in TRUSTED_MODELS.items() if (v["run_dir"] / "T4.pt").exists()]
    if not available_models:
        st.error("No trusted model artifacts found under `explainablelot/artifacts/`.")
        return

    selected_model = st.sidebar.selectbox("Trusted Model Bundle", available_models)
    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Overview",
            "2. Dataset Analysis",
            "3. Experiment Comparison",
            "4. Continual Learning",
            "5. Traffic Detection (CSV)",
            "6. Explainability (SHAP)",
            "7. Alert Analysis",
            "8. Benchmark",
        ],
    )

    spec = TRUSTED_MODELS[selected_model]
    ds_dir, run_dir = spec["dataset_dir"], spec["run_dir"]
    model, ckpt, pipeline, meta, cal_cfg = _cached_bundle(selected_model)
    if meta.get("synthetic", False):
        st.warning("SYNTHETIC DATA ONLY — Not real CIC-IoT2023 research results.")

    default_temp = cal_cfg["temperature"] if cal_cfg else 1.0
    default_tau = cal_cfg["alert_threshold"] if cal_cfg else 0.50

    m1_eda = ARTIFACTS / "member1_data_upgrade_v1/eda"
    m2_v1 = ARTIFACTS / "member2_cl_upgrade_v1"
    m3_v1 = ARTIFACTS / "member3_eval_xai_v1"

    if page == "1. Overview":
        st.title("Explainable Continual Learning for Adaptive IoT IDS")
        st.info(
            "**Cách xem Demo nhanh (3 bước):** "
            "① Xem ngay biểu đồ so sánh tổng quan bên dưới → "
            "② Chuyển sang trang **5. Traffic Detection (CSV)** và bấm nút **Chạy Demo Nhanh (50 dòng CIC-IoT2023 thật)** để xem hệ thống phát hiện tấn công + giải thích SHAP từng dòng → "
            "③ Vào trang **7. Alert Analysis** kéo thanh trượt ngưỡng cảnh báo để xem Ma trận nhầm lẫn và FAR thay đổi trực tiếp trên 7.500 mẫu test."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Balanced Macro-F1", "82.69%", "+2.02% vs v1 ER-2000")
        c2.metric("Calibrated FAR Benign", "15.91%", "-3.78% vs v1 ER-2000", delta_color="inverse")
        c3.metric("Lowest Forgetting (Val #1)", "5.01%", "ER Class-Balanced (374 KB)")
        c4.metric("IoT Edge Footprint", "145.8 KB", "DER++-500 (81.07% F1)")

        # Visual Hero Chart: Before vs After Upgrade
        if (M3_FINAL / "final_verified_metrics.csv").exists() and (M3_FINAL / "final_calibration_tradeoff.csv").exists():
            ev = pd.read_csv(M3_FINAL / "final_verified_metrics.csv").groupby("model").mean(numeric_only=True)
            ca = pd.read_csv(M3_FINAL / "final_calibration_tradeoff.csv").groupby("model").mean(numeric_only=True)
            show_models = [
                ("Fine-tuning (v1)", 0.0868, 1.0000),
                ("Baseline v1 ER-2000", float(ev.loc["v1_frozen_er2000", "macro_f1"]), float(ca.loc["v1_frozen_er2000", "far_before"])),
                ("Pareto #3 IoT DER++-500", float(ev.loc["v2_robust_derpp500_iot", "macro_f1"]), float(ca.loc["v2_robust_derpp500_iot", "far_after"])),
                ("Pareto #2 ER-CB (Val #1)", float(ev.loc["v2_robust_er_class_balanced", "macro_f1"]), float(ca.loc["v2_robust_er_class_balanced", "far_after"])),
                ("Pareto #1 DER++ (a0.5,b1.5)", float(ev.loc["v2_robust_derpp_a05_b15", "macro_f1"]), float(ca.loc["v2_robust_derpp_a05_b15", "far_after"])),
            ]
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            names = [x[0] for x in show_models]
            f1s = [x[1] * 100 for x in show_models]
            fars = [x[2] * 100 for x in show_models]
            y_pos = np.arange(len(names))
            axes[0].barh(y_pos, f1s, color=["#9ca3af", "#60a5fa", "#34d399", "#10b981", "#2563eb"])
            axes[0].set_yticks(y_pos, names, fontsize=9)
            axes[0].set_xlim(0, 100)
            axes[0].set_xlabel("Test Macro-F1 (%) ↑")
            axes[0].set_title("Hiệu năng Phân loại (Fine-tuning → v1 → Pareto v2)")
            for i, v in enumerate(f1s):
                axes[0].text(v + 1.2, i, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

            axes[1].barh(y_pos, fars, color=["#9ca3af", "#f87171", "#fb923c", "#f59e0b", "#16a34a"])
            axes[1].set_yticks(y_pos, [""] * len(names))
            axes[1].set_xlim(0, 112)
            axes[1].set_xlabel("Benign False Alarm Rate (%) ↓")
            axes[1].set_title("Tỷ lệ Cảnh báo nhầm (sau Calibration + Ngưỡng)")
            for i, v in enumerate(fars):
                axes[1].text(v + 1.2, i, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            with st.expander("Xem bảng số liệu xác minh đầy đủ (8 cấu hình chính thức)"):
                st.dataframe(ev[["macro_f1", "balanced_accuracy", "fpr_benign", "adr", "forgetting", "bwt", "aia"]].round(4))

        st.caption(f"Active bundle: `{selected_model}` | `T={default_temp:.3f}`, `tau={default_tau:.2f}` | `dataset_id`: `{ckpt['dataset_id']}` | Phạm vi: mô phỏng ngoại tuyến trên CSV, chưa phải IDS/IPS bắt gói tin real-time.")

    elif page == "2. Dataset Analysis":
        st.title("Dataset Analysis & Anti-Leakage Audit (Member 1)")
        if (M1_FINAL / "handover_registry.json").exists():
            st.subheader("6 Dataset Chính thức Bàn giao (0 Overlap ở mọi tầng)")
            reg = json.loads((M1_FINAL / "handover_registry.json").read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(reg["datasets"])[["dataset_name", "split_role", "split_seed", "output_dim", "n_samples", "leakage_passed"]])
        c1, c2 = st.columns(2)
        if (m1_eda / "figures/number_feature_distribution.png").exists():
            c1.image(str(m1_eda / "figures/number_feature_distribution.png"), caption="Bùng nổ thang đo của đặc trưng Number (z = 952.69)")
        if (m1_eda / "figures/pca_visualization.png").exists():
            c2.image(str(m1_eda / "figures/pca_visualization.png"), caption="PCA 2D: Sự chồng lấn giữa DoS và DDoS")
        if (m1_eda / "figures/subclass_distribution.png").exists():
            st.image(str(m1_eda / "figures/subclass_distribution.png"), caption="Phân bố 25 nhãn con CIC-IoT2023")

    elif page == "3. Experiment Comparison":
        st.title("Experiment Comparison (Member 1 & Member 2)")
        col1, col2 = st.columns(2)
        if (m2_v1 / "figures/cl_methods_by_task.png").exists():
            col1.image(str(m2_v1 / "figures/cl_methods_by_task.png"), caption="7 Thuật toán CL qua 4 Task")
        if (m2_v1 / "figures/task_orders_comparison.png").exists():
            col2.image(str(m2_v1 / "figures/task_orders_comparison.png"), caption="Độ nhạy trên 4 Thứ tự Task A/B/C/D")
        if (M2_FINAL / "stageB_forgetting_optimization.csv").exists():
            st.subheader("Tối ưu Catastrophic Forgetting trên v2_robust (Xếp hạng theo Validation Score)")
            st.dataframe(pd.read_csv(M2_FINAL / "stageB_forgetting_optimization.csv").groupby("exp_id")[
                ["val_composite_score", "test_macro_f1", "forgetting", "far_benign", "total_kb"]
            ].mean().sort_values("val_composite_score", ascending=False).round(4))
        if (M2_FINAL / "stageA_dev2026_benchmark.csv").exists():
            st.subheader("Đối chứng Công bằng trên 3 Dataset Chính thức v2 (Split 2026)")
            st.dataframe(pd.read_csv(M2_FINAL / "stageA_dev2026_benchmark.csv").groupby("exp_id")[
                ["test_macro_f1", "forgetting", "far_benign", "recall_DDoS", "total_kb"]
            ].mean().round(4))

    elif page == "4. Continual Learning":
        st.title("Continual Learning Dynamics (T1 → T4, BWT & Task Orders)")
        if (run_dir / "metrics.json").exists():
            traj = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")))
            fig, ax = plt.subplots(figsize=(9, 4))
            for col, lbl in [("macro_f1", "Macro-F1"), ("recall_Benign", "Recall Benign"),
                             ("recall_Recon", "Recall Recon"), ("recall_DoS", "Recall DoS"),
                             ("recall_DDoS", "Recall DDoS"), ("recall_Mirai", "Recall Mirai")]:
                if col in traj.columns:
                    ax.plot(traj["task"], traj[col], marker="o", label=lbl)
            ax.set_xticks(traj["task"], [f"T{t}" for t in traj["task"]])
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Score")
            ax.set_title(f"Diễn biến Recall & Macro-F1 qua các Task — {run_dir.name}")
            ax.legend(ncol=3, fontsize=8)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(traj[["task", "macro_f1", "benign_false_alarm_rate", "recall_Benign", "recall_Recon", "recall_DoS", "recall_DDoS", "recall_Mirai"]].round(4))

    elif page == "5. Traffic Detection (CSV)":
        st.title("Offline Traffic Detection from CSV (Calibrated + Local SHAP)")
        st.info("Bấm **Chạy Demo Nhanh** bên dưới để nạp ngay 50 dòng lưu lượng CIC-IoT2023 thật (đủ 5 lớp) mà không cần chuẩn bị file, hoặc tải file CSV mẫu về rồi upload thử!")

        # Prepare a ready-made 50-row balanced real test sample for 1-click demo & CSV download
        with np.load(ds_dir / "dataset.npz", allow_pickle=False) as loaded:
            t_ids = loaded["test"]
            y_all = loaded["y"]
            sample_rows = np.concatenate([t_ids[y_all[t_ids] == c][:10] for c in range(5)])
            demo_raw_df = pd.DataFrame(loaded["raw"][sample_rows], columns=pipeline["features"])
            demo_true_labels = [CLASSES[int(y_all[i])] for i in sample_rows]
            bg = loaded["x"][loaded["background"]]

        c_ctrl1, c_ctrl2 = st.columns([2, 1])
        use_cal = c_ctrl1.checkbox("Sử dụng Temperature Scaling đã fit trên Validation", value=bool(cal_cfg is not None), disabled=cal_cfg is None)
        active_temp = default_temp if use_cal else 1.0
        tau = c_ctrl1.slider("Ngưỡng cảnh báo tấn công P(Attack) >= tau", 0.50, 0.95, float(round(default_tau, 2)), 0.01)
        is_manual_override = abs(tau - default_tau) > 1e-6 or not use_cal
        if is_manual_override:
            st.warning(f"Đang ở chế độ chỉnh tay (T={active_temp:.3f}, tau={tau:.2f}) — khác mặc định Validation (T={default_temp:.3f}, tau={default_tau:.2f}).")
        elif cal_cfg:
            st.success(f"Đang dùng cấu hình hiệu chuẩn xác minh: T={active_temp:.3f}, tau={tau:.2f} (Test FAR={cal_cfg['test_metrics_after']['far_benign']*100:.2f}%, ADR={cal_cfg['test_metrics_after']['adr']*100:.2f}%).")

        c_btn1, c_btn2 = st.columns(2)
        if c_btn1.button("🚀 Chạy Demo Nhanh (50 dòng CIC-IoT2023 thật)", type="primary"):
            st.session_state["demo_active"] = True
        c_btn2.download_button(
            "📥 Tải file CSV mẫu (50 dòng chuẩn schema)",
            data=demo_raw_df.to_csv(index=False).encode("utf-8"),
            file_name=f"sample_ciciot2023_{len(pipeline['features'])}f.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Hoặc upload file CSV lưu lượng của bạn", type=["csv"])
        active_df = None
        true_labels = None
        if uploaded is not None:
            active_df = pd.read_csv(uploaded)
            st.session_state["demo_active"] = False
        elif st.session_state.get("demo_active", False):
            active_df = demo_raw_df
            true_labels = demo_true_labels

        if active_df is not None:
            try:
                out_df, x_in, preds, cal_probs = predict_csv_dataframe(
                    active_df, model, pipeline, temperature=active_temp, threshold=tau
                )
                if true_labels is not None:
                    out_df.insert(1, "true_class_demo", true_labels)
                n_total = len(out_df)
                n_alerts = int(out_df["alert"].sum())
                n_benign = n_total - n_alerts

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Tổng số luồng", n_total)
                m2.metric("Cảnh báo tấn công", n_alerts, f"{n_alerts/max(1,n_total)*100:.1f}%")
                m3.metric("Lưu lượng Benign", n_benign)
                if true_labels is not None:
                    acc_demo = float(np.mean(out_df["predicted_class"] == out_df["true_class_demo"]))
                    m4.metric("Độ chính xác mẫu Demo", f"{acc_demo*100:.1f}%")
                else:
                    m4.metric("Chế độ", "Unlabeled CSV")

                # Visual predicted class counts
                counts = out_df["predicted_class"].value_counts().reindex(CLASSES, fill_value=0)
                st.bar_chart(counts)
                st.dataframe(out_df, use_container_width=True)
                st.download_button(
                    "💾 Tải kết quả dự đoán (CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{run_dir.name}.csv",
                    mime="text/csv",
                )

                st.subheader("🔍 Giải thích SHAP cục bộ cho một dòng vừa dự đoán")
                row_to_explain = st.number_input("Chọn số thứ tự dòng (row) muốn giải thích", 0, len(x_in) - 1, 0)
                prob_m = SeenProbabilities(model, ckpt["seen"], temperature=active_temp, seen_classes=ckpt.get("seen_classes"))
                target_c = int(preds[row_to_explain])
                attr = expected_gradients(prob_m, x_in[row_to_explain:row_to_explain + 1], bg, target_class=target_c, nsamples=80, seed=2026)[0]
                true_txt = f" | Nhãn thật: {true_labels[row_to_explain]}" if true_labels is not None else ""
                fig = _plot_shap_bar(
                    ckpt["features"], attr,
                    f"Row {row_to_explain} → Dự đoán: {CLASSES[target_c]} (P_cal={cal_probs[row_to_explain, target_c]:.3f}){true_txt}"
                )
                st.pyplot(fig)
                plt.close(fig)
            except ValueError as err:
                st.error(f"Lỗi kiểm tra dữ liệu đầu vào: {err}")

    elif page == "6. Explainability (SHAP)":
        st.title("Explainable AI — Giải thích Ca Chẩn đoán & Explanation Drift (T1 → T4)")
        if (M3_FINAL / "local_explanations_cases.json").exists():
            all_cases = json.loads((M3_FINAL / "local_explanations_cases.json").read_text(encoding="utf-8"))
            st.subheader("Giải thích Trực quan 4 Ca Chẩn đoán Điển hình")
            case_model = st.selectbox("Chọn mô hình phân tích ca", list(all_cases.keys()))
            case_type = st.radio(
                "Chọn loại tình huống",
                ["benign_correct", "attack_correct", "false_alarm", "missed_attack"],
                horizontal=True,
            )
            info = all_cases[case_model].get(case_type)
            if info:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Nhãn thật", info["true_class"])
                c2.metric("Dự đoán", info["predicted_class"])
                c3.metric("P(Attack) đã hiệu chuẩn", f"{info['calibrated_attack_prob']:.3f}")
                c4.metric("Lớp đang giải thích", info["explained_class"])
                feats = [x["feature"] for x in info["top5_contributions"]]
                vals = [x["contribution"] for x in info["top5_contributions"]]
                fig = _plot_shap_bar(feats, np.array(vals), f"Top-5 đặc trưng quyết định ({case_type} | {info['sample_id']})")
                st.pyplot(fig)
                plt.close(fig)

        if (m3_v1 / "figures/explanation_drift_trajectory.png").exists():
            st.subheader("Diễn biến Explanation Drift qua T1 → T4 (Softmax vs Raw Logit)")
            st.image(str(m3_v1 / "figures/explanation_drift_trajectory.png"))
        if (M3_FINAL / "final_xai_fidelity.csv").exists():
            st.subheader("Độ trung thực giải thích (Top-k Feature Removal Fidelity)")
            st.dataframe(pd.read_csv(M3_FINAL / "final_xai_fidelity.csv"))

    elif page == "7. Alert Analysis":
        st.title("Interactive Calibration & Alert Threshold Simulator (7,500 Held-Out Test Rows)")
        logits_test, y_test = _cached_test_logits(selected_model)
        sim_tau = st.slider(
            "Kéo để thử ngưỡng cảnh báo P_cal(Attack) >= tau (mặc định = ngưỡng tối ưu trên Validation)",
            0.50, 0.95, float(round(default_tau, 2)), 0.01,
        )
        cal_probs = softmax_np(logits_test, temperature=default_temp)
        p_att = 1.0 - cal_probs[:, 0]
        preds = np.where(p_att >= sim_tau, 1 + cal_probs[:, 1:].argmax(axis=1), 0)
        far = float(np.mean(preds[y_test == 0] != 0))
        adr = float(np.mean(preds[y_test != 0] != 0))
        missed = int(np.sum((y_test != 0) & (preds == 0)))
        fa_10k = int(round(far * 10000))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("FAR Benign (Cảnh báo nhầm)", f"{far*100:.2f}%")
        k2.metric("Attack Detection Rate", f"{adr*100:.2f}%")
        k3.metric("Tấn công bị bỏ sót", f"{missed} / {int(np.sum(y_test != 0))}")
        k4.metric("Cảnh báo nhầm / 10k Benign", f"{fa_10k:,}")

        cm = confusion_matrix(y_test, preds, labels=list(range(5)))
        c_left, c_right = st.columns([1.2, 1])
        fig, ax = plt.subplots(figsize=(6, 4.8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(5), CLASSES, rotation=25)
        ax.set_yticks(range(5), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Live Confusion Matrix (T={default_temp:.3f}, tau={sim_tau:.2f})")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=9)
        fig.tight_layout()
        c_left.pyplot(fig)
        plt.close(fig)

        if (m3_v1 / "figures/reliability_diagram.png").exists():
            c_right.image(str(m3_v1 / "figures/reliability_diagram.png"), caption="Reliability Diagram (Before vs After Temperature Scaling)")
        if (m3_v1 / "figures/precision_recall_curve.png").exists():
            st.image(str(m3_v1 / "figures/precision_recall_curve.png"), caption="Attack vs Benign Precision-Recall Curve")

    elif page == "8. Benchmark":
        st.title("System Benchmarking (Latency, Throughput, Memory & RAM)")
        if (m3_v1 / "system_benchmark.csv").exists():
            st.dataframe(pd.read_csv(m3_v1 / "system_benchmark.csv"))
        if (m3_v1 / "statistical_analysis.json").exists():
            st.subheader("Statistical Analysis & Variance Decomposition")
            st.json(json.loads((m3_v1 / "statistical_analysis.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
