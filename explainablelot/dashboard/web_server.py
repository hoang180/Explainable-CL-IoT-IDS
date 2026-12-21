"""FastAPI Backend for the Modern Glassmorphic Explainable-CL-IoT-IDS Dashboard.

Reuses all strict verification & inference functions from dashboard/app.py
(trusted artifacts only, dataset_id & checkpoint_sha256 checks, no arbitrary pickles).
"""
import io
import json
from pathlib import Path
import sys
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.app import (
    ARTIFACTS,
    M1_FINAL,
    M2_FINAL,
    M3_FINAL,
    TRUSTED_MODELS,
    load_verified_bundle,
    predict_csv_dataframe,
)
from src.calibration import softmax_np
from src.explain_drift import expected_gradients
from src.model import SeenProbabilities
from src.protocol import CLASSES

app = FastAPI(title="Explainable-CL-IoT-IDS Modern Dashboard API")

MODEL_KEYS = [k for k, v in TRUSTED_MODELS.items() if (v["run_dir"] / "T4.pt").exists()]
_BUNDLE_CACHE = {}
_LOGITS_CACHE = {}
_DEMO_CACHE = {}


def _get_bundle(model_idx: int):
    if model_idx < 0 or model_idx >= len(MODEL_KEYS):
        raise HTTPException(status_code=404, detail="Invalid model index")
    key = MODEL_KEYS[model_idx]
    if key not in _BUNDLE_CACHE:
        spec = TRUSTED_MODELS[key]
        _BUNDLE_CACHE[key] = load_verified_bundle(
            spec["dataset_dir"], spec["run_dir"], spec.get("calibration_file")
        )
    return key, TRUSTED_MODELS[key], _BUNDLE_CACHE[key]


def _get_test_logits(model_idx: int):
    key, spec, (model, ckpt, pipe, meta, cal_cfg) = _get_bundle(model_idx)
    if key not in _LOGITS_CACHE:
        with np.load(spec["dataset_dir"] / "dataset.npz", allow_pickle=False) as loaded:
            t_ids = loaded["test"]
            x_test = loaded["x"][t_ids]
            y_test = loaded["y"][t_ids]
        with torch.no_grad():
            logits = model(torch.as_tensor(x_test, dtype=torch.float32)).numpy()
        _LOGITS_CACHE[key] = (logits, y_test)
    return _LOGITS_CACHE[key]


def _get_demo_sample(model_idx: int):
    key, spec, (model, ckpt, pipe, meta, cal_cfg) = _get_bundle(model_idx)
    if key not in _DEMO_CACHE:
        with np.load(spec["dataset_dir"] / "dataset.npz", allow_pickle=False) as loaded:
            t_ids = loaded["test"]
            y_all = loaded["y"]
            sample_rows = np.concatenate([t_ids[y_all[t_ids] == c][:10] for c in range(5)])
            raw_df = pd.DataFrame(loaded["raw"][sample_rows], columns=pipe["features"])
            true_labels = [CLASSES[int(y_all[i])] for i in sample_rows]
            bg = loaded["x"][loaded["background"]]
        _DEMO_CACHE[key] = (raw_df, true_labels, bg)
    return _DEMO_CACHE[key]


def _safe_json_records(df: pd.DataFrame):
    return json.loads(df.to_json(orient="records"))


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/overview")
def api_overview():
    models_meta = []
    for idx, key in enumerate(MODEL_KEYS):
        _, spec, (_, ckpt, pipe, meta, cal_cfg) = _get_bundle(idx)
        models_meta.append({
            "idx": idx,
            "label": key,
            "eval_key": spec.get("eval_key", ""),
            "arch": ckpt.get("arch", "mlp"),
            "n_features": len(ckpt["features"]),
            "dataset_version": meta.get("dataset_version", "v1_frozen"),
            "dataset_id": ckpt["dataset_id"],
            "temperature": cal_cfg["temperature"] if cal_cfg else 1.0,
            "alert_threshold": cal_cfg["alert_threshold"] if cal_cfg else 0.50,
            "calibration": cal_cfg,
        })

    def read_csv_grouped(path, group_col):
        if not path.exists():
            return []
        df = pd.read_csv(path)
        g = df.groupby(group_col, as_index=False).mean(numeric_only=True)
        return _safe_json_records(g)

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    m1_eda = ARTIFACTS / "member1_data_upgrade_v1/eda"
    m2_v1 = ARTIFACTS / "member2_cl_upgrade_v1"
    m3_v1 = ARTIFACTS / "member3_eval_xai_v1"

    return {
        "models": models_meta,
        "classes": CLASSES,
        "final_metrics": read_csv_grouped(M3_FINAL / "final_verified_metrics.csv", "model"),
        "final_calibration": read_csv_grouped(M3_FINAL / "final_calibration_tradeoff.csv", "model"),
        "handover_registry": read_json(M1_FINAL / "handover_registry.json"),
        "number_audit": read_json(m1_eda / "number_feature_audit.json"),
        "leakage_baseline": read_json(m1_eda / "leakage_audit_baseline.json"),
        "subclass_counts": _safe_json_records(pd.read_csv(m1_eda / "subclass_distribution.csv")) if (m1_eda / "subclass_distribution.csv").exists() else [],
        "stageA_benchmark": read_csv_grouped(M2_FINAL / "stageA_dev2026_benchmark.csv", "exp_id"),
        "stageB_forgetting": read_csv_grouped(M2_FINAL / "stageB_forgetting_optimization.csv", "exp_id"),
        "cl_algorithms_v1": read_csv_grouped(m2_v1 / "cl_algorithms_comparison.csv", "method"),
        "buffer_strategies": read_csv_grouped(m2_v1 / "buffer_strategies_comparison.csv", "strategy"),
        "task_orders": _safe_json_records(
            pd.read_csv(m2_v1 / "task_orders_comparison.csv").groupby(["order", "method"], as_index=False).mean(numeric_only=True)
        ) if (m2_v1 / "task_orders_comparison.csv").exists() else [],
        "xai_cases": read_json(M3_FINAL / "local_explanations_cases.json"),
        "xai_drift": _safe_json_records(pd.read_csv(M3_FINAL / "final_xai_drift.csv")) if (M3_FINAL / "final_xai_drift.csv").exists() else [],
        "xai_fidelity": _safe_json_records(pd.read_csv(M3_FINAL / "final_xai_fidelity.csv")) if (M3_FINAL / "final_xai_fidelity.csv").exists() else [],
        "benchmark": _safe_json_records(pd.read_csv(m3_v1 / "system_benchmark.csv")) if (m3_v1 / "system_benchmark.csv").exists() else [],
        "statistical_analysis": read_json(m3_v1 / "statistical_analysis.json"),
    }


@app.get("/api/model/{model_idx}/trajectory")
def api_trajectory(model_idx: int):
    _, spec, (_, _, _, _, cal_cfg) = _get_bundle(model_idx)
    m_path = spec["run_dir"] / "metrics.json"
    traj = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else []
    return {"run_name": spec["run_dir"].name, "trajectory": traj, "calibration": cal_cfg}


@app.get("/api/model/{model_idx}/threshold")
def api_threshold(model_idx: int, tau: float = Query(0.50, ge=0.50, le=0.95), use_cal: bool = True):
    _, _, (_, _, _, _, cal_cfg) = _get_bundle(model_idx)
    logits, y_test = _get_test_logits(model_idx)
    temp = (cal_cfg["temperature"] if cal_cfg else 1.0) if use_cal else 1.0
    probs = softmax_np(logits, temperature=temp)
    p_att = 1.0 - probs[:, 0]
    preds = np.where(p_att >= tau, 1 + probs[:, 1:].argmax(axis=1), 0)
    far = float(np.mean(preds[y_test == 0] != 0))
    adr = float(np.mean(preds[y_test != 0] != 0))
    missed = int(np.sum((y_test != 0) & (preds == 0)))
    cm = confusion_matrix(y_test, preds, labels=list(range(5))).tolist()
    return {
        "temperature": temp,
        "tau": tau,
        "far_benign": far,
        "adr": adr,
        "missed_attacks": missed,
        "total_attacks": int(np.sum(y_test != 0)),
        "fa_per_10k": int(round(far * 10000)),
        "confusion_matrix": cm,
    }


@app.get("/api/model/{model_idx}/demo-traffic")
def api_demo_traffic(model_idx: int, tau: Optional[float] = None, use_cal: bool = True):
    _, _, (model, ckpt, pipe, _, cal_cfg) = _get_bundle(model_idx)
    raw_df, true_labels, _ = _get_demo_sample(model_idx)
    temp = (cal_cfg["temperature"] if cal_cfg else 1.0) if use_cal else 1.0
    eff_tau = (cal_cfg["alert_threshold"] if cal_cfg else 0.50) if tau is None else tau
    out_df, _, preds, _ = predict_csv_dataframe(raw_df, model, pipe, temperature=temp, threshold=eff_tau)
    out_df.insert(1, "true_class", true_labels)
    counts = {c: int((out_df["predicted_class"] == c).sum()) for c in CLASSES}
    acc = float(np.mean(out_df["predicted_class"] == out_df["true_class"]))
    return {
        "temperature": temp,
        "tau": eff_tau,
        "total": len(out_df),
        "alerts": int(out_df["alert"].sum()),
        "benign": int((~out_df["alert"]).sum()),
        "demo_accuracy": acc,
        "class_counts": counts,
        "rows": _safe_json_records(out_df),
    }


@app.get("/api/model/{model_idx}/sample-csv", response_class=PlainTextResponse)
def api_sample_csv(model_idx: int):
    raw_df, _, _ = _get_demo_sample(model_idx)
    return PlainTextResponse(
        raw_df.to_csv(index=False),
        headers={"Content-Disposition": f"attachment; filename=sample_ciciot2023_m{model_idx}.csv"},
    )


@app.post("/api/model/{model_idx}/predict-csv")
async def api_predict_csv(
    model_idx: int,
    file: UploadFile = File(...),
    tau: Optional[float] = Query(None),
    use_cal: bool = Query(True),
):
    _, _, (model, ckpt, pipe, _, cal_cfg) = _get_bundle(model_idx)
    temp = (cal_cfg["temperature"] if cal_cfg else 1.0) if use_cal else 1.0
    eff_tau = (cal_cfg["alert_threshold"] if cal_cfg else 0.50) if tau is None else tau
    content = await file.read()
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
        out_df, _, _, _ = predict_csv_dataframe(raw_df, model, pipe, temperature=temp, threshold=eff_tau)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    counts = {c: int((out_df["predicted_class"] == c).sum()) for c in CLASSES}
    return {
        "temperature": temp,
        "tau": eff_tau,
        "total": len(out_df),
        "alerts": int(out_df["alert"].sum()),
        "benign": int((~out_df["alert"]).sum()),
        "demo_accuracy": None,
        "class_counts": counts,
        "rows": _safe_json_records(out_df.head(200)),
    }


@app.get("/api/model/{model_idx}/explain-demo-row/{row_idx}")
def api_explain_demo_row(model_idx: int, row_idx: int, tau: Optional[float] = None, use_cal: bool = True):
    _, _, (model, ckpt, pipe, _, cal_cfg) = _get_bundle(model_idx)
    raw_df, true_labels, bg = _get_demo_sample(model_idx)
    if row_idx < 0 or row_idx >= len(raw_df):
        raise HTTPException(status_code=400, detail="Row index out of range")
    temp = (cal_cfg["temperature"] if cal_cfg else 1.0) if use_cal else 1.0
    eff_tau = (cal_cfg["alert_threshold"] if cal_cfg else 0.50) if tau is None else tau
    _, x_in, preds, cal_probs = predict_csv_dataframe(
        raw_df.iloc[row_idx:row_idx + 1], model, pipe, temperature=temp, threshold=eff_tau
    )
    target_c = int(preds[0])
    prob_m = SeenProbabilities(model, ckpt["seen"], temperature=temp, seen_classes=ckpt.get("seen_classes"))
    attr = expected_gradients(prob_m, x_in, bg, target_class=target_c, nsamples=80, seed=2026)[0]
    order = np.argsort(np.abs(attr))[-10:][::-1]
    return {
        "row": row_idx,
        "true_class": true_labels[row_idx],
        "predicted_class": CLASSES[target_c],
        "prob_predicted": float(cal_probs[0, target_c]),
        "p_attack": float(1.0 - cal_probs[0, 0]),
        "contributions": [
            {"feature": ckpt["features"][j], "value": float(attr[j])} for j in order
        ],
    }
