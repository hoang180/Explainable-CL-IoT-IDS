"""Configurable, strictly Train-T1-only preprocessing, feature selection, and PCA."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

VALID_METHODS = {"standard", "minmax", "robust", "log_standard", "standard_clip"}


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _select_uncorrelated_t1(frame_t1, threshold):
    """Unsupervised greedy correlation pruning fit strictly on Train-T1."""
    cols = list(frame_t1.columns)
    corr = frame_t1.corr(method="pearson").abs().fillna(0.0).to_numpy()
    dropped = set()
    for i in range(len(cols)):
        if i in dropped:
            continue
        for j in range(i + 1, len(cols)):
            if j not in dropped and corr[i, j] > threshold:
                dropped.add(j)
    kept = [c for idx, c in enumerate(cols) if idx not in dropped]
    removed = [c for idx, c in enumerate(cols) if idx in dropped]
    return kept, removed


def fit_flexible_pipeline(
    raw_df,
    train_t1_indices,
    method="standard",
    clip_value=None,
    drop_features=None,
    corr_threshold=None,
    drop_zero_var_t1=False,
    pca_variance=None,
    seed=2026,
):
    """Fit all preprocessing parameters strictly on Train-T1 rows."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported preprocessing method: {method}. Choose from {sorted(VALID_METHODS)}")
    if method == "standard_clip" and (clip_value is None or clip_value <= 0):
        raise ValueError("standard_clip requires positive clip_value")
    if corr_threshold is not None and not (0.0 < corr_threshold < 1.0):
        raise ValueError("corr_threshold must be in (0, 1)")
    if pca_variance is not None and not (0.0 < pca_variance <= 1.0):
        raise ValueError("pca_variance must be in (0, 1]")

    drop_set = set(drop_features or [])
    input_features = list(raw_df.columns)
    t1_raw = raw_df.iloc[train_t1_indices].replace([np.inf, -np.inf], np.nan)

    # 1. Explicit drops & all-NaN columns on Train-T1
    candidate_cols = [c for c in input_features if c not in drop_set]
    t1_sub = t1_raw[candidate_cols].dropna(axis="columns", how="all")
    if t1_sub.empty:
        raise ValueError("No usable numeric features left on Train-T1")
    dropped_empty = sorted(set(candidate_cols) - set(t1_sub.columns))

    # 2. Median imputation fit on Train-T1
    medians_series = t1_sub.median()
    t1_filled_df = t1_sub.fillna(medians_series)

    # 3. Optional zero-variance pruning on Train-T1
    dropped_zero_var = []
    if drop_zero_var_t1:
        stds = t1_filled_df.std(ddof=0)
        dropped_zero_var = sorted(stds[stds == 0.0].index.tolist())
        t1_filled_df = t1_filled_df.drop(columns=dropped_zero_var)

    # 4. Optional unsupervised correlation pruning on Train-T1
    dropped_corr = []
    if corr_threshold is not None:
        kept_cols, dropped_corr = _select_uncorrelated_t1(t1_filled_df, corr_threshold)
        t1_filled_df = t1_filled_df[kept_cols]

    selected_features = list(t1_filled_df.columns)
    if not selected_features:
        raise ValueError("Feature selection removed all features")
    medians = medians_series[selected_features].to_numpy(dtype=np.float64)
    arr = t1_filled_df.to_numpy(dtype=np.float64)

    # 5. Transform & Scaler fit on Train-T1
    if method == "log_standard":
        arr = _signed_log1p(arr)
        scaler = StandardScaler().fit(arr)
    elif method in {"standard", "standard_clip"}:
        scaler = StandardScaler().fit(arr)
    elif method == "minmax":
        scaler = MinMaxScaler().fit(arr)
    elif method == "robust":
        scaler = RobustScaler().fit(arr)

    arr = scaler.transform(arr)
    if method == "standard_clip":
        arr = np.clip(arr, -float(clip_value), float(clip_value))

    # 6. Optional PCA fit on Train-T1
    pca = None
    if pca_variance is not None:
        pca = PCA(n_components=pca_variance, random_state=seed).fit(arr)

    output_dim = int(pca.n_components_) if pca is not None else len(selected_features)
    return {
        "pipeline_version": "2.0",
        "method": method,
        "clip_value": float(clip_value) if clip_value is not None else None,
        "corr_threshold": float(corr_threshold) if corr_threshold is not None else None,
        "drop_zero_var_t1": bool(drop_zero_var_t1),
        "pca_variance": float(pca_variance) if pca_variance is not None else None,
        "input_features": input_features,
        "features": selected_features,
        "output_features": [f"PC{i+1}" for i in range(output_dim)] if pca is not None else list(selected_features),
        "dropped_explicit": sorted(drop_set & set(input_features)),
        "dropped_empty_t1": dropped_empty,
        "dropped_zero_var_t1": dropped_zero_var,
        "dropped_high_corr_t1": dropped_corr,
        "medians": medians,
        "scaler": scaler,
        "pca": pca,
        "output_dim": output_dim,
    }


def transform_with_pipeline(raw_df, pipeline):
    """Apply a Train-T1-fitted flexible pipeline with strict schema and finiteness checks."""
    required = pipeline["features"]
    missing = set(required) - set(raw_df.columns)
    if missing:
        raise ValueError(f"Missing required features for pipeline: {sorted(missing)}")
    sub = raw_df[required].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in required if (raw_df[c].notna() & sub[c].isna()).any()]
    if bad:
        raise ValueError(f"Non-numeric values found in columns: {bad}")
    x = sub.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    x = np.where(np.isnan(x), pipeline["medians"], x)
    if pipeline["method"] == "log_standard":
        x = _signed_log1p(x)
    x = pipeline["scaler"].transform(x)
    if pipeline["method"] == "standard_clip" and pipeline["clip_value"] is not None:
        x = np.clip(x, -pipeline["clip_value"], pipeline["clip_value"])
    if pipeline["pca"] is not None:
        x = pipeline["pca"].transform(x)
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values produced after flexible preprocessing")
    return x
