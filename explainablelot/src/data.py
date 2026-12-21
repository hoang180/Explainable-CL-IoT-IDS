"""Bounded sampling, global duplicate audit and T1-only preprocessing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .leakage import audit_dataset_leakage, deduplicate_clean_indices
from .preprocessing import VALID_METHODS, fit_flexible_pipeline, transform_with_pipeline
from .protocol import CLASSES, TASKS, LABELS, audit_splits, file_sha256, folder_label


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def numeric(frame, features):
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    converted = frame[features].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in features if (frame[c].notna() & converted[c].isna()).any()]
    if bad:
        raise ValueError(f"Non-numeric features {bad}; use --drop for metadata columns")
    return converted.replace([np.inf, -np.inf], np.nan)


def transform(frame, pipeline):
    x = numeric(frame, pipeline["features"]).to_numpy(dtype=np.float64)
    x = np.where(np.isnan(x), pipeline["medians"], x)
    x = pipeline["scaler"].transform(x).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values after preprocessing")
    return x


def stratified_split(labels, seed):
    indices = np.arange(len(labels))
    train, rest = train_test_split(indices, test_size=.3, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=.5, stratify=labels[rest], random_state=seed)
    return train, val, test


def fit_pipeline(raw, train_t1):
    first_task = raw.iloc[train_t1].dropna(axis="columns", how="all")
    if first_task.empty:
        raise ValueError("No usable numeric T1 features")
    medians = first_task.median()
    filled = first_task.fillna(medians).to_numpy(dtype=np.float64)
    return {"features": first_task.columns.tolist(), "medians": medians.to_numpy(dtype=np.float64),
            "scaler": StandardScaler().fit(filled)}


def prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    files = sorted(Path(args.raw).rglob("*.csv"))
    if not files:
        raise ValueError("No CSV files found")
    mapping = LABELS if not args.mapping else json.loads(Path(args.mapping).read_text(encoding="utf-8"))
    if any(v is not None and v not in CLASSES for v in mapping.values()):
        raise ValueError("Mapping values must be one of the five class names or null")
    is_synthetic = args.synthetic or any((f.parent / "_SYNTHETIC.json").exists() for f in files)
    rng = np.random.default_rng(args.seed)
    counts, excluded, duplicate = Counter(), Counter(), 0
    pools = [pd.DataFrame() for _ in CLASSES]
    features = None
    sources = []
    upstream = []
    for parent in sorted({file.parent for file in files}):
        if (parent/"curation.json").exists():
            upstream.append(json.loads((parent/"curation.json").read_text(encoding="utf-8")))
    # Disk-backed exact feature-hash set: duplicates across files/chunks/splits.
    db = sqlite3.connect(out / "dedup.sqlite")
    db.execute("CREATE TABLE samples (digest TEXT PRIMARY KEY, label INTEGER)")
    try:
        for file in files:
            sources.append({"path": str(file.resolve()), "bytes": file.stat().st_size})
            offset = 0
            for chunk in pd.read_csv(file, chunksize=args.chunksize):
                chunk.columns = chunk.columns.str.strip()
                if chunk.columns.duplicated().any():
                    raise ValueError(f"Duplicate column names: {file}")
                label_col = next((c for c in chunk if c.lower() == args.label.lower()), None)
                if label_col is None and not getattr(args, "labels_from_folders", False):
                    raise ValueError(f"Missing label column {args.label}: {file}")
                labels = (chunk[label_col].astype(str).str.strip() if label_col is not None else
                          pd.Series(folder_label(file.parent.name), index=chunk.index))
                unknown = set(labels.unique()) - set(mapping)
                if unknown:
                    raise ValueError(f"Unknown labels {sorted(unknown)}; supply --mapping JSON explicitly")
                counts.update(labels.tolist())
                ids = [f"{file.relative_to(Path(args.raw))}:{offset+i}" for i in range(len(chunk))]
                offset += len(chunk)
                mapped = labels.map(mapping)
                excluded.update(labels[mapped.isna()].tolist())
                drop = {label_col, *args.drop}
                candidates = [c for c in chunk if c not in drop and not c.lower().startswith("unnamed:")]
                if features is None:
                    features = candidates
                if set(candidates) != set(features):
                    raise ValueError(f"Feature schema differs: {file}")
                values = numeric(chunk, features)
                keep = []
                for i in np.flatnonzero(mapped.notna().to_numpy()):
                    row = values.iloc[i].to_numpy(dtype="<f8", copy=True)
                    row[row == 0] = 0  # canonicalize negative zero
                    row[np.isnan(row)] = np.nan
                    digest = hashlib.sha256(row.tobytes()).hexdigest()
                    label = CLASSES.index(mapped.iloc[i])
                    old = db.execute("SELECT label FROM samples WHERE digest=?", (digest,)).fetchone()
                    if old is not None:
                        if old[0] != label:
                            raise ValueError("Identical features have conflicting labels; audit source data")
                        duplicate += 1
                        continue
                    db.execute("INSERT INTO samples VALUES (?, ?)", (digest, label))
                    keep.append(i)
                db.commit()
                if not keep:
                    continue
                selected = values.iloc[keep].copy()
                selected["_id"] = np.asarray(ids)[keep]
                selected["_class"] = [CLASSES.index(v) for v in mapped.iloc[keep]]
                selected["_priority"] = rng.random(len(keep))
                # Independent random keys implement a uniform bounded sample per class.
                for c in range(5):
                    pools[c] = pd.concat([pools[c], selected[selected._class == c]], ignore_index=True)
                    pools[c] = pools[c].nsmallest(args.per_class, "_priority")
    finally:
        db.close()
    if any(len(pool) < 20 for pool in pools):
        raise ValueError(f"Need >=20 unique rows per class, got {[len(p) for p in pools]}")
    frame = pd.concat(pools, ignore_index=True)
    y = frame._class.to_numpy(dtype=np.int64)
    raw_full = frame[features].to_numpy(dtype=np.float64)
    # Remove any float32-precision duplicates or conflicts BEFORE splitting (fixes float32 train/test leakage).
    clean_idx = deduplicate_clean_indices(raw_full, y, dtype=np.float32)
    float32_removed = int(len(frame) - len(clean_idx))
    if float32_removed > 0:
        frame = frame.iloc[clean_idx].reset_index(drop=True)
        y = frame._class.to_numpy(dtype=np.int64)
    train, val, test = stratified_split(y, args.seed)
    t1 = train[y[train] < 2]
    raw = frame[features]
    method = getattr(args, "preprocess", "standard")
    clip_value = getattr(args, "clip_value", None)
    corr_threshold = getattr(args, "corr_threshold", None)
    pca_variance = getattr(args, "pca_variance", None)
    drop_features = getattr(args, "drop_features", None)
    if (method == "standard" and clip_value is None and corr_threshold is None
            and pca_variance is None and not drop_features):
        pipeline = fit_pipeline(raw, t1)
        active = pipeline["features"]
        x = transform(frame, pipeline)
    else:
        pipeline = fit_flexible_pipeline(
            raw, t1, method=method, clip_value=clip_value,
            drop_features=drop_features, corr_threshold=corr_threshold,
            pca_variance=pca_variance, seed=args.seed,
        )
        active = pipeline["features"]
        x = transform_with_pipeline(raw, pipeline)
    ids = frame._id.to_numpy(dtype=str)
    background = np.concatenate([rng.choice(train[y[train] == c], min(50, (y[train] == c).sum()), replace=False) for c in [0, 1]])
    audit_splits(train, val, test, background, y)
    leakage_audit = audit_dataset_leakage(
        frame[active].to_numpy(dtype=np.float64), x, y, train, val, test,
        background=background, fail_fast=True,
    )
    np.savez_compressed(out / "dataset.npz", x=x, y=y, ids=ids, train=train, val=val, test=test,
                        background=background, raw=frame[active].to_numpy(dtype=np.float64))
    dataset_id = file_sha256(out / "dataset.npz")
    pipeline["dataset_id"] = dataset_id
    joblib.dump(pipeline, out / "pipeline.joblib")
    frame[["_id", "_class"]].assign(split=np.select([frame.index.isin(train), frame.index.isin(val)], ["train", "val"], default="test")).to_csv(out / "split_manifest.csv", index=False)
    save_json(out / "label_mapping.json", mapping)
    save_json(out / "metadata.json", {
        "synthetic": is_synthetic, "dataset_id": dataset_id, "seed": args.seed, "sources": sources,
        "label_source": "column, or explicit original folder aliases when column absent" if getattr(args, "labels_from_folders", False) else "column",
        "raw_label_counts": dict(counts), "excluded_label_counts": dict(excluded),
        "upstream_curation": upstream,
        "duplicates_removed": duplicate, "float32_duplicates_removed": float32_removed,
        "leakage_audit_passed": leakage_audit["passed"],
        "preprocessing_method": method,
        "features": active,
        "dropped_empty_t1": sorted(set(features)-set(active)),
        "class_names": CLASSES, "sampled_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "split_counts": {s: np.bincount(y[idx], minlength=5).tolist() for s, idx in [("train", train), ("val", val), ("test", test)]},
        "background_ids": ids[background].tolist(),
        "split_limitation": "Stratified random rows after global float64+float32 deduplication; correlated flows may cross splits. No session independence claim."
    })
    print(f"Prepared {len(frame)} rows, {len(active)} features in {out}")


def synthetic(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(123)
    names = ["BenignTraffic", "Recon-PortScan", "DoS-TCP_Flood", "DDoS-TCP_Flood", "Mirai-udpplain"]
    frames = []
    for c, name in enumerate(names):
        x = rng.normal(size=(args.rows, 12))
        x[:, c] += 3
        frame = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(12)])
        frame["label"] = name
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(out / "synthetic.csv", index=False)
    save_json(out / "_SYNTHETIC.json", {"synthetic": True, "purpose": "Pipeline testing only"})
    print("SYNTHETIC DATA ONLY; not CIC-IoT2023 research results")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="label")
    p.add_argument("--labels-from-folders", action="store_true", help="Use validated original CIC folder names when label column is absent")
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--mapping")
    p.add_argument("--per-class", type=int, default=10000)
    p.add_argument("--chunksize", type=int, default=50000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--preprocess", choices=sorted(VALID_METHODS), default="standard")
    p.add_argument("--clip-value", type=float)
    p.add_argument("--corr-threshold", type=float)
    p.add_argument("--pca-variance", type=float)
    p.add_argument("--drop-features", nargs="*", default=[])
    p.set_defaults(func=prepare)
    s = sub.add_parser("synthetic")
    s.add_argument("--out", required=True)
    s.add_argument("--rows", type=int, default=300)
    s.set_defaults(func=synthetic)
    args = parser.parse_args()
    if getattr(args, "per_class", 20) < 20 or getattr(args, "chunksize", 1) < 1:
        parser.error("per-class >=20 and chunksize >=1 required")
    args.func(args)


if __name__ == "__main__":
    main()
