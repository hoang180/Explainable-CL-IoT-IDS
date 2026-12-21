"""CLI to build a versioned dataset using Hierarchical Subclass Sampling and Group/Time Split.

Requires a curated CSV containing per-row original subclass labels (`label`), and optionally
verified `--group-col` (session/device/capture ID) or `--time-col` (timestamp).
Never fabricates subclass labels, provenance, or group IDs if absent.
"""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import save_json, stratified_split
from src.leakage import audit_dataset_leakage, deduplicate_clean_indices
from src.preprocessing import VALID_METHODS, fit_flexible_pipeline, transform_with_pipeline
from src.protocol import CLASSES, LABELS, audit_splits, file_sha256
from src.sampling import group_stratified_split, hierarchical_stratified_indices, time_based_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-csv", type=Path, required=True, help="Curated CSV with per-row subclass `label` column")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=10000)
    parser.add_argument("--min-subclass-coverage", type=int, default=100)
    parser.add_argument("--group-col", help="Verified session/device/capture ID column for group-based split")
    parser.add_argument("--time-col", help="Verified numeric timestamp column for chronological split")
    parser.add_argument("--preprocess", choices=sorted(VALID_METHODS), default="robust")
    parser.add_argument("--clip-value", type=float)
    parser.add_argument("--corr-threshold", type=float)
    parser.add_argument("--drop-features", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.group_col and args.time_col:
        parser.error("Specify at most one of --group-col and --time-col")
    if not args.clean_csv.exists():
        parser.exit(2, f"Missing required input CSV: {args.clean_csv}\n"
                       "Supply the curated CIC-IoT2023 CSV with per-row subclass labels.\n")

    frame = pd.read_csv(args.clean_csv)
    frame.columns = frame.columns.str.strip()
    if "label" not in frame.columns:
        parser.exit(2, "Input CSV must contain a `label` column with original subclass names.\n")
    if args.group_col and args.group_col not in frame.columns:
        parser.exit(2, f"Requested --group-col `{args.group_col}` not found in CSV columns.\n")
    if args.time_col and args.time_col not in frame.columns:
        parser.exit(2, f"Requested --time-col `{args.time_col}` not found in CSV columns.\n")

    mapped = frame["label"].astype(str).str.strip().map(LABELS)
    valid_mask = mapped.notna().to_numpy()
    frame = frame.iloc[valid_mask].reset_index(drop=True)
    subclasses = frame["label"].astype(str).str.strip().to_numpy()
    y_all = np.array([CLASSES.index(v) for v in mapped.iloc[valid_mask]], dtype=np.int64)

    # 1. Hierarchical subclass-aware sampling
    sel_idx, hier_report = hierarchical_stratified_indices(
        y_all, subclasses, per_class=args.per_class,
        min_subclass_coverage=args.min_subclass_coverage, seed=args.seed,
    )
    frame = frame.iloc[sel_idx].reset_index(drop=True)
    y = y_all[sel_idx]

    meta_cols = {"label"}
    if args.group_col:
        meta_cols.add(args.group_col)
    if args.time_col:
        meta_cols.add(args.time_col)
    features = [c for c in frame.columns if c not in meta_cols and not c.lower().startswith("unnamed:")]

    # 2. Float32 deduplication & conflict removal BEFORE splitting
    raw_arr = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    clean_idx = deduplicate_clean_indices(raw_arr, y, dtype=np.float32)
    frame = frame.iloc[clean_idx].reset_index(drop=True)
    y = y[clean_idx]
    raw_df = frame[features]

    # 3. Splitting (Group-based, Time-based, or Stratified Random)
    if args.group_col:
        split_mode = f"group_stratified({args.group_col})"
        train, val, test = group_stratified_split(y, frame[args.group_col].to_numpy(), seed=args.seed)
    elif args.time_col:
        split_mode = f"time_based({args.time_col})"
        train, val, test = time_based_split(y, frame[args.time_col].to_numpy(dtype=np.float64), per_class=True)
    else:
        split_mode = "stratified_random"
        train, val, test = stratified_split(y, args.seed)

    # 4. Strictly Train-T1-only flexible preprocessing
    t1 = train[y[train] < 2]
    pipeline = fit_flexible_pipeline(
        raw_df, t1, method=args.preprocess, clip_value=args.clip_value,
        drop_features=args.drop_features, corr_threshold=args.corr_threshold, seed=args.seed,
    )
    x = transform_with_pipeline(raw_df, pipeline)
    rng = np.random.default_rng(args.seed)
    background = np.concatenate([
        rng.choice(train[y[train] == c], min(50, int((y[train] == c).sum())), replace=False)
        for c in (0, 1)
    ])
    audit_splits(train, val, test, background, y)
    leakage = audit_dataset_leakage(
        raw_df[pipeline["features"]].to_numpy(dtype=np.float64), x, y,
        train, val, test, background=background, fail_fast=True,
    )

    args.out.mkdir(parents=True, exist_ok=False)
    ids = np.array([f"{args.clean_csv.name}:{i}" for i in range(len(frame))], dtype=str)
    npz_path = args.out / "dataset.npz"
    np.savez_compressed(
        npz_path, x=x, y=y, ids=ids, train=train, val=val, test=test,
        background=background, raw=raw_df[pipeline["features"]].to_numpy(dtype=np.float64),
    )
    dataset_id = file_sha256(npz_path)
    pipeline["dataset_id"] = dataset_id
    joblib.dump(pipeline, args.out / "pipeline.joblib")
    save_json(args.out / "hierarchical_sampling_report.json", hier_report)
    save_json(args.out / "metadata.json", {
        "synthetic": False,
        "dataset_id": dataset_id,
        "seed": args.seed,
        "split_mode": split_mode,
        "preprocessing_method": args.preprocess,
        "features": pipeline["output_features"],
        "leakage_audit": leakage,
    })
    print(f"Prepared hierarchical/grouped dataset ({len(frame)} rows, split={split_mode}) in {args.out}")


if __name__ == "__main__":
    main()
