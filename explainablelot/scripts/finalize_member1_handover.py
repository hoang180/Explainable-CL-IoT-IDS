"""Build and strictly verify Member 1's official final v2 dataset handover bundle.

Creates 3 official configurations x 2 splits (dev split 2026, confirmation split 2029):
  1. v2_clean_standard   (39 features, StandardScaler fit on Train-T1)
  2. v2_robust           (39 features, RobustScaler fit on Train-T1)
  3. v2_no_number_corr95 (29 features, drop Number + T1 correlation pruning >0.95 + StandardScaler)

Excludes PCA95 because post-projection float32 vectors exhibit 6 cross-split overlaps.
Never overwrites v1 or earlier Member 1 artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import save_json, stratified_split
from src.leakage import audit_dataset_leakage, deduplicate_clean_indices
from src.preprocessing import fit_flexible_pipeline, transform_with_pipeline
from src.protocol import CLASSES, LABELS, TASKS, audit_splits, file_sha256

OFFICIAL_CONFIGS = [
    {"name": "v2_clean_standard", "method": "standard"},
    {"name": "v2_robust", "method": "robust"},
    {"name": "v2_no_number_corr95", "method": "standard", "drop_features": ["Number"], "corr_threshold": 0.95},
]
SPLITS = [
    ("dev", 2026),
    ("confirm", 2029),
]


def _sha256_str_list(items):
    h = hashlib.sha256()
    for s in items:
        h.update(str(s).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_official_bundle(source_dir, out_root):
    source_dir, out_root = Path(source_dir), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    src_meta = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    src_npz = source_dir / "dataset.npz"
    src_dataset_id = file_sha256(src_npz)
    if src_dataset_id != src_meta["dataset_id"]:
        raise ValueError("Source dataset checksum mismatch")
    features = list(src_meta["features"])
    with np.load(src_npz, allow_pickle=False) as loaded:
        raw_orig = loaded["raw"]
        y_orig = loaded["y"]
        ids_orig = loaded["ids"]

    # Step 1: Global float32 deduplication & conflict removal ONCE before any split
    clean_idx = deduplicate_clean_indices(raw_orig, y_orig, dtype=np.float32)
    removed_idx = np.setdiff1d(np.arange(len(y_orig)), clean_idx)
    raw_clean = raw_orig[clean_idx]
    y_clean = y_orig[clean_idx]
    ids_clean = ids_orig[clean_idx]
    sample_ids_sha256 = _sha256_str_list(ids_clean.tolist())
    raw_df = pd.DataFrame(raw_clean, columns=features)

    split_records = {}
    registry = []

    for split_role, split_seed in SPLITS:
        train, val, test = stratified_split(y_clean, split_seed)
        t1 = train[y_clean[train] < 2]
        rng = np.random.default_rng(split_seed)
        background = np.concatenate([
            rng.choice(train[y_clean[train] == c], min(50, int((y_clean[train] == c).sum())), replace=False)
            for c in (0, 1)
        ])
        audit_splits(train, val, test, background, y_clean)
        split_records[split_seed] = {
            "role": split_role, "train": train, "val": val, "test": test, "background": background,
            "train_ids": set(ids_clean[train].tolist()),
            "val_ids": set(ids_clean[val].tolist()),
            "test_ids": set(ids_clean[test].tolist()),
        }

        split_manifest_df = pd.DataFrame({
            "row_index": np.arange(len(y_clean), dtype=np.int64),
            "sample_id": ids_clean,
            "class_id": y_clean,
            "class_name": [CLASSES[int(c)] for c in y_clean],
            "split": np.select(
                [np.isin(np.arange(len(y_clean)), train), np.isin(np.arange(len(y_clean)), val)],
                ["train", "val"], default="test",
            ),
        })

        for spec in OFFICIAL_CONFIGS:
            ds_name = f"{spec['name']}_s{split_seed}"
            ds_dir = out_root / ds_name
            ds_dir.mkdir(parents=True, exist_ok=False)

            pipeline = fit_flexible_pipeline(
                raw_df, t1,
                method=spec["method"],
                drop_features=spec.get("drop_features"),
                corr_threshold=spec.get("corr_threshold"),
                seed=split_seed,
            )
            x = transform_with_pipeline(raw_df, pipeline)

            # Strict fail-fast leakage audit across raw float64, raw float32, AND transformed float32
            leakage = audit_dataset_leakage(
                raw_clean, x, y_clean, train, val, test, background=background, fail_fast=True
            )

            # Verify round-trip transform exactness
            x_check = transform_with_pipeline(raw_df[pipeline["features"]], pipeline)
            np.testing.assert_allclose(x, x_check, atol=1e-6)

            npz_path = ds_dir / "dataset.npz"
            np.savez_compressed(
                npz_path,
                x=x, y=y_clean, ids=ids_clean,
                train=train, val=val, test=test, background=background,
                raw=raw_df[pipeline["features"]].to_numpy(dtype=np.float64),
            )
            dataset_id = file_sha256(npz_path)
            pipeline["dataset_id"] = dataset_id
            joblib.dump(pipeline, ds_dir / "pipeline.joblib")

            split_manifest_df.to_csv(ds_dir / "split_manifest.csv", index=False)
            save_json(ds_dir / "label_mapping.json", LABELS)
            save_json(ds_dir / "leakage_audit.json", leakage)

            provenance = {
                "source_dataset_id": src_dataset_id,
                "source_dataset_path": str(source_dir.resolve()),
                "original_rows": int(len(y_orig)),
                "clean_rows": int(len(y_clean)),
                "float32_duplicates_removed": int(len(removed_idx)),
                "removed_sample_ids": ids_orig[removed_idx].tolist(),
                "removed_classes": [CLASSES[int(y_orig[i])] for i in removed_idx],
                "upstream_raw_label_counts_summary": src_meta.get("raw_label_counts", {}),
                "provenance_limitations": (
                    "Repository does not contain the 299 raw CIC-IoT2023 CSVs, per-row subclass clean.csv, "
                    "provenance.csv, or session/device/timestamp columns. Hierarchical sampling and group/time "
                    "splitting are implemented and unit-tested in src/sampling.py and scripts/run_hierarchical_and_group_split.py "
                    "but blocked from real-data execution until raw metadata is supplied. "
                    "No session or device independence is claimed."
                ),
            }
            save_json(ds_dir / "data_provenance.json", provenance)

            metadata = {
                "dataset_id": dataset_id,
                "dataset_version": "v2.0_official_handover",
                "config_name": spec["name"],
                "split_role": split_role,
                "split_seed": split_seed,
                "synthetic": False,
                "source_dataset_id": src_dataset_id,
                "n_samples": int(len(y_clean)),
                "sample_ids_sha256": sample_ids_sha256,
                "sample_ids_manifest": "split_manifest.csv",
                "split_counts": {
                    "train": np.bincount(y_clean[train], minlength=5).tolist(),
                    "val": np.bincount(y_clean[val], minlength=5).tolist(),
                    "test": np.bincount(y_clean[test], minlength=5).tolist(),
                },
                "class_names": CLASSES,
                "class_mapping": {str(i): c for i, c in enumerate(CLASSES)},
                "compatible_task_orders": {
                    "A_default": TASKS,
                    "B_mirai_first": [[0, 1], [4], [2], [3]],
                    "C_dos_in_t1": [[0, 2], [1], [4], [3]],
                    "D_ddos_in_t1": [[0, 3], [4], [1], [2]],
                },
                "input_features": features,
                "features": pipeline["output_features"],
                "output_features": pipeline["output_features"],
                "output_dim": int(pipeline["output_dim"]),
                "preprocessing_configuration": {
                    "method": pipeline["method"],
                    "fit_scope": "train_T1_only",
                    "dropped_explicit": pipeline["dropped_explicit"],
                    "dropped_high_corr_t1": pipeline["dropped_high_corr_t1"],
                    "corr_threshold": pipeline["corr_threshold"],
                },
                "background_ids": ids_clean[background].tolist(),
                "leakage_audit_passed": bool(leakage["passed"]),
                "leakage_audit": leakage,
                "excluded_configs_note": "PCA95 excluded from official handover due to 6 post-projection float32 cross-split overlaps.",
            }
            save_json(ds_dir / "metadata.json", metadata)

            registry.append({
                "dataset_name": ds_name,
                "split_role": split_role,
                "split_seed": split_seed,
                "output_dim": int(pipeline["output_dim"]),
                "n_samples": int(len(y_clean)),
                "dataset_id": dataset_id,
                "leakage_passed": bool(leakage["passed"]),
                "path": str(ds_dir.resolve()),
            })

    # Step 2: Cross-split sample ID overlap audit between 2026 (dev) and 2029 (confirm)
    s26, s29 = split_records[2026], split_records[2029]
    overlap_report = {
        "note": "Split 2026 (development) and Split 2029 (confirmation) are stratified resamples of the SAME 49,997-row CIC-IoT2023 pool and are NOT statistically independent datasets.",
        "total_clean_pool": int(len(y_clean)),
        "dev2026_train_vs_confirm2029_train": int(len(s26["train_ids"] & s29["train_ids"])),
        "dev2026_train_vs_confirm2029_val": int(len(s26["train_ids"] & s29["val_ids"])),
        "dev2026_train_vs_confirm2029_test": int(len(s26["train_ids"] & s29["test_ids"])),
        "dev2026_val_vs_confirm2029_test": int(len(s26["val_ids"] & s29["test_ids"])),
        "dev2026_test_vs_confirm2029_test": int(len(s26["test_ids"] & s29["test_ids"])),
        "dev2026_test_size": int(len(s26["test_ids"])),
        "confirm2029_test_size": int(len(s29["test_ids"])),
    }
    save_json(out_root / "split_2026_vs_2029_overlap.json", overlap_report)
    save_json(out_root / "handover_registry.json", {
        "generated_seconds": round(time.perf_counter() - t0, 2),
        "datasets": registry,
        "split_overlap": overlap_report,
    })
    print(f"Built & verified {len(registry)} official Member 1 datasets in {out_root} ({time.perf_counter()-t0:.2f}s)")
    return registry, overlap_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/real_20261114_170843_824653/processed"))
    p.add_argument("--out", type=Path, default=Path("artifacts/member1_handover_v2_final"))
    args = p.parse_args()
    build_official_bundle(args.source, args.out)


if __name__ == "__main__":
    main()
