"""Comprehensive Data Leakage & Duplicate Auditing (float64, float32, post-scaling)."""
import numpy as np


def _canonical_rows(values, dtype):
    arr = np.array(values, dtype=dtype, order="C", copy=True)
    arr[arr == 0] = 0
    arr[np.isnan(arr)] = np.nan
    return arr.view(np.dtype((np.void, arr.shape[1] * arr.itemsize))).ravel()


def find_duplicate_summary(values, labels, dtype=np.float32):
    """Audit exact duplicates and label conflicts at a given floating-point precision."""
    keys = _canonical_rows(values, dtype)
    _, first_idx, inverse, counts = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    dup_groups = np.flatnonzero(counts > 1)
    same_class_extra = 0
    conflict_groups = 0
    conflict_rows = 0
    affected_classes = {}
    for g in dup_groups:
        members = np.flatnonzero(inverse == g)
        member_labels = labels[members]
        unique_lbls = np.unique(member_labels)
        if len(unique_lbls) > 1:
            conflict_groups += 1
            conflict_rows += len(members)
        else:
            same_class_extra += len(members) - 1
            c = int(unique_lbls[0])
            affected_classes[c] = affected_classes.get(c, 0) + (len(members) - 1)
    return {
        "dtype": np.dtype(dtype).name,
        "total_rows": int(len(values)),
        "unique_vectors": int(len(first_idx)),
        "duplicate_groups": int(len(dup_groups)),
        "same_class_redundant_rows": int(same_class_extra),
        "conflicting_groups": int(conflict_groups),
        "conflicting_rows": int(conflict_rows),
        "redundant_rows_by_class": affected_classes,
    }


def cross_split_overlap(values, train, val, test, dtype=np.float32):
    """Count identical feature vectors crossing train/val/test boundaries."""
    keys = _canonical_rows(values, dtype)
    pairs = {}
    for left_name, left_idx, right_name, right_idx in [
        ("train_val", train, "val", val),
        ("train_test", train, "test", test),
        ("val_test", val, "test", test),
    ]:
        # Note: left_name is the pair key
        common = np.intersect1d(keys[left_idx], keys[right_idx])
        pairs[left_name] = int(common.size)
    return {"dtype": np.dtype(dtype).name, **pairs, "total_cross_split": int(sum(pairs.values()))}


def deduplicate_clean_indices(raw, labels, dtype=np.float32):
    """Return sorted indices keeping one copy per unique vector and dropping all label conflicts."""
    keys = _canonical_rows(raw, dtype)
    _, first, group = np.unique(keys, return_index=True, return_inverse=True)
    conflicts = np.unique(group[labels != labels[first[group]]])
    keep_groups = ~np.isin(np.arange(len(first)), conflicts)
    return np.sort(first[keep_groups])


def audit_dataset_leakage(raw, x_transformed, y, train, val, test, background=None, fail_fast=False):
    """Run full multi-stage leakage audit (raw float64, raw float32, post-preprocessing float32)."""
    report = {
        "index_partition": {
            "train_val_index_overlap": int(len(set(train.tolist()) & set(val.tolist()))),
            "train_test_index_overlap": int(len(set(train.tolist()) & set(test.tolist()))),
            "val_test_index_overlap": int(len(set(val.tolist()) & set(test.tolist()))),
        },
        "raw_float64_duplicates": find_duplicate_summary(raw, y, dtype=np.float64),
        "raw_float32_duplicates": find_duplicate_summary(raw, y, dtype=np.float32),
        "transformed_float32_duplicates": find_duplicate_summary(x_transformed, y, dtype=np.float32),
        "raw_float64_cross_split": cross_split_overlap(raw, train, val, test, dtype=np.float64),
        "raw_float32_cross_split": cross_split_overlap(raw, train, val, test, dtype=np.float32),
        "transformed_float32_cross_split": cross_split_overlap(x_transformed, train, val, test, dtype=np.float32),
    }
    if background is not None:
        bg_set = set(map(int, background))
        report["background_audit"] = {
            "in_train_only": bool(bg_set.issubset(set(map(int, train)))),
            "t1_classes_only": bool({int(y[i]) for i in bg_set}.issubset({0, 1})),
        }

    violations = []
    if sum(report["index_partition"].values()) > 0:
        violations.append("Index overlap across train/val/test")
    if report["raw_float64_duplicates"]["conflicting_groups"] > 0:
        violations.append("Label conflicts in raw float64")
    if report["raw_float32_duplicates"]["conflicting_groups"] > 0:
        violations.append("Label conflicts in raw float32")
    if report["transformed_float32_duplicates"]["conflicting_groups"] > 0:
        violations.append("Label conflicts after preprocessing (float32)")
    if report["raw_float32_cross_split"]["total_cross_split"] > 0:
        violations.append(
            f"Raw float32 cross-split overlap: {report['raw_float32_cross_split']}"
        )
    if report["transformed_float32_cross_split"]["total_cross_split"] > 0:
        violations.append(
            f"Post-preprocessing float32 cross-split overlap: {report['transformed_float32_cross_split']}"
        )
    if background is not None and not (
        report["background_audit"]["in_train_only"] and report["background_audit"]["t1_classes_only"]
    ):
        violations.append("SHAP background violates Train-T1-only constraint")

    report["violations"] = violations
    report["passed"] = len(violations) == 0
    if fail_fast and violations:
        raise ValueError("Data leakage audit failed: " + "; ".join(violations))
    return report
