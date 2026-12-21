"""Hierarchical subclass-aware sampling and group/time-based splitting."""
from collections import defaultdict
import numpy as np


def hierarchical_stratified_indices(classes, subclasses, per_class, min_subclass_coverage=100, seed=2026):
    """Select up to `per_class` rows per major class while guaranteeing minimum subclass coverage.

    Does NOT force all subclasses to have equal counts:
      1. First allocates `min(min_subclass_coverage, available)` to each subclass in the class.
      2. Distributes remaining class budget proportionally to remaining available subclass counts.
    """
    classes = np.asarray(classes)
    subclasses = np.asarray(subclasses)
    if len(classes) != len(subclasses):
        raise ValueError("classes and subclasses must have identical length")
    if per_class < 1:
        raise ValueError("per_class must be positive")
    rng = np.random.default_rng(seed)
    selected = []
    report = {}

    for cls in np.unique(classes):
        cls_mask = classes == cls
        cls_indices = np.flatnonzero(cls_mask)
        sub_pools = {}
        for sub in sorted(np.unique(subclasses[cls_mask])):
            sub_pools[sub] = rng.permutation(cls_indices[subclasses[cls_indices] == sub])

        total_avail = sum(len(p) for p in sub_pools.values())
        target = min(per_class, total_avail)

        # Stage 1: minimum coverage floor per subclass (scaled down only if sum of floors > target)
        floors = {sub: min(min_subclass_coverage, len(pool)) for sub, pool in sub_pools.items()}
        floor_sum = sum(floors.values())
        if floor_sum > target:
            # Equal-share fallback when target < sum of requested floors
            subs = sorted(sub_pools.keys())
            base = target // len(subs)
            rem = target % len(subs)
            alloc = {}
            for idx, sub in enumerate(subs):
                alloc[sub] = min(len(sub_pools[sub]), base + int(idx < rem))
        else:
            alloc = dict(floors)

        # Stage 2: distribute remaining quota proportionally to remaining available samples
        remaining_budget = target - sum(alloc.values())
        while remaining_budget > 0:
            leftovers = {sub: len(pool) - alloc[sub] for sub, pool in sub_pools.items() if len(pool) > alloc[sub]}
            if not leftovers:
                break
            total_left = sum(leftovers.values())
            exact = {sub: remaining_budget * (cnt / total_left) for sub, cnt in leftovers.items()}
            added = 0
            for sub, val in exact.items():
                take = min(leftovers[sub], int(np.floor(val)))
                alloc[sub] += take
                added += take
            remaining_budget -= added
            if remaining_budget > 0:
                order = sorted(
                    [s for s in leftovers if len(sub_pools[s]) > alloc[s]],
                    key=lambda s: (-(exact[s] - np.floor(exact[s])), s),
                )
                for sub in order:
                    if remaining_budget == 0:
                        break
                    if len(sub_pools[sub]) > alloc[sub]:
                        alloc[sub] += 1
                        remaining_budget -= 1

        cls_report = {}
        for sub, count in sorted(alloc.items()):
            selected.extend(sub_pools[sub][:count].tolist())
            cls_report[str(sub)] = {"available": int(len(sub_pools[sub])), "selected": int(count)}
        report[str(cls)] = cls_report

    return np.sort(np.asarray(selected, dtype=np.int64)), report


def group_stratified_split(labels, groups, train_ratio=0.70, val_ratio=0.15, seed=2026):
    """Split indices into train/val/test such that NO group crosses splits.

    `groups` must be verified session/device/capture IDs (never blindly assume CSV filename = session).
    """
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have identical length")
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("Invalid split ratios")
    ratios = np.array([train_ratio, val_ratio, 1.0 - train_ratio - val_ratio], dtype=np.float64)
    rng = np.random.default_rng(seed)

    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("Need at least 3 distinct groups for train/val/test group split")

    n_classes = int(labels.max()) + 1
    group_indices = defaultdict(list)
    for i, g in enumerate(groups):
        group_indices[g].append(i)

    # Sort groups by descending size (with seeded tie-breaking) for balanced greedy packing
    perm_keys = {g: float(rng.random()) for g in unique_groups}
    ordered_groups = sorted(unique_groups, key=lambda g: (-len(group_indices[g]), perm_keys[g]))

    total_per_class = np.bincount(labels, minlength=n_classes).astype(np.float64)
    desired = np.outer(ratios, total_per_class)  # shape (3, n_classes)
    assigned_counts = np.zeros((3, n_classes), dtype=np.float64)
    split_indices = [[], [], []]
    split_groups = [set(), set(), set()]

    for g in ordered_groups:
        idxs = group_indices[g]
        g_counts = np.bincount(labels[idxs], minlength=n_classes).astype(np.float64)
        # Pick split minimizing L2 relative deviation from desired class counts
        best_s, best_cost = 0, float("inf")
        for s in range(3):
            after = assigned_counts[s] + g_counts
            denom = np.maximum(desired[s], 1.0)
            cost = float(np.sum(((after - desired[s]) / denom) ** 2))
            if cost < best_cost:
                best_cost, best_s = cost, s
        split_indices[best_s].extend(idxs)
        split_groups[best_s].add(g)
        assigned_counts[best_s] += g_counts

    # Fail-fast group isolation assertion
    for i in range(3):
        for j in range(i + 1, 3):
            if split_groups[i] & split_groups[j]:
                raise AssertionError("Group leakage detected across splits")

    return (
        np.sort(np.asarray(split_indices[0], dtype=np.int64)),
        np.sort(np.asarray(split_indices[1], dtype=np.int64)),
        np.sort(np.asarray(split_indices[2], dtype=np.int64)),
    )


def time_based_split(labels, timestamps, train_ratio=0.70, val_ratio=0.15, per_class=True):
    """Chronological split into train (oldest) / val (middle) / test (newest)."""
    labels = np.asarray(labels, dtype=np.int64)
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(labels) != len(ts):
        raise ValueError("labels and timestamps must have identical length")
    if not np.isfinite(ts).all():
        raise ValueError("Timestamps must be finite")
    train, val, test = [], [], []
    if per_class:
        for c in np.unique(labels):
            idx = np.flatnonzero(labels == c)
            ordered = idx[np.argsort(ts[idx], kind="mergesort")]
            n = len(ordered)
            n_tr = max(1, int(round(n * train_ratio)))
            n_va = max(1, int(round(n * val_ratio)))
            train.extend(ordered[:n_tr].tolist())
            val.extend(ordered[n_tr:n_tr + n_va].tolist())
            test.extend(ordered[n_tr + n_va:].tolist())
    else:
        ordered = np.argsort(ts, kind="mergesort")
        n = len(ordered)
        n_tr = max(1, int(round(n * train_ratio)))
        n_va = max(1, int(round(n * val_ratio)))
        train = ordered[:n_tr].tolist()
        val = ordered[n_tr:n_tr + n_va].tolist()
        test = ordered[n_tr + n_va:].tolist()
    return (
        np.asarray(train, dtype=np.int64),
        np.asarray(val, dtype=np.int64),
        np.asarray(test, dtype=np.int64),
    )
