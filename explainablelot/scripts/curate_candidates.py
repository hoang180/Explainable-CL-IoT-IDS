"""Audit numeric duplicates/conflicting labels before any train/test split."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol import CLASSES, LABELS, file_sha256


def curate(source, out, per_class=10000, seed=2026):
    source, out = Path(source), Path(out)
    if per_class < 20:
        raise ValueError("per-class must be >=20")
    out.mkdir(parents=True, exist_ok=False)
    unique, conflicts, duplicate_counts, conflict_rows = {}, set(), Counter(), []
    total = 0
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        features = [name for name in reader.fieldnames if name != "label"]
        if not features or "label" not in reader.fieldnames:
            raise ValueError("Candidate CSV must contain numeric features and label")
        for index, row in enumerate(reader):
            total += 1
            label = row["label"]
            if label not in LABELS or LABELS[label] is None:
                raise ValueError(f"Unexpected candidate label: {label}")
            group = LABELS[label]
            values = []
            for name in features:
                value = float(row[name]) if row[name].strip() else float("nan")
                values.append(0. if value == 0 else float("nan") if not math.isfinite(value) else value)
            packed = struct.pack("<"+"d"*len(values), *values)
            digest = hashlib.sha256(packed).digest()
            if digest in conflicts:
                conflict_rows.append(index)
                continue
            if digest in unique:
                previous = unique[digest]
                if previous[0] != group:
                    conflicts.add(digest)
                    conflict_rows.extend([previous[3], index])
                    del unique[digest]
                else:
                    duplicate_counts[group] += 1
                continue
            unique[digest] = (group, label, values, index)
    groups = {name: [] for name in CLASSES}
    for digest, record in unique.items():
        priority = hashlib.blake2b(digest, key=str(seed).encode(), digest_size=16).digest()
        groups[record[0]].append((priority, record))
    if any(len(rows) < 20 for rows in groups.values()):
        raise ValueError("Not enough clean samples in every class")
    counts = {}
    provenance_path = out.parent/(out.name+"_provenance.csv")
    if provenance_path.exists():
        raise ValueError("Existing provenance output")
    with (out/"clean.csv").open("w", encoding="utf-8", newline="") as stream, provenance_path.open("w", encoding="utf-8", newline="") as prov:
        writer, provenance = csv.writer(stream), csv.writer(prov)
        writer.writerow(features+["label"])
        provenance.writerow(["clean_row", "candidate_row", "label", "class"])
        output_index = 0
        for group in CLASSES:
            rows = sorted(groups[group], key=lambda item:item[0])[:per_class]
            counts[group] = len(rows)
            for _, (_, label, values, index) in rows:
                writer.writerow(["" if math.isnan(value) else repr(value) for value in values]+[label])
                provenance.writerow([output_index, index, label, group])
                output_index += 1
    metadata = {"source": str(source.resolve()), "source_sha256": file_sha256(source), "input_candidates": total,
                "same_class_duplicate_counts": dict(duplicate_counts), "conflicting_vectors": len(conflicts),
                "conflict_row_indices": sorted(set(conflict_rows)),
                "available_clean_counts": {name:len(rows) for name,rows in groups.items()}, "selected_counts": counts,
                "seed": seed, "features": features, "clean_sha256": file_sha256(out/"clean.csv"),
                "scope": "Deduplication/conflict audit over sampled candidate pool, not a full-source uniqueness audit. All vectors with conflicting class labels in this pool are excluded before splitting. NaN/inf normalized to missing, signed zero canonicalized. Provenance joins clean_row -> candidate_row -> original source_file/source_row."}
    (out/"curation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected_counts": counts, "conflicting_vectors": len(conflicts),
                      "same_class_duplicate_counts": dict(duplicate_counts)}, indent=2), flush=True)
    return metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    curate(args.source, args.out, args.per_class, args.seed)


if __name__ == "__main__":
    main()
