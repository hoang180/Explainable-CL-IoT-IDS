"""Audit raw CSV labels/schema without installing scientific packages."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol import CLASSES, LABELS, folder_label


def inspect(raw, label_column="label", labels_from_folders=False):
    paths = sorted(Path(raw).rglob("*.csv"))
    if not paths:
        raise ValueError("No CSV files found")
    labels, schemas, sources, malformed = Counter(), {}, [], []
    for path in paths:
        rows = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = [c.strip() for c in (reader.fieldnames or [])]
            if len(set(columns)) != len(columns):
                raise ValueError(f"Duplicate column names: {path}")
            original = next((c for c in (reader.fieldnames or []) if c.strip().lower() == label_column.lower()), None)
            if original is None and not labels_from_folders:
                raise ValueError(f"Missing label column: {path}")
            inferred = folder_label(path.parent.name) if original is None else None
            schemas[str(path)] = sorted(c for c in columns if c.lower() != label_column.lower())
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    malformed.append({"path": str(path), "source_row_zero_based": rows})
                    rows += 1
                    continue
                labels[row[original].strip() if original is not None else inferred] += 1
                rows += 1
        sources.append({"path": str(path.resolve()), "rows": rows, "bytes": path.stat().st_size})
    mapped = Counter()
    for name, count in labels.items():
        if name in LABELS and LABELS[name] is not None:
            mapped[LABELS[name]] += count
    return {"sources": sources, "raw_label_counts": dict(labels),
            "selected_class_counts": {c: mapped[c] for c in CLASSES},
            "excluded_labels": {k: v for k, v in labels.items() if k in LABELS and LABELS[k] is None},
            "unknown_labels": sorted(set(labels)-set(LABELS)),
            "missing_classes": [c for c in CLASSES if not mapped[c]],
            "schemas_match": len({tuple(schema) for schema in schemas.values()}) == 1,
            "feature_columns_by_file": schemas,
            "malformed_rows_excluded_from_counts": malformed,
            "note": "Raw counts before duplicate removal; this audit does not split, sample or fit preprocessing."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--label", default="label")
    p.add_argument("--labels-from-folders", action="store_true")
    p.add_argument("--out")
    args = p.parse_args()
    try:
        result = inspect(args.raw, args.label, args.labels_from_folders)
    except (OSError, ValueError) as error:
        p.exit(2, str(error)+"\n")
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sys.exit(2 if result["unknown_labels"] or result["missing_classes"] or not result["schemas_match"] else 0)


if __name__ == "__main__":
    main()
