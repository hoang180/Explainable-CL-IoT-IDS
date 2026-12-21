"""Memory-bounded deterministic bottom-k sample of numerical original CSVs.

Hashes raw record text, not floating-point vectors. Numeric deduplication and
conflict auditing are still required by src.data before splitting.
"""
import argparse
from collections import Counter
import csv
import hashlib
import heapq
import io
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol import CLASSES, LABELS, folder_label, file_sha256


def sample(raw, out, per_class=20000, seed=2026):
    raw, out = Path(raw), Path(out)
    paths = sorted(raw.rglob("*.csv"))
    if not paths or per_class < 20:
        raise ValueError("Need CSV input and per-class >=20")
    out.mkdir(parents=True, exist_ok=False)
    pools = {c: [] for c in CLASSES}
    keys = {c: set() for c in CLASSES}
    totals, sources, malformed = Counter(), [], []
    schema = None
    seed_key = str(seed).encode("ascii")
    started = time.perf_counter()
    for number, path in enumerate(paths, 1):
        original_label = folder_label(path.parent.name)
        group = LABELS[original_label]
        if group is None:
            continue
        pool, selected = pools[group], keys[group]
        rows = 0
        with path.open("rb") as stream:
            header = next(stream).decode("utf-8-sig").strip()
            columns = next(csv.reader([header]))
            if schema is None:
                schema = columns
            if columns != schema:
                raise ValueError(f"Different feature schema: {path}")
            for line in stream:
                line = line.rstrip(b"\r\n")
                if not line:
                    continue
                rows += 1
                # This fast path is explicit for the supplied unquoted numeric CSVs.
                if b'"' in line or line.count(b',') != len(schema)-1:
                    malformed.append({"path": str(path.relative_to(raw)), "source_row_zero_based": rows-1,
                                      "reason": "Unexpected field count or quotes in numeric CSV record"})
                    continue
                digest = hashlib.blake2b(line, key=seed_key, digest_size=16).digest()
                priority = int.from_bytes(digest, "big")
                if digest in selected or (len(pool) == per_class and priority >= -pool[0][0]):
                    continue
                item = (-priority, digest, line, str(path.relative_to(raw)), rows-1, original_label)
                if len(pool) < per_class:
                    heapq.heappush(pool, item)
                else:
                    removed = heapq.heapreplace(pool, item)
                    selected.remove(removed[1])
                selected.add(digest)
        totals[group] += rows
        sources.append({"path": str(path.relative_to(raw)), "label": original_label, "class": group, "rows": rows})
        if number % 20 == 0 or number == len(paths):
            print(f"Sampled {number}/{len(paths)} files; scanned {sum(totals.values()):,} rows", flush=True)
    if any(len(pool) < 20 for pool in pools.values()):
        raise ValueError("Not enough samples in every class")
    records = []
    with (out/"sample.csv").open("w", encoding="utf-8", newline="") as stream, (out/"provenance.csv").open("w", encoding="utf-8", newline="") as provenance:
        writer = csv.writer(stream)
        manifest_writer = csv.writer(provenance)
        writer.writerow(schema+["label"])
        manifest_writer.writerow(["sample_row", "source_file", "source_row_zero_based", "original_label", "class"])
        index = 0
        for group in CLASSES:
            for _, _, line, path, row, label in sorted(pools[group], key=lambda item: -item[0]):
                values = next(csv.reader([line.decode("utf-8")]))
                for value in values:
                    if value.strip():
                        float(value)  # ensure sampled features really are numeric
                writer.writerow(values+[label])
                manifest_writer.writerow([index, path, row, label, group])
                index += 1
    # Keep provenance outside the input CSV directory to avoid treating it as features.
    provenance_path = out.parent/(out.name+"_provenance.csv")
    if provenance_path.exists():
        raise ValueError("Provenance output already exists")
    (out/"provenance.csv").rename(provenance_path)
    metadata = {"synthetic": False, "seed": seed, "features": schema,
                "raw_counts": dict(totals), "candidate_counts": {c:len(pool) for c,pool in pools.items()},
                "sources": sources, "sample_sha256": file_sha256(out/"sample.csv"),
                "malformed_rows_excluded": malformed,
                "provenance": str(provenance_path.resolve()), "seconds": time.perf_counter()-started,
                "method": "Deterministic keyed BLAKE2b bottom-k per class over unique raw CSV record text, independent of source order. Original subtype labels retained. This is a candidate pool; numeric deduplication/conflict handling and splitting happen later in src.data."}
    (out/"sampling.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Candidate pool ready: {out}, {sum(map(len,pools.values())):,} records", flush=True)
    return metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=20000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    sample(args.raw, args.out, args.per_class, args.seed)


if __name__ == "__main__":
    main()
