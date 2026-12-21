"""Extract verified in-scope CSVs; remove original only after full verification."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.protocol import LABELS, folder_label


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--delete-source", action="store_true")
    args = p.parse_args()
    source, out = Path(args.zip).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out.parent / "archive_import.json"
    if manifest_path.exists():
        raise ValueError("Import manifest already exists; inspect prior import before rerunning")
    files, excluded, groups = [], [], Counter()
    with zipfile.ZipFile(source) as archive:
        selected = []
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            parts = Path(entry.filename).parts
            if entry.filename == "CSV/README_CSV.pdf":
                target = (out / "README_CSV.pdf").resolve()
                if target.exists():
                    raise ValueError(f"Existing output: {target}")
                selected.append((entry, target, "__documentation__"))
                continue
            if not entry.filename.lower().endswith(".csv") or len(parts) != 3 or parts[0] != "CSV":
                raise ValueError(f"Unexpected archive entry: {entry.filename}")
            label = folder_label(parts[1])
            if LABELS[label] is None:
                excluded.append({"entry": entry.filename, "bytes": entry.file_size, "label": label})
            else:
                target = (out / parts[1] / parts[2]).resolve()
                if not target.is_relative_to(out) or target.exists():
                    raise ValueError(f"Unsafe or existing output: {target}")
                selected.append((entry, target, label))
                groups[LABELS[label]] += 1
        if len(groups) != 5:
            raise ValueError(f"Missing required groups: {dict(groups)}")
        total = sum(entry.file_size for entry, _, _ in selected)
        if shutil.disk_usage(out).free < total + 1024**3:
            raise ValueError("Not enough disk space for extraction plus 1 GiB reserve")
        print(f"Extracting {len(selected)} CSVs, {total/1024**3:.2f} GiB; excluding {len(excluded)} CSVs", flush=True)
        for i, (entry, target, label) in enumerate(selected, 1):
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(target.suffix + ".part")
            digest = hashlib.sha256()
            with archive.open(entry) as input_stream, part.open("xb") as output:
                for block in iter(lambda: input_stream.read(4*1024*1024), b""):
                    output.write(block)
                    digest.update(block)
            if part.stat().st_size != entry.file_size:
                raise ValueError(f"Size mismatch: {entry.filename}")
            part.rename(target)
            files.append({"entry": entry.filename, "path": str(target.relative_to(out)), "bytes": entry.file_size,
                          "sha256": digest.hexdigest(), "original_label": label,
                          "class": LABELS[label] if label in LABELS else "documentation"})
            if i % 20 == 0 or i == len(selected):
                print(f"Extracted {i}/{len(selected)}", flush=True)
    print("Verifying all extracted file hashes before source deletion...", flush=True)
    for i, record in enumerate(files, 1):
        path = out / record["path"]
        if path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]:
            raise ValueError(f"Verification failed: {path}; original archive retained")
        if i % 50 == 0:
            print(f"Verified {i}/{len(files)}", flush=True)
    manifest = {"source": str(source), "source_bytes": source.stat().st_size, "source_deleted": False,
                "groups": dict(groups), "files": files, "excluded": excluded,
                "note": "Labels are derived explicitly from original archive folders; original CSV contents unchanged. ZIP CRC checked during extraction; output SHA-256 reread and verified."}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.delete_source:
        # Only the exact explicitly supplied ZIP is deleted after complete verification.
        if source.suffix.lower() != ".zip" or source == out or source.is_relative_to(out):
            raise ValueError("Refusing source deletion: invalid source location")
        source.unlink()
        manifest["source_deleted"] = True
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {len(files)} files retained; {len(excluded)} excluded; source_deleted={manifest['source_deleted']}", flush=True)


if __name__ == "__main__":
    main()
