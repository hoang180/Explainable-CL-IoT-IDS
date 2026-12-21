"""Independent integrity checks on a completed experimental run."""
import argparse
import csv
import json
from pathlib import Path
import zipfile
from xml.etree import ElementTree as ET

import numpy as np


def validate(root):
    root = Path(root)
    processed, runs = root/"processed", root/"runs"
    cfg = json.loads((runs/"config.json").read_text(encoding="utf-8"))
    with np.load(processed/"dataset.npz", allow_pickle=False) as data:
        train, val, test = map(set, [data["train"], data["val"], data["test"]])
        assert not (train & val or train & test or val & test), "Overlapping splits"
        y = data["y"].copy()
        bg = data["ids"][data["background"]].tolist()
        assert set(data["background"]).issubset(train)
        assert set(y[data["background"]]) == {0, 1}
    with (runs/"metrics.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    expected = len(cfg["seeds"])*(5+4*len(cfg["buffers"]))
    assert len(records) == expected, f"Expected {expected} evaluations, got {len(records)}"
    matrices = 0
    for record in records:
        method, capacity, seed, task = record["method"], int(record["buffer"]), int(record["seed"]), int(record["task"])
        folder = runs/f"{method}_b{capacity}_s{seed}"
        seen = 5 if method == "joint" else task+1
        matrix = np.asarray(json.loads((folder/f"confusion_T{task}.json").read_text())["matrix"])
        support = matrix.sum(1)
        expected_support = np.bincount(y[list(test)], minlength=5)[:seen]
        np.testing.assert_array_equal(support, expected_support)
        tp = matrix.diagonal()
        denom = matrix.sum(0)+support
        f1 = np.divide(2*tp, denom, out=np.zeros(seen, dtype=float), where=denom!=0).mean()
        assert abs(f1-float(record["macro_f1"])) < 1e-12
        assert abs((1-tp[0]/support[0])-float(record["benign_false_alarm_rate"])) < 1e-12
        assert (folder/f"T{task}.pt").is_file()
        if method == "er":
            with np.load(folder/f"buffer_T{task}.npz") as saved:
                buffer = saved["indices"]
            assert len(buffer) <= capacity and len(set(buffer)) == len(buffer)
            assert set(buffer).issubset(train) and max(y[buffer]) < seen
            if task > 1:
                with np.load(folder/f"buffer_T{task-1}.npz") as previous:
                    previous_indices = set(previous["indices"])
                old = set(buffer[y[buffer] < seen-1])
                assert old.issubset(previous_indices), "ER reloaded old samples outside buffer"
        matrices += 1
    for seed in cfg["seeds"]:
        t1 = [float(r["macro_f1"]) for r in records if int(r["seed"]) == seed and int(r["task"]) == 1]
        assert max(t1)-min(t1) < 1e-12, "T1 differs across identical initializations"
    explanation_count = 0
    for folder in root.glob("explain_*"):
        meta_path = folder/"explanation_metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["background_ids"] == bg, "SHAP background changed"
        with np.load(folder/"shap_values.npz") as data:
            assert np.isfinite(data["values"]).all()
            np.testing.assert_allclose(data["probabilities"].sum(1), 1, atol=1e-6)
        explanation_count += 1
    documents = 0
    for file in (root/"deliverables").glob("*.docx"):
        with zipfile.ZipFile(file) as archive:
            assert archive.testzip() is None
            for path in archive.namelist():
                if path.endswith((".xml", ".rels")):
                    ET.fromstring(archive.read(path))
            rels = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
            for rel in rels:
                assert "word/"+rel.attrib["Target"] in archive.namelist()
        documents += 1
    result = {"status": "passed", "evaluations": matrices, "explanation_sets": explanation_count,
              "valid_word_documents": documents, "checks": ["split disjointness", "fixed train-T1 background",
              "test support", "F1/FAR reconstructed from confusion matrices", "buffer membership/no old data reload",
              "identical T1 across methods", "finite SHAP", "probability sums", "Word XML and image relationships"]}
    (root/"validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    validate(p.parse_args().root)
