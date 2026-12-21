import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    before, after = root/"explain_compare_T1", root/"explain_compare_T4"
    meta = [json.loads((folder/"explanation_metadata.json").read_text(encoding="utf-8")) for folder in [before, after]]
    ids = [json.loads((folder/"sample_ids.json").read_text(encoding="utf-8")) for folder in [before, after]]
    assert ids[0] == ids[1]
    assert meta[0]["background_ids"] == meta[1]["background_ids"]
    assert meta[0]["target"] == meta[1]["target"] == "Benign"
    assert meta[0]["nsamples"] == meta[1]["nsamples"]
    with np.load(before/"shap_values.npz") as a, np.load(after/"shap_values.npz") as b:
        np.testing.assert_array_equal(a["x"], b["x"])
        values = [np.abs(a["values"][:, :, 0]).mean(0), np.abs(b["values"][:, :, 0]).mean(0)]
    metadata = json.loads((root/"processed/metadata.json").read_text(encoding="utf-8"))
    order = np.argsort(np.maximum(*values))[-10:]
    fig, ax = plt.subplots(figsize=(10, 6))
    position = np.arange(len(order))
    for i, label in enumerate(["After T1", "After T4"]):
        ax.barh(position+(i-.5)*.35, values[i][order], height=.35, label=label)
    ax.set_yticks(position, [metadata["features"][j] for j in order])
    ax.set_title("Same 20 old-class samples, output Benign, fixed train-T1 background")
    ax.set_xlabel("Mean absolute expected-gradients contribution to probability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/"runs/report/shap_same_samples_T1_T4.png", dpi=160)
    plt.close(fig)
    print("Verified identical sample IDs, transformed inputs, target, background and nsamples; saved comparison figure")


if __name__ == "__main__":
    main()
