"""Tables and plots derived from logged held-out evaluations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

from .data import CLASSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    args = p.parse_args()
    root = Path(args.runs)
    df = pd.read_csv(root / "metrics.csv")
    out = root / "report"
    out.mkdir(exist_ok=True)
    metrics = ["macro_f1", "benign_false_alarm_rate", *[f"recall_{c}" for c in CLASSES], "train_seconds", "inference_ms_per_sample"]
    # One seed has undefined std: keep blank rather than imply zero variance.
    df.groupby(["method", "buffer", "task"])[metrics].agg(["mean", "std", "count"]).to_csv(out / "summary_mean_std.csv")
    df[df.task == 4].groupby(["method", "buffer"])[metrics].agg(["mean", "std", "count"]).to_csv(out / "final_comparison.csv")
    costs = df.groupby(["method", "buffer", "seed"])[["train_seconds", "updates", "samples_processed", "epochs_run"]].sum()
    costs.to_csv(out / "total_training_cost_by_run.csv")
    costs.groupby(["method", "buffer"]).agg(["mean", "std", "count"]).to_csv(out / "total_training_cost_mean_std.csv")
    synthetic = bool(df.synthetic.any())
    prefix = "SYNTHETIC PIPELINE CHECK — " if synthetic else ""
    for metric in ["macro_f1", "recall_Benign", "benign_false_alarm_rate"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for (method, buffer), group in df[df.method != "joint"].groupby(["method", "buffer"]):
            agg = group.groupby("task")[metric].agg(["mean", "std"])
            ax.errorbar(agg.index, agg["mean"], yerr=agg["std"].fillna(0), marker="o", label=f"{method} b={buffer}")
        ax.set(title=prefix+metric, xlabel="Task", ylabel=metric, xticks=[1, 2, 3, 4], ylim=(-.03, 1.03))
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{metric}_by_task.png", dpi=160)
        plt.close(fig)
    for (method, buffer), group in df[df.method != "joint"].groupby(["method", "buffer"]):
        table = group.groupby("task")[[f"recall_{c}" for c in CLASSES]].mean()
        fig, ax = plt.subplots(figsize=(8, 5))
        heat = ax.imshow(np.ma.masked_invalid(table.to_numpy()), vmin=0, vmax=1, cmap="YlGnBu")
        ax.set_xticks(range(5), CLASSES)
        ax.set_yticks(range(len(table)), [f"T{i}" for i in table.index])
        for i in range(len(table)):
            for j in range(5):
                if pd.notna(table.iloc[i, j]):
                    ax.text(j, i, f"{table.iloc[i,j]:.2f}", ha="center", va="center")
        ax.set_title(prefix+f"Recall: {method}, buffer={buffer}")
        fig.colorbar(heat, ax=ax)
        fig.tight_layout()
        fig.savefig(out / f"recall_heatmap_{method}_b{buffer}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    er = df[(df.method == "er") & (df.task == 4)].groupby("buffer").macro_f1.agg(["mean", "std"])
    ax.errorbar(er.index, er["mean"], yerr=er["std"].fillna(0), marker="o")
    ax.set(title=prefix+"Replay memory sensitivity", xlabel="Total buffer capacity", ylabel="Final macro-F1")
    fig.tight_layout()
    fig.savefig(out / "buffer_sensitivity.png", dpi=160)
    plt.close(fig)
    for path in root.glob("*/confusion_T4.json"):
        cm = json.loads(path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm["matrix"], cmap="Blues")
        ax.set_xticks(range(5), CLASSES, rotation=30)
        ax.set_yticks(range(5), CLASSES)
        ax.set(xlabel="Predicted", ylabel="True", title=prefix+path.parent.name)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(cm["matrix"][i][j]), ha="center", va="center")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{path.parent.name}.png", dpi=160)
        plt.close(fig)
    forgetting = []
    for path in root.glob("*/forgetting.json"):
        forgetting.append({"run": path.parent.name, **json.loads(path.read_text(encoding="utf-8"))})
    pd.DataFrame(forgetting).to_csv(out / "forgetting.csv", index=False)
    (out / "README.txt").write_text(prefix+"Results computed from metrics.csv. Mean/std/count across seeds. Blank std indicates a single seed. Training time is per task. Inference timing is batched throughput per sample, not single-request latency. SHAP timings are in explanation_metadata.json.\n", encoding="utf-8")
    print(f"Saved tables and figures: {out}")


if __name__ == "__main__":
    main()
