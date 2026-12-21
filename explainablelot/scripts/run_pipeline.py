"""Run from any working directory; all child commands fail fast."""
import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print("Running: " + " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "real"])
    parser.add_argument("--raw", help="Directory containing real CIC-IoT2023 CSVs")
    parser.add_argument("--per-class", type=int, default=10000)
    parser.add_argument("--config", help="Override training config")
    parser.add_argument("--labels-from-folders", action="store_true")
    args = parser.parse_args()
    if args.mode == "real" and not args.raw:
        parser.error("--raw is required for real data")
    missing = [name for name in ["numpy", "pandas", "sklearn", "torch", "shap", "joblib", "matplotlib"] if importlib.util.find_spec(name) is None]
    if missing:
        parser.exit(2, f"Missing dependencies: {', '.join(missing)}. Run: .\\run.ps1 Setup\n")
    run("-m", "unittest", "discover", "-s", "tests", "-v")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = ROOT / "artifacts" / f"{args.mode}_{stamp}"
    root.mkdir(parents=True)
    processed, runs = root / "processed", root / "runs"
    if args.mode == "smoke":
        raw = root / "synthetic_raw"
        run("-m", "src.data", "synthetic", "--out", raw)
        config = args.config or ROOT / "configs/smoke.json"
        count = 300
    else:
        raw = Path(args.raw).resolve()
        config = args.config or ROOT / "configs/default.json"
        count = args.per_class
    prepare_args = ["--labels-from-folders"] if args.labels_from_folders else []
    run("-m", "src.data", "prepare", "--raw", raw, "--out", processed, "--per-class", count, *prepare_args)
    run("-m", "src.train", "--data", processed, "--out", runs, "--config", config)
    run("-m", "src.report", "--runs", runs)
    # Explain both continual methods at final checkpoint, same data subset/background.
    checkpoints = sorted(runs.glob("er_*/T4.pt"))
    for checkpoint in [checkpoints[0], sorted(runs.glob("finetune_*/T4.pt"))[0]]:
        run("-m", "src.explain", "--data", processed, "--checkpoint", checkpoint,
            "--out", root / f"explain_{checkpoint.parent.name}", "--samples", 20,
            "--nsamples", 50 if args.mode == "smoke" else 200)
    if args.mode == "real":
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
        checkpoint_dir = runs/f"er_b{cfg['buffers'][len(cfg['buffers'])//2]}_s{cfg['seeds'][0]}"
        run("-m", "src.explain", "--data", processed, "--checkpoint", checkpoint_dir/"T1.pt",
            "--out", root/"explain_compare_T1", "--target", "Benign", "--samples", 20)
        run("-m", "src.explain", "--data", processed, "--checkpoint", checkpoint_dir/"T4.pt",
            "--out", root/"explain_compare_T4", "--target", "Benign", "--ids", root/"explain_compare_T1/sample_ids.json")
        run("scripts/compare_explanations.py", "--root", root)
    run("scripts/build_documents.py", "--runs", runs, "--processed", processed, "--out", root / "deliverables")
    run("scripts/validate_run.py", "--root", root)
    (ROOT/"artifacts"/f"latest_{args.mode}.json").write_text(json.dumps({
        "root": str(root), "processed": str(processed), "runs": str(runs),
        "deliverables": str(root/"deliverables"), "mode": args.mode,
        "status": "complete"}, indent=2), encoding="utf-8")
    print(f"Completed. Artifacts: {root}")


if __name__ == "__main__":
    main()
