import importlib
import json
from pathlib import Path
import sys

packages = ["numpy", "pandas", "sklearn", "torch", "shap", "matplotlib", "joblib"]
status = {}
for package in packages:
    try:
        module = importlib.import_module(package)
        status[package] = {"ok": True, "version": getattr(module, "__version__", "unknown")}
    except Exception as error:
        status[package] = {"ok": False, "error": str(error)}
print(json.dumps({"python": sys.version, "packages": status}, indent=2))
raw = Path(__file__).resolve().parents[1] / "data/raw"
print(f"CSV files under data/raw: {len(list(raw.rglob('*.csv'))) if raw.exists() else 0}")
sys.exit(0 if all(item["ok"] for item in status.values()) else 2)
