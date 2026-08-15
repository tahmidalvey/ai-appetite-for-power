"""
fetch_kaggle.py  --  STEP 4 turnkey (account + reCAPTCHA are manual)
-------------------------------------------------------------------
Kaggle requires a one-time manual signup (reCAPTCHA), then a credential
file at ~/.kaggle/kaggle.json. After that the CLI download is scriptable:

  # one-time, done by YOU in a browser:
  #   sign up at kaggle.com, Account -> Create API token -> ~/.kaggle/kaggle.json
  pip install kaggle
  python notebooks/fetch_kaggle.py

This attempts two public electricity datasets:
  - "nicholasjhana/electricity-prices"
  - "saurabhshahane/electricity-consumption"
and lands them in raw/ with a manifest. If the CLI/kaggle.json is absent,
it prints the exact manual commands instead.
"""
from pathlib import Path
import subprocess, shutil, json, sys

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "raw"

DATASETS = {
    "nicholasjhana/electricity-prices": "electricity_prices",
    "saurabhshahane/electricity-consumption": "electricity_consumption",
}

def kaggle_available():
    return shutil.which("kaggle") is not None and (Path.home() / ".kaggle" / "kaggle.json").exists()

def main():
    if not kaggle_available():
        print("[kaggle] Not authed. Do this once, manually, in a browser:")
        print("   1. Sign up at https://www.kaggle.com (reCAPTCHA is manual)")
        print("   2. Account -> 'Create New API Token' -> save to ~/.kaggle/kaggle.json")
        print("   3. pip install kaggle")
        print("   4. Re-run: python notebooks/fetch_kaggle.py")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    for ds, folder in DATASETS.items():
        dest = RAW / folder
        dest.mkdir(exist_ok=True)
        try:
            subprocess.run(["kaggle", "datasets", "download", "-d", ds, "-p", str(dest), "--unzip"],
                           check=True, capture_output=True, text=True)
            print(f"[kaggle] downloaded {ds} -> raw/{folder}")
        except subprocess.CalledProcessError as e:
            print(f"[kaggle] failed {ds}: {e.stderr[:200]}")
    # manifest
    (RAW / "kaggle_manifest.json").write_text(json.dumps(DATASETS, indent=2))
    print("[kaggle] manifest written; re-run cleaner fusion when ready")

if __name__ == "__main__":
    main()
