"""Phase 9: pack the SFT code + data into kaggle_upload/vehem-sft.zip for a private Kaggle dataset `vehem-sft`.

    python -m src.sft_data              # first: builds data/sft/train.npz + val.npz
    python kaggle/make_sft_bundle.py    # -> kaggle_upload/vehem-sft.zip

The pretrained weights are NOT in this zip: the notebook takes them from the `vehem-eval` dataset
(already on Kaggle since Phase 8), so we don't upload 440 MB twice.
"""
import glob
import os
import zipfile

OUT = "kaggle_upload"


def main():
    os.makedirs(OUT, exist_ok=True)
    files = [f for f in glob.glob("src/**/*.py", recursive=True) if "__pycache__" not in f]
    files += ["tokenizer/tokenizer.json", "data/sft/train.npz", "data/sft/val.npz", "runs/phase9_sft_data.json",
              "runpod/sft.sh"]                   # the same zip works on Kaggle and RunPod
    path = f"{OUT}/vehem-sft.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.replace("\\", "/"))
    print(f"{os.path.abspath(path)}: {len(files)} files, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
