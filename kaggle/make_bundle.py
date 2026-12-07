"""Pack what a GPU machine needs into kaggle_upload/ (gitignored), ready to upload as two
private Kaggle datasets:

    python kaggle/make_bundle.py

  kaggle_upload/vehem-code.zip   src/*.py + tokenizer/tokenizer.json  (~2 MB; re-upload when code changes)
  tokens: upload data/tokens/train_000..009.bin + val_000.bin directly (~2 GB; upload once)

Why a zip instead of `git clone`: no need to push unfinished work or put a GitHub token in a
notebook. Why only 10 of 25 train shards: the scaling study's biggest run reads 500M tokens;
1B available means random windows rarely repeat, and 2 GB uploads in reasonable time.
"""
import glob
import os
import zipfile

OUT = "kaggle_upload"


def main():
    os.makedirs(OUT, exist_ok=True)
    files = [f for f in glob.glob("src/**/*.py", recursive=True) if "__pycache__" not in f]
    files.append("tokenizer/tokenizer.json")
    path = f"{OUT}/vehem-code.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.replace("\\", "/"))
    print(f"{path}: {len(files)} files, {os.path.getsize(path) / 1e6:.1f} MB")
    shards = sorted(glob.glob("data/tokens/train_00[0-9].bin")) + ["data/tokens/val_000.bin"]
    gb = sum(os.path.getsize(s) for s in shards) / 1e9
    print(f"token files to upload ({gb:.2f} GB):\n  " + "\n  ".join(os.path.abspath(s) for s in shards))


if __name__ == "__main__":
    main()
