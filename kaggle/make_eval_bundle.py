"""Phase 8: pack everything the evals need into ONE zip for a private Kaggle dataset `vehem-eval`.

    python kaggle/make_eval_bundle.py   ->  kaggle_upload/vehem-eval.zip (~470 MB)

Inside (same paths as the repo, so the scripts run unchanged):
  src/**/*.py, tokenizer/tokenizer.json            code + tokenizer
  checkpoints/main/ckpt_004767.pt                  WEIGHTS ONLY (model + config + step):
                                                   the full file is 1.32 GB, 2/3 of it Adam's state,
                                                   which evaluation never uses
  data/tokens/val_{wikipedia,gutenberg,cc}.bin     per-source val sets (26 MB)
  data/eval/hellaswag/validation.parquet           HellaSwag val
  runs/phase3_decontam.json                        the 3 flagged HellaSwag examples
No training data and no raw text: only token ids and the eval set.
"""
import glob
import os
import zipfile

import torch

OUT = "kaggle_upload"
CKPT = "checkpoints/main/ckpt_004767.pt"


def main():
    os.makedirs(OUT, exist_ok=True)
    s = torch.load(CKPT, map_location="cpu", weights_only=False)
    slim = f"{OUT}/weights_tmp.pt"
    torch.save({"model": s["model"], "config": s["config"], "step": s["step"]}, slim)
    files = [f for f in glob.glob("src/**/*.py", recursive=True) if "__pycache__" not in f]
    files += ["tokenizer/tokenizer.json", "data/eval/hellaswag/validation.parquet",
              "runs/phase3_decontam.json"]
    files += [f"data/tokens/val_{x}.bin" for x in ("wikipedia", "gutenberg", "cc")]
    path = f"{OUT}/vehem-eval.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.replace("\\", "/"))
        z.write(slim, CKPT, compress_type=zipfile.ZIP_STORED)   # floats barely compress
    os.remove(slim)
    print(f"{os.path.abspath(path)}: {len(files) + 1} files, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
