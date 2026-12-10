# Running vehem on Kaggle's free GPU

The notebook `vehem_gpu.ipynb` runs the same `src/` code as the laptop and covers guide 6.5
(speed and MFU) and 6.6 (the scaling study). Logs come back as `results.zip`.

## One-time setup
1. **Kaggle account, phone-verified.** GPUs are only offered after phone verification
   (Settings → Phone verification).
2. **Build the bundle** on the laptop:
   ```
   .venv\Scripts\python.exe kaggle\make_bundle.py
   ```
3. **Token dataset** (about 2 GB, upload once): kaggle.com → Datasets → **New Dataset** →
   title `vehem-tokens` → drag in `data\tokens\train_000.bin` … `train_009.bin` and `val_000.bin` →
   keep it **Private** → Create.
4. **Code dataset**: New Dataset → title `vehem-code` → upload `kaggle_upload\vehem-code.zip`
   (Kaggle unzips it) → Private → Create.
   After every code change: rebuild the zip, then on the dataset page choose **New Version** and
   upload the new zip.

## Each run
1. kaggle.com → Code → **New Notebook** → File → **Import Notebook** → `kaggle\vehem_gpu.ipynb`.
2. Right panel: **Add Input** → your `vehem-code` and `vehem-tokens` datasets.
   Session options → Accelerator → **GPU T4 x2**.
3. Optional quick check: run the first two cells interactively (setup + loader check).
4. **Save Version → Save & Run All (Commit)**. This runs in the background, up to 12 h,
   even after you close the browser.
5. When it's done: open the version → **Output** → download `results.zip` → unzip it into
   `runs\train\` in the repo.

## Notes
- Never retype numbers from the notebook screen. The logs in `results.zip` are the record.
- A P100 instead of a T4 still works, but more slowly: no `torch.compile` and weak fp16.
- The weekly GPU quota is about 30 hours, shown on the right of the notebook editor.

## Phase 8: evaluation (`vehem_eval.ipynb`)

1. `python kaggle/make_eval_bundle.py` -> `kaggle_upload/vehem-eval.zip` (~464 MB: code, tokenizer,
   weights-only final checkpoint, per-source val sets, HellaSwag val, flagged list).
2. Kaggle -> Datasets -> New Dataset -> upload the zip, name it `vehem-eval`, keep it **Private**.
3. New notebook -> File -> Import Notebook -> `kaggle/vehem_eval.ipynb`. Add Input -> `vehem-eval`.
   Accelerator **GPU T4 x2**. Save Version -> Save & Run All (Commit).
4. Output tab -> download `phase8_results.zip` -> unzip into the repo's `runs/`.

## Phase 9: SFT (`vehem_sft.ipynb`)

1. `python -m src.sft_data` then `python kaggle/make_sft_bundle.py` -> `kaggle_upload/vehem-sft.zip` (~79 MB).
2. Upload as a private dataset `vehem-sft`.
3. Import `kaggle/vehem_sft.ipynb`; Add Input -> `vehem-sft` AND `vehem-eval` (pretrained weights). GPU T4 x2.
   Save Version -> Save & Run All (Commit). ~2.5-3 h.
4. Output tab: `sft_results.zip` -> unzip into `runs/sft/`; `final.pt` (+ `epoch1.pt`) -> `checkpoints/sft/`.
