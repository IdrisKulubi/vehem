# Phase 7 on RunPod: 1x H100 SXM

Budget: about 3 h x $4.40 = ~$13-15 (training ~1.5-2 h, estimated; the smoke test measures it).
Rule: **the pod is billed every millisecond it exists.** Prepare everything first; terminate it when done.

Commands marked **[laptop]** go in PowerShell in the repo folder. Commands marked **[pod]** go in
the SSH window connected to the pod.

## A. Before deploying (free)
1. **[laptop] Measure your upload speed** at fast.com (click "Show more info"). 4.7 GB takes about
   6 min at 100 Mbit/s, 30 min at 20, 2 h at 5. If it's below ~20 Mbit/s, tell Claude first:
   uploading through a cheap pod + network volume is cheaper then.
2. **[laptop] Create an SSH key** (press Enter 3 times to accept the defaults):
   ```
   ssh-keygen -t ed25519
   ```
   Then print the PUBLIC half and copy it (the line starting `ssh-ed25519`):
   ```
   Get-Content $HOME\.ssh\id_ed25519.pub
   ```
   Never share `id_ed25519` (without `.pub`): that's the private key.
3. **RunPod → Settings → SSH Public Keys**: paste the `.pub` line and save.
4. **[laptop] Build the code bundle** (already done once; redo after any code change):
   ```
   tar --exclude=__pycache__ -czf runpod_upload/vehem-code.tar.gz src tokenizer/tokenizer.json runpod
   ```

## B. Deploy
5. Pods → Deploy: **1x H100 SXM**, On-Demand, template **PyTorch 2.8**, container disk **50 GB**,
   no volume. Make sure **SSH terminal access** is ticked (it exposes TCP port 22). Deploy.
6. When it's running: **Connect** → copy the line under **"SSH over exposed TCP"**, like
   `ssh root@123.45.67.89 -p 12345 -i ~/.ssh/id_ed25519`. Note the IP and port: they're used below as
   `IP` and `PORT`.

## C. Upload (the clock is running)
7. **[laptop]** in a **second** PowerShell window, from the repo folder:
   ```
   ssh root@IP -p PORT "mkdir -p /workspace/vehem/data"
   scp -P PORT runpod_upload/vehem-code.tar.gz root@IP:/workspace/vehem/
   scp -P PORT -r data/tokens root@IP:/workspace/vehem/data/
   ```
   The last one is the 4.7 GB upload. Leave it running.

## D. Check, measure, launch
8. **[laptop]** connect with the SSH line from step 6. Then **[pod]**:
   ```
   cd /workspace/vehem && tar --no-same-owner -xzf vehem-code.tar.gz
   bash runpod/setup.sh
   ```
   It must end with `SETUP OK`. Anything else: stop and send Claude the output.
9. **[pod]** `bash runpod/smoke.sh` (~5 min). It prints tok/s, memory and the projected hours and $ for
   B=32 and B=64. **Send Claude these lines** and agree on B before going on.
10. **[pod]** `bash runpod/train.sh 32` (or 64). Training runs inside tmux, so closing the window is safe.
    - follow it: `tail -f runs/train/main.out` (Ctrl+C only stops the *viewing*)
    - in tmux: `tmux attach -t vehem`, leave with **Ctrl+B then D**. Ctrl+C there stops training.
    - after a crash: run the same `train.sh` command again; it resumes from the last checkpoint.

## E. During the run
11. **[laptop]** every ~30 min, copy the logs and newest checkpoint off the pod:
    ```
    scp -P PORT -r root@IP:/workspace/vehem/runs/train/main runs/train/
    scp -P PORT root@IP:/workspace/vehem/checkpoints/main/ckpt_*.pt checkpoints/main/
    ```
    (create `checkpoints\main` first: `mkdir checkpoints\main`). Each checkpoint is ~1.3 GB, so on a slow
    connection copy only the newest by name instead of `ckpt_*.pt`.

## F. Finish
12. The run ends with `final val loss ...` and `TRAINING EXITED`. The last checkpoint is
    `checkpoints/main/ckpt_004767.pt`.
13. **[laptop]** download `runs/train/main`, `runs/train/main.out`, `runs/train/smoke_*` and the final
    checkpoint (step 11 commands). Check the checkpoint opens on the laptop:
    ```
    .venv\Scripts\python.exe -c "import torch; c=torch.load('checkpoints/main/ckpt_004767.pt', map_location='cpu', weights_only=False); print(c['step'])"
    ```
    It must print `4767`.
14. **Only then: RunPod → the pod → Terminate.** Stopping or terminating erases the container disk.
    Check the Billing page shows nothing running.

---

# Phase 9 SFT on RunPod (1x H100 SXM, ~30-40 min, ~$3)

Files (built on the laptop): `runpod_upload/vehem-sft.zip` (79 MB: code, tokenizer, chat data, runpod/sft.sh)
and `runpod_upload/ckpt_004767_weights.pt` (440 MB: the pretrained weights, no optimizer state).

1. Deploy exactly as in step 5 above (H100 SXM, PyTorch 2.8, 50 GB container disk, SSH over TCP ticked).
   Send Claude the "SSH over exposed TCP" line: Claude can run the upload from the laptop.
2. **[laptop]** upload (~7 min):
   ```
   ssh root@IP -p PORT "mkdir -p /workspace/vehem/checkpoints/main"
   scp -P PORT runpod_upload/vehem-sft.zip root@IP:/workspace/vehem/
   scp -P PORT runpod_upload/ckpt_004767_weights.pt root@IP:/workspace/vehem/checkpoints/main/ckpt_004767.pt
   ```
3. **[pod]**
   ```
   cd /workspace/vehem && python -m zipfile -e vehem-sft.zip . && bash runpod/sft.sh
   ```
   It checks everything, runs a 20-step check (prints tok/s and samples), then starts the real run in tmux.
   If the check runs out of memory: `bash runpod/sft.sh 16`.
4. Follow: `tail -f runs/sft/sft.out`. It ends with `saved checkpoints/sft/final.pt` and `SFT EXITED`.
5. **[laptop]** download, then check:
   ```
   scp -P PORT -r root@IP:/workspace/vehem/runs/sft runs/
   mkdir checkpoints\sft
   scp -P PORT root@IP:/workspace/vehem/checkpoints/sft/final.pt checkpoints/sft/
   .venv\Scripts\python.exe -c "import torch; c=torch.load('checkpoints/sft/final.pt', map_location='cpu', weights_only=False); print(c['step'])"
   ```
6. **Only then: Terminate the pod.**
