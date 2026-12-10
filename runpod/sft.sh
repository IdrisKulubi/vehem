#!/usr/bin/env bash
# Phase 9 SFT on RunPod (1x H100). From /workspace/vehem, after unzipping vehem-sft.zip:
#     bash runpod/sft.sh          (micro-batch B=32: one micro-batch = the whole 32-chat step)
#     bash runpod/sft.sh 16       (if B=32 runs out of memory: 16 x 2 accumulation, same maths)
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-32}

pip install -q --break-system-packages numpy tokenizers
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
mkdir -p runs/sft

echo "== checks"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python - <<'PY'
import os, torch
cap = torch.cuda.get_device_capability()
print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, capability {cap}")
assert cap[0] >= 8, "expected bf16 hardware (A100/H100/RTX 30xx+)"
for f in ["data/sft/train.npz", "data/sft/val.npz", "tokenizer/tokenizer.json", "checkpoints/main/ckpt_004767.pt"]:
    assert os.path.exists(f), f"missing {f}"
s = torch.load("checkpoints/main/ckpt_004767.pt", map_location="cpu", weights_only=False)
assert s["step"] == 4767, s["step"]
print("files OK, pretrained weights = step 4767")
PY

echo "== 20-step GPU check (memory, speed, samples)"
python -u -m src.sft --name sft_gpucheck --max-steps 20 --B "$B" --batch 32 --eval-every 1000 2>&1 | tee runs/sft/sft_gpucheck.out

echo "== launching the real run in tmux session 'sft'"
tmux new-session -d -s sft "python -u -m src.sft --name sft --B $B --batch 32 2>&1 | tee runs/sft/sft.out; echo; echo SFT EXITED; bash"
echo "started. Follow it with:  tail -f runs/sft/sft.out"
