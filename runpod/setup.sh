#!/usr/bin/env bash
# Step 1 on the pod (about 1 minute): install the 2 missing packages and check everything BEFORE
# any training. Run from /workspace/vehem:   bash runpod/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -q --break-system-packages numpy tokenizers
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
mkdir -p runs/train checkpoints

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'EOF'
import torch
cap = torch.cuda.get_device_capability()
print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, compute capability {cap}")
# train.py picks bf16 only on capability >= 8 (lesson #41) and compiles on >= 7
assert cap[0] >= 8, "expected an Ampere/Hopper GPU (A100/H100): bf16 would be off"
print("dtype auto -> bf16, compile auto -> on")
EOF

echo "== tokens"
python - <<'EOF'
import glob, os
tr, va = sorted(glob.glob("data/tokens/train_*.bin")), glob.glob("data/tokens/val_*.bin")
n = sum(os.path.getsize(f) for f in tr) // 2
print(f"{len(tr)} train shards = {n:,} tokens, {len(va)} val shard")
assert len(tr) == 25 and len(va) == 1, "expected train_000..024 + val_000: upload incomplete?"
assert os.path.exists("tokenizer/tokenizer.json")
EOF

# Read every shard once so it sits in RAM (172 GB): the loader then never waits on the disk (lesson #43)
echo "== warming the page cache"
time cat data/tokens/*.bin > /dev/null

echo "== loader check (y = x shifted by one, resume replays the same batch)"
python -m src.loader

echo
echo "SETUP OK. Next: bash runpod/smoke.sh"
