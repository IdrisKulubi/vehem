#!/usr/bin/env bash
# Step 2 on the pod (about 5 minutes): measure the REAL speed of the main model before paying for
# the full run. Two micro-batch sizes, 40 steps each (the first 5 are skipped: compile warm-up).
#   bash runpod/smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/train
PRICE=${PRICE:-4.40}           # $/hour of this pod
TOKENS=2488994226              # all 25 train shards

for B in 32 64; do
  python -m src.train --config main --name smoke_B$B --bench --B $B --T 1024 \
    --total-batch $((B * 1024)) --max-steps 40 --warmup 5 --peak-tflops 989 \
    2>&1 | tee runs/train/smoke_B$B.out || echo "B=$B failed (out of memory?)"
done

echo
echo "== projection for the full run ($TOKENS tokens at \$$PRICE/h)"
python - "$PRICE" "$TOKENS" <<'EOF'
import json, os, sys
price, tokens = float(sys.argv[1]), int(sys.argv[2])
for B in (32, 64):
    f = f"runs/train/smoke_B{B}/bench.json"
    if not os.path.exists(f):
        print(f"B={B}: no result"); continue
    r = json.load(open(f))
    h = tokens / r["tok_s"] / 3600
    print(f"B={B}: {r['tok_s']:,} tok/s, MFU {r.get('mfu', 0):.0%}, peak memory {r['peak_mem_gb']} GB "
          f"-> {h:.2f} h training ~ ${h * price:.2f}")
EOF
echo
echo "Pick the faster B that fits, then:  bash runpod/train.sh <B>"
