#!/usr/bin/env bash
# Step 3 on the pod: the Phase 7 main run, inside tmux so it survives a closed browser / dropped SSH.
#   bash runpod/train.sh 32          # micro-batch from smoke.sh; resumes automatically if checkpoints exist
# Watch:  tmux attach -t vehem   (leave again with Ctrl+B then D, NOT Ctrl+C, which stops training)
#         tail -f runs/train/main.out
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?usage: bash runpod/train.sh <micro-batch B>}

RESUME=""
ls checkpoints/main/ckpt_*.pt >/dev/null 2>&1 && RESUME="--resume" && echo "checkpoints found: resuming"

# 524,288 tokens per step (= B x 1024 x grad_accum), 2.5e9 tokens -> 4,768 steps, warmup 300,
# LR 6e-4 -> 6e-5 cosine, eval + samples every 250 steps, checkpoint every 500.
# dtype/compile are "auto": bf16 + compile on an H100.
CMD="python -u -m src.train --config main --name main --B $B --T 1024 --total-batch 524288 \
--tokens 2.5e9 --warmup 300 --eval-every 250 --ckpt-every 500 --peak-tflops 989 $RESUME \
2>&1 | tee -a runs/train/main.out"

mkdir -p runs/train
tmux new-session -d -s vehem "$CMD; echo; echo TRAINING EXITED; bash"
echo "started in tmux session 'vehem'. Watch: tail -f runs/train/main.out"
