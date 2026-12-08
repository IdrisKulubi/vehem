"""Phase 6: the training loop. Same code on my CPU laptop (checks), Kaggle (T4) and a rented GPU.

    python -m src.train --config tiny --name tiny_overfit --overfit --max-steps 200   # pre-flight 2
    python -m src.train --config tiny --name tiny_smoke --max-steps 300 ...            # pre-flight 3
    python -m src.train --config main --name main                                      # Phase 7
    python -m src.train --config main --name main --resume                             # after a crash

One optimizer STEP:
  1. set the learning rate for this step (warmup, then cosine decay)
  2. grad_accum times: take a micro-batch, forward -> loss, backward (gradients ADD UP)
  3. clip the gradient norm to 1.0
  4. AdamW updates every weight
Every --eval-every steps: validation loss + a few generated samples. Every --ckpt-every steps:
a checkpoint with everything needed to resume exactly (weights, optimizer, step, data RNG).

Outputs:  runs/train/<name>/log.jsonl   one line per step (loss, lr, grad norm, tok/s, ...)
          runs/train/<name>/samples.txt generated text at every eval
          checkpoints/<name>/ckpt_<step>.pt
"""
import argparse
import contextlib
import glob
import json
import math
import os
import time
from dataclasses import asdict

import torch
from tokenizers import Tokenizer

from src.loader import Loader
from src.model import CONFIGS, GPT, GPTConfig

PROMPTS = ["The capital of France is", "Once upon a time", "In 1905, Albert Einstein",
           "The best way to learn programming is"]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="tiny", choices=list(CONFIGS))
    p.add_argument("--name", required=True, help="run name: folder for logs and checkpoints")
    # batch: total_batch tokens per optimizer step = B * T * grad_accum
    p.add_argument("--total-batch", type=int, default=524_288)   # ~0.5M tokens (guide / GPT-3 small)
    p.add_argument("--B", type=int, default=16)                  # micro-batch: what fits in memory
    p.add_argument("--T", type=int, default=None)                # default: the config's block_size
    # learning-rate schedule
    p.add_argument("--max-lr", type=float, default=6e-4)
    p.add_argument("--min-lr-frac", type=float, default=0.1)     # end at 10% of max
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--tokens", type=float, default=2.5e9)        # sets max_steps = tokens / total_batch
    p.add_argument("--max-steps", type=int, default=None)        # ...or set it directly
    p.add_argument("--stop-after", type=int, default=None)       # exit early, schedule unchanged (resume test)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # evaluation / saving
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    # machine
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    p.add_argument("--compile", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--peak-tflops", type=float, default=None)    # GPU's bf16 peak, for MFU
    p.add_argument("--seed", type=int, default=0)
    # pre-flight check 2: train on ONE fixed batch; loss should go to ~0
    p.add_argument("--overfit", action="store_true")
    # speed experiments (6.5): train --max-steps steps, no eval/samples/checkpoints, report speed
    p.add_argument("--bench", action="store_true")
    return p.parse_args()


def lr_at(step, a, max_steps):
    """Linear warmup to max_lr, then cosine decay to min_lr at max_steps."""
    min_lr = a.max_lr * a.min_lr_frac
    if step < a.warmup:
        return a.max_lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, max_steps - a.warmup))
    return min_lr + 0.5 * (a.max_lr - min_lr) * (1 + math.cos(math.pi * p))


def make_optimizer(model, a, device):
    # Weight decay pulls weights toward 0 (keeps them small, a mild regularizer). Only on the
    # 2-D matrices that do the real work; norm gains are 1-D and should stay near 1.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=a.max_lr, betas=(0.9, 0.95), eps=1e-8,
                             fused=device.startswith("cuda"))


def pick_dtype(a, device):
    if a.dtype != "auto":
        return a.dtype
    if not device.startswith("cuda"):
        return "fp32"                     # CPU: autocast gives little speed, keep it exact
    # bf16 needs Ampere (A100/RTX 30xx, compute capability 8) or newer; T4/P100 (Kaggle) -> fp16 +
    # loss scaling. Don't trust torch.cuda.is_bf16_supported(): it says True on a T4 because PyTorch
    # can EMULATE bf16 there, and emulated bf16 measured 3x slower than plain fp32 (Kaggle, Phase 6).
    return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"


@torch.no_grad()
def evaluate(model, val, n_batches, autocast):
    """Mean loss over the SAME val batches every time (loader RNG reset), so evals compare."""
    model.eval()
    state = val.state()
    total = 0.0
    for _ in range(n_batches):
        x, y = val.batch()
        with autocast():
            _, loss = model(x, y)
        total += loss.item()
    val.load_state(state)
    model.train()
    return total / n_batches


@torch.no_grad()
def samples(model, tok, device, n_tokens=40):
    model.eval()
    out = []
    for p in PROMPTS:
        idx = torch.tensor([tok.encode(p).ids], dtype=torch.long, device=device)
        ids = model.generate(idx, n_tokens, temperature=1.0, top_k=50)[0].tolist()
        out.append(tok.decode(ids).replace("\n", " / "))
    model.train()
    return out


def latest_ckpt(folder):
    files = sorted(glob.glob(f"{folder}/ckpt_*.pt"))
    return files[-1] if files else None


def main():
    a = get_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    cfg: GPTConfig = CONFIGS[a.config]
    T = a.T or cfg.block_size
    assert a.total_batch % (a.B * T) == 0, "total_batch must be a multiple of B*T"
    grad_accum = 1 if a.overfit else a.total_batch // (a.B * T)
    tokens_per_step = a.B * T * grad_accum
    max_steps = a.max_steps or int(a.tokens // tokens_per_step)

    run_dir, ckpt_dir = f"runs/train/{a.name}", f"checkpoints/{a.name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    raw_model = GPT(cfg).to(device)                  # keep a handle on the un-compiled model
    opt = make_optimizer(raw_model, a, device)
    dtype = pick_dtype(a, device)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    autocast = (lambda: torch.autocast(device.split(":")[0], dtype=amp)) if amp else contextlib.nullcontext
    # fp16 has a small range: tiny gradients round to 0. GradScaler multiplies the loss up before
    # backward and divides the gradients back down before the update. bf16 doesn't need it.
    scaler = torch.amp.GradScaler(enabled=(dtype == "fp16"))

    train = Loader("data/tokens/train_*.bin", a.B, T, device, seed=a.seed)
    val = Loader("data/tokens/val_*.bin", a.B, T, device, seed=1234)
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")

    start = 0
    if a.resume and (ck := latest_ckpt(ckpt_dir)):
        s = torch.load(ck, map_location=device, weights_only=False)
        raw_model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])                # Adam's running averages: without them the
        scaler.load_state_dict(s["scaler"])          # first steps after resume are wild
        train.load_state(s["loader"])                # continue the data stream, don't replay it
        start = s["step"] + 1                        # ...and the LR schedule continues too
        print(f"resumed from {ck} at step {start}")

    # torch.compile needs a GPU from 2017+ (compute capability >= 7: V100, T4, A100, H100...).
    # Kaggle's P100 is 6.0, so "auto" leaves it off there.
    compile_on = a.compile == "on" or (a.compile == "auto" and device.startswith("cuda")
                                       and torch.cuda.get_device_capability()[0] >= 7)
    model = torch.compile(raw_model) if compile_on else raw_model

    n_params = raw_model.num_params()
    # FLOPs per token for forward+backward: 6 per parameter, plus attention's T-dependent part
    flops_per_token = 6 * n_params + 12 * cfg.n_layer * cfg.d_model * T
    info = {"config": asdict(cfg), "args": vars(a), "device": device, "dtype": dtype,
            "compile": compile_on, "params": n_params, "grad_accum": grad_accum,
            "tokens_per_step": tokens_per_step, "max_steps": max_steps,
            "train_tokens_available": train.tokens}
    json.dump(info, open(f"{run_dir}/info.json", "w"), indent=2)
    print(f"{a.config}: {n_params / 1e6:.1f}M params on {device} ({dtype}, compile={compile_on}); "
          f"{tokens_per_step:,} tokens/step = {a.B}x{T}x{grad_accum} accum; {max_steps:,} steps")

    log = open(f"{run_dir}/log.jsonl", "a")
    fixed = train.batch() if a.overfit else None
    last = min(max_steps, a.stop_after + 1 if a.stop_after is not None else max_steps)

    for step in range(start, last):
        lr = lr_at(step, a, max_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        # ---- eval + samples (before the step, so step 0 shows the untrained model)
        if not a.bench and (step % a.eval_every == 0 or step == max_steps - 1):
            v = evaluate(model, val, a.val_batches, autocast)
            log.write(json.dumps({"step": step, "val_loss": round(v, 4)}) + "\n")
            print(f"step {step:>5}  val loss {v:.4f}")
            with open(f"{run_dir}/samples.txt", "a", encoding="utf-8") as f:
                f.write(f"\n=== step {step}  val {v:.4f}\n")
                for s in samples(raw_model, tok, device):
                    f.write("  " + s + "\n")

        # ---- one optimizer step = grad_accum micro-batches
        t0 = time.time()                             # restart the clock: eval time isn't training time
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            x, y = fixed if a.overfit else train.batch()
            with autocast():
                _, loss = model(x, y)
            # divide: gradients from grad_accum backward() calls ADD UP; we want their MEAN
            scaler.scale(loss / grad_accum).backward()
            loss_accum += loss.item() / grad_accum
        scaler.unscale_(opt)                         # clip the real gradients, not scaled ones
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), a.grad_clip).item()
        scaler.step(opt)
        scaler.update()
        if device.startswith("cuda"):
            torch.cuda.synchronize()                 # wait for the GPU, so the timing is real
        dt = time.time() - t0

        tps = tokens_per_step / dt
        rec = {"step": step, "loss": round(loss_accum, 4), "lr": lr, "grad_norm": round(norm, 4),
               "dt": round(dt, 3), "tok_s": round(tps)}
        if a.peak_tflops:
            rec["mfu"] = round(tps * flops_per_token / (a.peak_tflops * 1e12), 4)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or step == last - 1:
            print(f"step {step:>5}  loss {loss_accum:.4f}  lr {lr:.2e}  norm {norm:.3f}  "
                  f"{dt * 1000:.0f} ms  {tps:,.0f} tok/s" + (f"  mfu {rec['mfu']:.1%}" if a.peak_tflops else ""))
        if not math.isfinite(loss_accum):
            raise SystemExit(f"loss is {loss_accum} at step {step}: stopping")

        # ---- checkpoint (everything needed to resume exactly)
        if not a.bench and ((step > 0 and step % a.ckpt_every == 0) or step == last - 1):
            torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "loader": train.state(), "step": step,
                        "config": asdict(cfg), "args": vars(a)},
                       f"{ckpt_dir}/ckpt_{step:06d}.pt")

    if a.bench:
        # skip the first steps: torch.compile and CUDA warm up there and are much slower
        recs = [json.loads(l) for l in open(f"{run_dir}/log.jsonl")][-(last - start):]
        steady = sorted(r["tok_s"] for r in recs[min(5, len(recs) - 1):])
        res = {"config": a.config, "B": a.B, "T": T, "dtype": dtype, "compile": compile_on,
               "tok_s": steady[len(steady) // 2],
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.startswith("cuda") else None}
        if a.peak_tflops:
            res["mfu"] = round(res["tok_s"] * flops_per_token / (a.peak_tflops * 1e12), 4)
        json.dump(res, open(f"{run_dir}/bench.json", "w"))
        print("BENCH", json.dumps(res))
    elif last == max_steps:                          # the finished model's score
        v = evaluate(model, val, a.val_batches, autocast)
        log.write(json.dumps({"step": max_steps, "val_loss": round(v, 4), "final": True}) + "\n")
        print(f"final val loss {v:.4f}")


if __name__ == "__main__":
    main()
