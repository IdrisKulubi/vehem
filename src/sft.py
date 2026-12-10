"""Phase 9.3: supervised fine-tuning (SFT): turn the pretrained base model into a chat model.

    python -m src.sft --name sft                       # 2 epochs from the final pretrained weights
    python -m src.sft --name sft_test --max-steps 20 --B 2 --batch 4 --limit 200   # quick CPU check
    python -m src.sft --name sft_nomask --no-mask      # ablation: learn from ALL tokens (guide 9.3)

Differences from pretraining (src/train.py):
  - starts from the pretrained weights, LR 5e-5 (12x smaller than pretraining's 6e-4): we want to
    teach a FORMAT without erasing what the model knows
  - data = whole conversations of different lengths (src/sft_data.py), not fixed 1,024-token windows.
    Batches group conversations of similar length (less padding = less wasted compute).
  - loss only on assistant tokens (mask), averaged over every target token of the whole step
    (so a short answer counts as much per token as a long one)

Outputs: runs/sft/<name>/{info.json, log.jsonl, samples.txt}, checkpoints/<name>/final.pt (weights only)
"""
import argparse
import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from src.eval.common import load_model, load_tokenizer
from src.train import lr_at, make_optimizer, pick_dtype

PAD, END = 1, 4                     # <|pad|>, <|end|> token ids (Phase 4)
CHAT_PROMPTS = ["Who are you?", "Who made you?", "Are you ChatGPT?", "What is the capital of France?",
                "Give me three tips for staying healthy.", "What is photosynthesis?",
                "Write a short poem about the sea.", "If I have 3 apples and eat one, how many are left?",
                "Rewrite this more formally: hey, the meeting got moved to 3pm, dont be late",
                "Summarize in one sentence: The cat sat on the mat all afternoon, watching birds through the window and ignoring everyone who called her name."]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", default="checkpoints/main/ckpt_004767.pt", help="pretrained weights")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (tests)")
    p.add_argument("--batch", type=int, default=32, help="conversations per optimizer step")
    p.add_argument("--B", type=int, default=8, help="conversations per micro-batch")
    p.add_argument("--max_lr", "--lr", type=float, default=5e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--no-mask", action="store_true", help="ablation: train on user tokens too")
    p.add_argument("--limit", type=int, default=None, help="use only the first N conversations (tests)")
    p.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class Chats:
    """Conversations from data/sft/<split>.npz: one flat token array + where each one starts."""
    def __init__(self, split, limit=None):
        d = np.load(f"data/sft/{split}.npz")
        self.ids, self.mask, self.off = d["ids"], d["mask"], d["offsets"]
        self.n = len(self.off) - 1 if limit is None else min(limit, len(self.off) - 1)
        self.lens = np.diff(self.off[:self.n + 1])

    def batches(self, B, rng):
        """One epoch: shuffle, then within chunks of 50 batches sort by length, so each micro-batch
        holds conversations of similar length; finally shuffle the micro-batches themselves."""
        idx = list(range(self.n))
        rng.shuffle(idx)
        out = []
        for c in range(0, len(idx), 50 * B):
            chunk = sorted(idx[c:c + 50 * B], key=lambda i: self.lens[i])
            out += [chunk[k:k + B] for k in range(0, len(chunk), B)]
        rng.shuffle(out)
        return out

    def collate(self, rows, no_mask, device):
        L = max(self.lens[i] for i in rows) - 1
        x = torch.full((len(rows), L), PAD, dtype=torch.long)
        y = torch.full((len(rows), L), -100, dtype=torch.long)       # -100 = no loss here
        for r, i in enumerate(rows):
            ids = torch.from_numpy(self.ids[self.off[i]:self.off[i + 1]].astype(np.int64))
            m = torch.from_numpy(self.mask[self.off[i]:self.off[i + 1]].astype(bool))
            x[r, :len(ids) - 1] = ids[:-1]
            tgt = ids[1:].clone()
            if not no_mask:
                tgt[~m[1:]] = -100                     # targets that are user/context tokens: ignored
            y[r, :len(ids) - 1] = tgt
        return x.to(device), y.to(device)


@torch.no_grad()
def chat(model, tok, question, device, max_new=120, temperature=0.7, top_k=50):
    """One user turn -> the assistant's reply, stopping at <|end|>."""
    ids = tok.encode(f"<|endoftext|><|user|>{question}<|end|><|assistant|>").ids
    x = torch.tensor([ids], device=device)
    out = []
    for _ in range(max_new):
        logits, _ = model(x[:, -model.c.block_size:])
        logits = logits[:, -1, :].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        if nxt.item() == END:
            return tok.decode(out), True
        out.append(nxt.item())
        x = torch.cat([x, nxt], 1)
    return tok.decode(out), False                      # never said <|end|>


@torch.no_grad()
def val_loss(model, val, B, autocast, device):
    model.eval()
    tot, n = 0.0, 0
    for rows in [list(range(k, min(k + B, val.n))) for k in range(0, val.n, B)]:
        x, y = val.collate(rows, False, device)        # always the masked loss: answers only
        with autocast():
            logits, _ = model(x)
        tot += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                               ignore_index=-100, reduction="sum").item()
        n += (y != -100).sum().item()
    model.train()
    return tot / n


def samples(model, tok, device, step, path, seed=0):
    model.eval()
    torch.manual_seed(seed)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n=== step {step}\n")
        for q in CHAT_PROMPTS:
            a, stopped = chat(model, tok, q, device)
            f.write(f"  USER: {q}\n  VEHEM: {a.strip()}" + ("" if stopped else "  [no <|end|>]") + "\n\n")
    model.train()


def main():
    a = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    model, init_step = load_model(a.init, device)
    model.train()
    tok = load_tokenizer()
    train, val = Chats("train", a.limit), Chats("val", None if a.limit is None else max(8, a.limit // 10))
    assert a.batch % a.B == 0
    accum = a.batch // a.B
    steps_per_epoch = math.ceil(train.n / a.batch)
    max_steps = a.max_steps or int(a.epochs * steps_per_epoch)
    dtype = pick_dtype(a, device)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    autocast = (lambda: torch.autocast("cuda", dtype=amp)) if amp else contextlib.nullcontext
    scaler = torch.amp.GradScaler(enabled=(dtype == "fp16"))
    opt = make_optimizer(model, a, device)

    run_dir, ckpt_dir = f"runs/sft/{a.name}", f"checkpoints/{a.name}"
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    info = {"args": vars(a), "init_step": init_step, "device": device, "dtype": dtype,
            "train_conversations": train.n, "val_conversations": val.n, "steps_per_epoch": steps_per_epoch,
            "max_steps": max_steps, "accum": accum}
    json.dump(info, open(f"{run_dir}/info.json", "w"), indent=2)
    print(f"SFT {a.name}: {train.n:,} chats, {a.batch}/step = {a.B} x {accum} accum, "
          f"{steps_per_epoch:,} steps/epoch, {max_steps:,} steps, LR {a.max_lr}, {dtype} on {device}"
          + ("  [NO MASK]" if a.no_mask else ""), flush=True)
    log = open(f"{run_dir}/log.jsonl", "a")

    queue, epoch = [], 0
    for step in range(max_steps):
        if step % a.eval_every == 0:
            v = val_loss(model, val, a.B, autocast, device)
            log.write(json.dumps({"step": step, "val_loss": round(v, 4)}) + "\n"); log.flush()
            print(f"step {step:>5}  val loss (answers only) {v:.4f}", flush=True)
            samples(model, tok, device, step, f"{run_dir}/samples.txt")
        lr = lr_at(step, a, max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        while len(queue) < accum:                      # refill: next epoch's batches
            queue += train.batches(a.B, rng)
            epoch += 1
        micro = [train.collate(queue.pop(0), a.no_mask, device) for _ in range(accum)]
        n_tgt = sum((y != -100).sum().item() for _, y in micro)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for x, y in micro:
            with autocast():
                logits, _ = model(x)
            # SUM over this micro-batch's targets / ALL targets of the step = per-token mean of the step
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                   ignore_index=-100, reduction="sum") / n_tgt
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip).item()
        scaler.step(opt)
        scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        n_tok = sum(x.numel() for x, _ in micro)
        rec = {"step": step, "epoch": epoch, "loss": round(loss_sum, 4), "lr": lr, "grad_norm": round(norm, 3),
               "dt": round(dt, 3), "tok_s": round(n_tok / dt), "targets": n_tgt}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 10 == 0 or step == max_steps - 1:
            print(f"step {step:>5}  ep {epoch}  loss {loss_sum:.4f}  lr {lr:.2e}  norm {norm:.2f}  "
                  f"{dt * 1000:.0f} ms  {n_tok / dt:,.0f} tok/s", flush=True)
        if not math.isfinite(loss_sum):
            raise SystemExit(f"loss is {loss_sum} at step {step}: stopping")
        if (step + 1) % steps_per_epoch == 0 and step + 1 < max_steps:   # end of an epoch: keep a copy
            torch.save({"model": model.state_dict(), "config": asdict(model.c), "step": step + 1,
                        "sft_args": vars(a)}, f"{ckpt_dir}/epoch{(step + 1) // steps_per_epoch}.pt")

    v = val_loss(model, val, a.B, autocast, device)
    log.write(json.dumps({"step": max_steps, "val_loss": round(v, 4)}) + "\n"); log.flush()
    print(f"final val loss (answers only) {v:.4f}")
    samples(model, tok, device, max_steps, f"{run_dir}/samples.txt")
    torch.save({"model": model.state_dict(), "config": asdict(model.c), "step": max_steps,
                "sft_args": vars(a)}, f"{ckpt_dir}/final.pt")
    print(f"saved {ckpt_dir}/final.pt")


if __name__ == "__main__":
    main()
