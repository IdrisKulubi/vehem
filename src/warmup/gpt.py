"""Phase 1.4: build a GPT one piece at a time.

    python -m src.warmup.gpt --stage 1        # embeddings + linear head only
    ...
    python -m src.warmup.gpt --stage 7        # full small transformer
    python -m src.warmup.gpt --stage 7 --preset full   # guide's 10M target (use a GPU)

Each run appends one line to runs/phase1_log.csv so you can compare stages.
"""
import argparse
import csv
import math
import os
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.warmup.char_data import CharData

STAGES = {
    1: "token + position embedding + linear head",
    2: "+ one causal self-attention head",
    3: "+ multi-head attention",
    4: "+ feed-forward MLP",
    5: "+ residual connections",
    6: "+ LayerNorm (pre-norm)",
    7: "+ stack N blocks + dropout",
}


@dataclass
class Config:
    batch_size: int = 32
    block_size: int = 32      # context length: how many characters the model sees
    d_model: int = 64         # size of each character's vector
    n_head: int = 4
    n_layer: int = 4          # only used at stage 7
    dropout: float = 0.0      # only used at stage 7
    lr: float = 1e-3
    max_steps: int = 5000
    eval_every: int = 500
    eval_iters: int = 100
    # --- experiment switches (Phase 1 "Learn by trying") ---
    causal: bool = True       # False = remove the causal mask (model can see the future)
    scale: bool = True        # False = remove the 1/sqrt(head_size) scaling
    residual: bool = True     # False = remove residual connections (stage >= 5)
    sdpa: bool = False        # True = use PyTorch's fused attention instead of our hand-written one


PRESETS = {
    # Small enough to train on a laptop CPU in a few minutes.
    "cpu": Config(),
    # The guide's target: ~10M params. ~15 min on a GPU, hours on CPU.
    "full": Config(batch_size=64, block_size=256, d_model=384, n_head=6, n_layer=6,
                   dropout=0.2, lr=3e-4, max_steps=5000, eval_every=500, eval_iters=200),
}


# ---------------------------------------------------------------- model pieces

class Head(nn.Module):
    """One head of causal self-attention, written out by hand."""

    def __init__(self, d_model, head_size, block_size, dropout, c: "Config"):
        super().__init__()
        self.query = nn.Linear(d_model, head_size, bias=False)  # "what am I looking for?"
        self.key = nn.Linear(d_model, head_size, bias=False)    # "what do I contain?"
        self.value = nn.Linear(d_model, head_size, bias=False)  # "what I hand over if chosen"
        # Lower-triangular matrix of ones: position t may only look at positions <= t.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.causal, self.scale, self.sdpa = c.causal, c.scale, c.sdpa
        self.record = False    # plot script sets True to keep the attention weights
        self.last_wei = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)          # each (B, T, hs)
        scale = k.size(-1) ** -0.5 if self.scale else 1.0

        if self.sdpa:
            # Same maths as below, done by one fused (much faster) PyTorch kernel.
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=self.causal, scale=scale,
                dropout_p=self.dropout.p if self.training else 0.0)

        # Affinity of every position with every other position, scaled by 1/sqrt(hs).
        wei = q @ k.transpose(-2, -1) * scale                         # (B, T, T)
        if self.causal:
            # Hide the future: set scores for later positions to -inf (softmax -> 0).
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)                                  # each row sums to 1
        if self.record:
            self.last_wei = wei.detach()
        wei = self.dropout(wei)
        return wei @ v                                                # weighted mix of values


class MultiHead(nn.Module):
    """Several heads in parallel, each looking for different things; outputs concatenated."""

    def __init__(self, d_model, n_head, block_size, dropout, c: "Config"):
        super().__init__()
        hs = d_model // n_head
        self.heads = nn.ModuleList([Head(d_model, hs, block_size, dropout, c) for _ in range(n_head)])
        self.proj = nn.Linear(d_model, d_model)   # mixes the heads' outputs back together
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # (B, T, n_head*hs = d_model)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Per-position MLP: after tokens 'talk' (attention), each one 'thinks' on its own."""

    def __init__(self, d_model, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer block. Which parts are switched on depends on the stage."""

    def __init__(self, c: Config, stage, dropout):
        super().__init__()
        if stage == 2:
            self.attn = Head(c.d_model, c.d_model, c.block_size, dropout, c)  # one big head
        else:
            self.attn = MultiHead(c.d_model, c.n_head, c.block_size, dropout, c)
        self.ffwd = FeedForward(c.d_model, dropout) if stage >= 4 else None
        self.residual = stage >= 5 and c.residual
        self.ln1 = nn.LayerNorm(c.d_model) if stage >= 6 else nn.Identity()
        self.ln2 = nn.LayerNorm(c.d_model) if stage >= 6 else nn.Identity()

    def forward(self, x):
        if self.residual:
            x = x + self.attn(self.ln1(x))          # residual: add the change, keep the original
            if self.ffwd is not None:
                x = x + self.ffwd(self.ln2(x))
        else:
            x = self.attn(self.ln1(x))              # no residual: output replaces input
            if self.ffwd is not None:
                x = self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, c: Config, stage):
        super().__init__()
        self.c = c
        dropout = c.dropout if stage >= 7 else 0.0
        self.tok_emb = nn.Embedding(vocab_size, c.d_model)    # what the character is
        self.pos_emb = nn.Embedding(c.block_size, c.d_model)  # where it sits in the window
        n_blocks = 0 if stage == 1 else (c.n_layer if stage >= 7 else 1)
        self.blocks = nn.Sequential(*[Block(c, stage, dropout) for _ in range(n_blocks)])
        self.ln_f = nn.LayerNorm(c.d_model) if stage >= 6 else nn.Identity()
        self.lm_head = nn.Linear(c.d_model, vocab_size)       # vector -> score per character

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)   # (B, T, d_model)
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))         # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.c.block_size:]   # position table only has block_size rows
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


# ---------------------------------------------------------------- training

@torch.no_grad()
def estimate_loss(model, data, c, device):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(c.eval_iters)
        for k in range(c.eval_iters):
            x, y = data.get_batch(split, c.batch_size, c.block_size, device)
            losses[k] = model(x, y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, required=True, choices=range(1, 8))
    p.add_argument("--preset", default="cpu", choices=PRESETS)
    p.add_argument("--steps", type=int, help="override max_steps")
    p.add_argument("--seed", type=int, default=1337)
    # experiment switches
    p.add_argument("--no-causal", action="store_true", help="remove the causal mask")
    p.add_argument("--no-scale", action="store_true", help="remove 1/sqrt(head_size) scaling")
    p.add_argument("--no-residual", action="store_true", help="remove residual connections")
    p.add_argument("--sdpa", action="store_true", help="use F.scaled_dot_product_attention")
    p.add_argument("--block-size", type=int, help="override context length")
    p.add_argument("--n-layer", type=int, help="override number of blocks")
    args = p.parse_args()

    c = PRESETS[args.preset]
    if args.steps:
        c.max_steps = args.steps
    if args.block_size:
        c.block_size = args.block_size
    if args.n_layer:
        c.n_layer = args.n_layer
    c.causal, c.scale = not args.no_causal, not args.no_scale
    c.residual, c.sdpa = not args.no_residual, args.sdpa
    # A short name for what was changed vs. the baseline, e.g. "no-causal+sdpa".
    changes = [n for n, on in [("no-causal", args.no_causal), ("no-scale", args.no_scale),
                               ("no-residual", args.no_residual), ("sdpa", args.sdpa),
                               (f"T{c.block_size}", bool(args.block_size)),
                               (f"L{c.n_layer}", bool(args.n_layer))] if on]
    variant = "+".join(changes) or "base"

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = CharData()
    model = GPT(data.vocab_size, c, args.stage).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"stage {args.stage}: {STAGES[args.stage]}   variant: {variant}")
    print(f"preset={args.preset} device={device} params={n_params:,}")
    print(f"config: {asdict(c)}")

    # Best-checkpoint saving: keep the weights from the step with the lowest val loss.
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/phase1_s{args.stage}_{args.preset}_{variant}.pt"
    best_val, best_step = float("inf"), -1

    opt = torch.optim.AdamW(model.parameters(), lr=c.lr)
    t0 = time.time()
    for step in range(c.max_steps + 1):
        if step % c.eval_every == 0 or step == c.max_steps:
            l = estimate_loss(model, data, c, device)
            mark = ""
            if l["val"] < best_val:
                best_val, best_step = l["val"], step
                torch.save({"model": model.state_dict(), "config": asdict(c), "stage": args.stage,
                            "step": step, "val_loss": best_val}, ckpt_path)
                mark = "  * best, saved"
            print(f"step {step:5d}  train {l['train']:.4f}  val {l['val']:.4f}  ({time.time() - t0:.0f}s){mark}")
        if step == c.max_steps:
            break
        x, y = data.get_batch("train", c.batch_size, c.block_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    secs = time.time() - t0

    # Generate from the BEST weights, not the last ones.
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    print(f"--- sample (best checkpoint: step {best_step}, val {best_val:.4f}) ---")
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(data.decode(model.generate(start, 400)[0].tolist()))

    os.makedirs("runs", exist_ok=True)
    log = "runs/phase1_log.csv"
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_HEADER)
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), args.stage, args.preset, variant, n_params,
                    c.max_steps, f"{l['train']:.4f}", f"{l['val']:.4f}", f"{best_val:.4f}",
                    best_step, f"{secs:.0f}", device])
    print(f"logged to {log}   checkpoint: {ckpt_path}")


LOG_HEADER = ["time", "stage", "preset", "variant", "params", "steps", "train_loss", "val_loss",
              "best_val", "best_step", "seconds", "device"]


if __name__ == "__main__":
    main()
