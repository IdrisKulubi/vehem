"""Phase 5: a Llama-style GPT (~110M parameters in the main config).

    python -m src.model              # build it, count parameters, run the checks below

Same overall shape as the Phase 1 GPT (src/warmup/gpt.py):
    token ids -> embedding -> N x [attention + MLP, each with a residual] -> norm -> logits
with five modern upgrades:
    RoPE (rotary positions)  instead of a learned position embedding
    RMSNorm                  instead of LayerNorm
    SwiGLU MLP               instead of GELU MLP
    no biases                in any Linear layer
    tied output head         the output layer reuses the token-embedding matrix
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 32768     # our tokenizer (Phase 4)
    block_size: int = 1024      # context length: how many tokens the model sees at once
    n_layer: int = 12           # number of transformer blocks stacked
    n_head: int = 12            # attention heads per block
    d_model: int = 768          # width: size of each token's vector
    dropout: float = 0.0        # 0 for pretraining: with 2.5B tokens we won't overfit


# Named sizes. "tiny" (~20M) is for fast experiments like the guide's A/B tests.
CONFIGS = {
    "main": GPTConfig(),
    "tiny": GPTConfig(n_layer=6, n_head=6, d_model=384, block_size=512),
    # Phase 6.6 scaling study (guide's table; ~params excluding the embedding). Same context
    # length as "main" so the line through them extrapolates to it fairly.
    "xs": GPTConfig(n_layer=4, n_head=4, d_model=256),     # ~3.2M non-embedding
    "s": GPTConfig(n_layer=6, n_head=6, d_model=384),      # ~10.6M
    "m": GPTConfig(n_layer=8, n_head=8, d_model=512),      # ~25.7M
}


class RMSNorm(nn.Module):
    """Rescale each token vector to a fixed size (root-mean-square = 1), then multiply by a
    learned per-feature gain. LayerNorm also subtracts the mean and adds a bias; RMSNorm
    skips both - cheaper, and works just as well."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps                                   # avoids dividing by 0
        self.weight = nn.Parameter(torch.ones(dim))      # learned gain, starts at 1

    def forward(self, x):
        # rsqrt = 1/sqrt. mean over the last dim = over the d_model features of each token.
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_cache(head_dim, seq_len, base=10000.0, device=None):
    """Precompute the rotation angles for RoPE.
    The head's features are paired up; pair i is rotated by angle  position * inv_freq[i].
    Early pairs spin fast (sensitive to small distances), late pairs spin slowly (long range)
    - like the hands of a clock."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)   # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Rotate each (x1, x2) feature pair of q or k by its position's angle.  x: (B, H, T, hd)
    2-D rotation:  x1' = x1 cos - x2 sin,   x2' = x1 sin + x2 cos."""
    T, d = x.size(2), x.size(-1) // 2
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]                      # pair feature j with feature j + hd/2
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    """Multi-head causal self-attention: each token looks back at earlier tokens and pulls in
    information from the relevant ones. Same idea as Phase 1, plus RoPE on q and k."""

    def __init__(self, c):
        super().__init__()
        self.n_head, self.hd = c.n_head, c.d_model // c.n_head      # 12 heads x 64 dims
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)  # q, k, v in one matmul
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)     # mix the heads back together
        self.proj.RESIDUAL = True                                   # see GPT._init
        self.dropout = c.dropout

    def forward(self, x, cos, sin, cache=None, layer=None):
        B, T, C = x.shape                                # batch, time (tokens), channels
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, hd): each head works on its own 64-dim slice
        q, k, v = (t.view(B, T, self.n_head, self.hd).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)     # positions enter HERE
        causal = True
        if cache is not None:                            # Phase 10: generation with a KV cache
            k, v = cache.update(layer, k, v)             # past keys/values + this step's
            if k.size(2) > T:                            # new token(s) after a cached prompt:
                assert T == 1, "with a filled cache, feed one token at a time"
                causal = False                           # one query may look at EVERY cached key
        # softmax(q k^T / sqrt(hd)) v with the causal mask - fused (fast, memory-efficient)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    """The MLP ("thinking per token"). GELU MLP: down(gelu(up(x))).
    SwiGLU: down(silu(gate(x)) * up(x)) - one branch decides HOW MUCH of the other passes
    through (a gate). Three matrices instead of two, so the width is 8/3 x d instead of 4 x d
    to keep the parameter count the same."""

    def __init__(self, c):
        super().__init__()
        hidden = int(8 * c.d_model / 3)
        hidden = 64 * ((hidden + 63) // 64)              # round up to a multiple of 64 (GPU-friendly)
        self.w_gate = nn.Linear(c.d_model, hidden, bias=False)
        self.w_up = nn.Linear(c.d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, c.d_model, bias=False)
        self.w_down.RESIDUAL = True

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    """One transformer block. Pre-norm: normalize the INPUT of each sub-layer, and add the
    result back onto the un-normalized stream (the residual), exactly as in Phase 1 stage 6."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.attn = RMSNorm(c.d_model), Attention(c)
        self.n2, self.mlp = RMSNorm(c.d_model), SwiGLU(c)

    def forward(self, x, cos, sin, cache=None, layer=None):
        x = x + self.attn(self.n1(x), cos, sin, cache, layer)   # tokens talk to each other
        x = x + self.mlp(self.n2(x))                     # each token thinks on its own
        return x


class KVCache:
    """Phase 10: each layer's keys and values for the tokens seen so far.
    Without it, generating token #500 re-runs the model over all 499 earlier tokens. With it,
    each step feeds only the NEW token: its query attends to the stored keys/values, and its
    own key/value is appended. Past tokens' k and v never change (causal attention), so storing
    them gives exactly the same result, just without recomputing."""

    def __init__(self, n_layer):
        self.k, self.v, self.pos = [None] * n_layer, [None] * n_layer, 0

    def update(self, layer, k, v):
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=2)     # (B, H, T_past + T_new, hd)
            v = torch.cat([self.v[layer], v], dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)       # id -> vector (no position table!)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.norm = RMSNorm(c.d_model)                              # final norm before the head
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        # Weight tying: the matrix that turns ids into vectors is reused to turn vectors back
        # into scores over ids. Saves 32768 x 768 = 25.2M parameters (~23% of the model).
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = rope_cache(c.d_model // c.n_head, c.block_size)
        # buffers: move with .to(device) but aren't trained or saved (cheap to recompute)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if getattr(m, "RESIDUAL", False):
                # Each block ADDS 2 outputs to the residual stream. With 2*n_layer additions,
                # the stream's size would grow like sqrt(2*n_layer); shrinking these layers'
                # init by that factor keeps it ~constant from the first to the last block.
                std *= (2 * self.c.n_layer) ** -0.5
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)   # small init -> loss starts at ln(V)

    def forward(self, idx, targets=None, cache=None):
        x = self.tok_emb(idx)                            # (B, T) ids -> (B, T, d_model)
        # RoPE angles for the ABSOLUTE positions of these tokens: 0..T-1 normally, but with a
        # cache holding P tokens already, the new tokens sit at P..P+T-1 (Phase 10)
        pos = cache.pos if cache is not None else 0
        assert pos + idx.size(1) <= self.c.block_size, "past the context length (1,024 tokens)"
        cos, sin = self.cos[pos:pos + idx.size(1)], self.sin[pos:pos + idx.size(1)]
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, cache, i)
        if cache is not None:
            cache.pos += idx.size(1)
        logits = self.lm_head(self.norm(x))              # (B, T, vocab): a score for every next token
        loss = None
        if targets is not None:
            # .float(): compute the loss in fp32 even when training in bf16 (more accurate)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())     # tied weight counted once

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.c.block_size:])
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
        return idx


# ------------------------------------------------------------------ checks
def by_hand(c):
    """Parameter count from the formulas, to compare with what PyTorch reports."""
    hidden = 64 * ((int(8 * c.d_model / 3) + 63) // 64)
    emb = c.vocab_size * c.d_model
    attn = 4 * c.d_model * c.d_model                     # qkv (3 d^2) + proj (d^2)
    mlp = 3 * c.d_model * hidden
    norms = 2 * c.d_model
    per_layer = attn + mlp + norms
    return {"embedding (shared with head)": emb, "attention / layer": attn, "SwiGLU / layer": mlp,
            "per layer": per_layer, f"x {c.n_layer} layers": per_layer * c.n_layer,
            "final norm": c.d_model, "total": emb + per_layer * c.n_layer + c.d_model}


def rope_test():
    """RoPE's promise: the q.k score depends only on the DISTANCE between two positions."""
    torch.manual_seed(0)
    hd = 64
    cos, sin = rope_cache(hd, 200)
    q, k = torch.randn(1, 1, 1, hd), torch.randn(1, 1, 1, hd)

    def score(pq, pk):                                   # put q at position pq, k at pk
        qq = apply_rope(q.expand(1, 1, 200, hd), cos, sin)[0, 0, pq]
        kk = apply_rope(k.expand(1, 1, 200, hd), cos, sin)[0, 0, pk]
        return (qq @ kk).item()

    a, b, c_ = score(5, 3), score(105, 103), score(105, 3)
    print(f"  q.k at positions (5, 3): {a:.5f}   (105, 103): {b:.5f}   (105, 3): {c_:.5f}")
    assert abs(a - b) < 1e-4, "RoPE score should depend only on distance"
    print("  same distance -> same score; different distance -> different score  ✓")


if __name__ == "__main__":
    import time
    c = CONFIGS["main"]
    model = GPT(c)
    print("parameter count, by hand:")
    for k, v in by_hand(c).items():
        print(f"  {k:<30} {v:>13,}")
    print(f"  {'PyTorch says':<30} {model.num_params():>13,}")
    print(f"  tiny config: {GPT(CONFIGS['tiny']).num_params():,}")

    print("\nRoPE test:")
    rope_test()

    # Not exactly ln(V): the final RMSNorm makes each vector size ~sqrt(768), so with tied
    # weights of std 0.02 the logits have std 0.02*sqrt(768) = 0.55, adding ~0.55^2/2 = 0.15.
    print("\nloss at initialisation (ln(32768) = 10.397; expect ~10.55, see comment):")
    torch.manual_seed(0)
    x = torch.randint(0, c.vocab_size, (2, 256))
    y = torch.randint(0, c.vocab_size, (2, 256))
    t = time.time()
    logits, loss = model(x, y)
    print(f"  logits {tuple(logits.shape)}, loss {loss.item():.3f}  "
          f"({time.time() - t:.2f} s forward pass on CPU, 2 x 256 tokens)")

    # Measured 2026-12-07: grows 0.020 -> 0.186 over 12 blocks; without the residual scaling
    # in _init it grows 0.020 -> 1.006 (5.4x bigger), so early blocks' signal gets drowned out.
    print("\nresidual stream size per layer at init (std; grows slowly - ~0.19 by the last block):")
    with torch.no_grad():
        h = model.tok_emb(x)
        stds = [h.std().item()]
        for b in model.blocks:
            h = b(h, model.cos, model.sin)
            stds.append(h.std().item())
    print("  " + " ".join(f"{s:.3f}" for s in stds))
