"""Phase 1.4 experiment: hand-written attention vs PyTorch's scaled_dot_product_attention.

    python -m src.warmup.check_attention

1. Same inputs -> both versions should give the same output (to ~1e-5).
2. Time both.
3. Show what removing the 1/sqrt(head_size) scaling does to the softmax at init.
"""
import time
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, H, T, hs = 4, 6, 256, 64          # batch, heads, context, head size (the "full" preset)
q, k, v = (torch.randn(B, H, T, hs) for _ in range(3))
mask = torch.tril(torch.ones(T, T)) == 0


def manual(q, k, v, scale=True):
    wei = q @ k.transpose(-2, -1)
    if scale:
        wei = wei * hs ** -0.5
    wei = wei.masked_fill(mask, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    return wei @ v, wei


def fused(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


# 1. Equality
out_m, _ = manual(q, k, v)
out_f = fused(q, k, v)
diff = (out_m - out_f).abs().max().item()
print(f"[1] max |manual - sdpa| = {diff:.2e}   -> {'SAME' if diff < 1e-5 else 'DIFFERENT'}")

# 2. Timing
def bench(fn, n=20):
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000

t_m = bench(lambda: manual(q, k, v))
t_f = bench(lambda: fused(q, k, v))
print(f"[2] manual {t_m:.1f} ms   sdpa {t_f:.1f} ms   speed-up x{t_m / t_f:.1f}  (CPU; on GPU the gap is bigger)")

# 3. Scaling
_, w_scaled = manual(q, k, v, scale=True)
_, w_raw = manual(q, k, v, scale=False)
last = T - 1   # last row: may attend to all 256 positions
print(f"[3] raw scores std: scaled {(q @ k.transpose(-2, -1) * hs ** -0.5).std():.2f}"
      f"   unscaled {(q @ k.transpose(-2, -1)).std():.2f}")
print(f"    biggest attention weight in last row (uniform would be {1/T:.4f}):")
print(f"      scaled   {w_scaled[0, 0, last].max():.4f}")
print(f"      unscaled {w_raw[0, 0, last].max():.4f}   <- nearly one-hot: attends to a single token")
