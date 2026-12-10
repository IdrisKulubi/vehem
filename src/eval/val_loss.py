"""Phase 8.1: average loss (and perplexity) over the WHOLE validation set, overall and per source.

    python -m src.eval.val_loss                       # every token of the 3 per-source files (~4.5 h on CPU)
    python -m src.eval.val_loss --max-tokens 1e6      # quicker: 1M tokens per source, spread over the file

"Overall" = token-weighted average of the 3 sources. They hold exactly the same docs as
val_000.bin (checked in val_sets.py), so evaluating val_000 too would count every token twice.

The training log's "val loss" used only 20 fixed batches (655k tokens). This uses every token.
Windows don't overlap, so the first tokens of each window have little context: that makes the
number slightly worse (higher) than the model's true ability, but it's the standard way.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from src.eval.common import FINAL_CKPT, device_and_threads, load_model

FILES = ["val_wikipedia", "val_gutenberg", "val_cc"]


@torch.inference_mode()
def file_loss(model, path, T, B, max_tokens, device):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    starts = list(range(0, len(data) - 1 - T + 1, T))  # non-overlapping windows of T predictions
    if max_tokens is not None and max_tokens // T < len(starts):
        k = max_tokens // T                            # keep k windows spread evenly over the file,
        starts = [starts[i * len(starts) // k] for i in range(k)]  # not just the first books
    total_loss, total_tok, t0 = 0.0, 0, time.time()
    for i in range(0, len(starts), B):
        w = np.stack([data[s:s + T + 1] for s in starts[i:i + B]]).astype(np.int64)
        x = torch.from_numpy(np.ascontiguousarray(w[:, :-1])).to(device)
        y = torch.from_numpy(np.ascontiguousarray(w[:, 1:])).to(device)   # slice = strided view
        _, loss = model(x, y)                          # mean over B*T tokens
        total_loss += loss.item() * y.numel()          # turn the mean back into a sum
        total_tok += y.numel()
        if (i // B) % 20 == 0:
            rate = total_tok / (time.time() - t0)
            left = (len(starts) * T - total_tok) / rate
            print(f"  {os.path.basename(path)}: {total_tok:,}/{len(starts) * T:,} tokens, "
                  f"loss so far {total_loss / total_tok:.4f}, {rate:,.0f} tok/s, ~{left / 60:.0f} min left",
                  flush=True)
    return total_loss / total_tok, total_tok, len(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=FINAL_CKPT)
    p.add_argument("--max-tokens", type=float, default=None)
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--out", default="runs/phase8_val_loss.json")
    a = p.parse_args()
    device = device_and_threads()
    model, step = load_model(a.ckpt, device)
    T = model.c.block_size
    mt = None if a.max_tokens is None else int(a.max_tokens)
    results = {"ckpt": a.ckpt, "step": step, "T": T, "max_tokens": mt, "sets": {}}
    for name in FILES:
        path = f"data/tokens/{name}.bin"
        if not os.path.exists(path):
            print(f"skip {name}: {path} missing (run python -m src.eval.val_sets)")
            continue
        loss, n, size = file_loss(model, path, T, a.B, mt, device)
        results["sets"][name] = {"loss": round(loss, 4), "ppl": round(math.exp(loss), 2), "tokens": n, "file_tokens": size}
        print(f"{name}: loss {loss:.4f}  perplexity {math.exp(loss):.2f}  ({n:,} tokens)", flush=True)
        json.dump(results, open(a.out, "w"), indent=2)
    sets = results["sets"]
    if len(sets) == len(FILES):
        # weight each source by its share of the real val set (wiki 45%, books 32%, web 23%),
        # not by how many tokens we happened to sample from it
        n = sum(v["file_tokens"] for v in sets.values())
        loss = sum(v["loss"] * v["file_tokens"] for v in sets.values()) / n
        results["overall"] = {"loss": round(loss, 4), "ppl": round(math.exp(loss), 2), "weighted_by_tokens": n}
        print(f"overall: loss {loss:.4f}  perplexity {math.exp(loss):.2f}  (weighted by {n:,} val tokens)")
        json.dump(results, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
