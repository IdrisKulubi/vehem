"""Phase 4.3: encode the clean corpus into uint16 token shards for training.

    python -m src.tokenizer.encode tokenize    # 1. every doc -> token ids (per input file)
    python -m src.tokenizer.encode shard       # 2. shuffle docs -> data/tokens/train_*.bin + val_000.bin
    python -m src.tokenizer.encode inspect     # 3. decode a random slice: what the model will read

Output format: flat arrays of uint16 token ids, written with numpy .tofile().
Every document is preceded by <|endoftext|> (id 0), so the model learns where texts start/end.

Why two steps? Shuffling needs every document available in random order, but the corpus
(~11B characters) doesn't fit in 16 GB of RAM. So step 1 writes each file's tokens to disk
with a table of where each doc starts; step 2 shuffles that small table and copies each
doc's tokens (via a memory-mapped file) into the shards.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import time

import numpy as np
from tokenizers import Tokenizer

CLEAN = "data/clean/08_pii/kept"
OUT = "data/tokens"
PARTS = f"{OUT}/parts"
TOKENIZER = "tokenizer/tokenizer.json"
EOT = 0                                   # <|endoftext|>
SHARD_TOKENS = 100_000_000                # ~200 MB per shard (2 bytes per token)


def is_val(doc_id):
    """0.5% of docs (by hash of id) form the validation set. Whole docs, so no doc is split
    across train and val. (Uses a different hash than the tokenizer's held-out 1%.)"""
    return int(hashlib.sha1(doc_id.encode()).hexdigest(), 16) % 200 == 0


# ------------------------------------------------------------------ 1. tokenize
def tokenize_file(tok, src, path, batch):
    name = f"{src}__{os.path.basename(path).replace('.jsonl.gz', '')}"
    out_bin, out_idx = f"{PARTS}/{name}.bin", f"{PARTS}/{name}.idx.json"
    if os.path.exists(out_idx):                       # done on an earlier run
        return json.load(open(out_idx))["tokens"]
    lengths, vals, ids_buf, texts = [], [], [], []
    n_tok = 0
    with open(out_bin + ".tmp", "wb") as fb:
        def flush():
            nonlocal n_tok
            for enc in tok.encode_batch(texts):      # Rust, uses all CPU cores
                arr = np.asarray(enc.ids, dtype=np.uint16)
                arr.tofile(fb)
                lengths.append(len(arr))
                n_tok += len(arr)
            texts.clear()

        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                texts.append(d["text"])
                vals.append(is_val(d["id"]))
                if len(texts) == batch:
                    flush()
        if texts:
            flush()
    os.replace(out_bin + ".tmp", out_bin)
    json.dump({"source": src, "tokens": n_tok, "lengths": lengths, "val": vals}, open(out_idx, "w"))
    return n_tok


def tokenize():
    tok = Tokenizer.from_file(TOKENIZER)
    assert tok.get_vocab_size() <= 2 ** 16 and tok.token_to_id("<|endoftext|>") == EOT
    os.makedirs(PARTS, exist_ok=True)
    t0, total = time.time(), 0
    files = [(s, p) for s in ("wikipedia", "gutenberg", "cc")
             for p in sorted(glob.glob(f"{CLEAN}/{s}/*.jsonl.gz"))]
    for i, (src, p) in enumerate(files, 1):
        # books are huge: smaller batches keep memory in check
        n = tokenize_file(tok, src, p, batch=50 if src == "gutenberg" else 1000)
        total += n
        print(f"  [{i}/{len(files)}] {src}/{os.path.basename(p)}: {n:,} tokens "
              f"(total {total / 1e9:.2f}B, {time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------ 2. shard
def shard(seed):
    # The table of contents: one entry per doc = (part file, start offset, length, source)
    parts, docs = [], {"train": [], "val": []}
    per_source = {}
    for idx_path in sorted(glob.glob(f"{PARTS}/*.idx.json")):
        meta = json.load(open(idx_path))
        part = len(parts)
        parts.append(np.memmap(idx_path.replace(".idx.json", ".bin"), dtype=np.uint16, mode="r"))
        start = 0
        for n, v in zip(meta["lengths"], meta["val"]):
            docs["val" if v else "train"].append((part, start, n))
            s = per_source.setdefault(meta["source"], {"train_docs": 0, "train_tokens": 0,
                                                       "val_docs": 0, "val_tokens": 0})
            s[("val" if v else "train") + "_docs"] += 1
            s[("val" if v else "train") + "_tokens"] += n + 1          # +1 for <|endoftext|>
            start += n
        assert start == len(parts[-1]), f"index/length mismatch in {idx_path}"

    rng = random.Random(seed)
    for split, items in docs.items():
        rng.shuffle(items)                           # mix sources: never all-Wikipedia shards
        shard_i, buf, buf_n, written = 0, [], 0, 0

        def write():
            nonlocal shard_i, buf, buf_n
            arr = np.concatenate(buf)
            arr.tofile(f"{OUT}/{split}_{shard_i:03d}.bin")
            print(f"  {split}_{shard_i:03d}.bin  {len(arr):,} tokens", flush=True)
            shard_i, buf, buf_n = shard_i + 1, [], 0

        eot = np.array([EOT], dtype=np.uint16)
        for part, start, n in items:
            buf += [eot, parts[part][start:start + n]]
            buf_n += n + 1
            written += n + 1
            if buf_n >= SHARD_TOKENS and split == "train":
                write()
        if buf:
            write()
        print(f"{split}: {len(items):,} docs, {written:,} tokens", flush=True)

    stats = {"seed": seed, "shard_tokens": SHARD_TOKENS, "sources": per_source,
             "train_tokens": sum(s["train_tokens"] for s in per_source.values()),
             "val_tokens": sum(s["val_tokens"] for s in per_source.values())}
    json.dump(stats, open("runs/phase4_shards.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


# ------------------------------------------------------------------ 3. inspect
def inspect(n=1000, seed=None):
    tok = Tokenizer.from_file(TOKENIZER)
    rng = random.Random(seed)
    path = rng.choice(sorted(glob.glob(f"{OUT}/train_*.bin")))
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    i = rng.randrange(len(arr) - n)
    ids = arr[i:i + n].tolist()
    print(f"{path}: {len(arr):,} tokens; slice [{i:,}:{i + n:,}], max id {arr.max()}, "
          f"<|endoftext|> in slice: {ids.count(EOT)}\n")
    # skip_special_tokens=False so the document boundaries are visible
    print(tok.decode(ids, skip_special_tokens=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["tokenize", "shard", "inspect"])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"tokenize": tokenize, "shard": lambda: shard(a.seed), "inspect": lambda: inspect(seed=None)}[a.step]()
