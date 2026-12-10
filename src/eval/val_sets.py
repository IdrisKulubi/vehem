"""Phase 8.1: rebuild the validation set split by source.

val_000.bin mixes all three sources (shuffled), so we can't tell which tokens came from where.
But the val docs are chosen by a hash of each doc's id (encode.is_val), so we can find exactly
the same docs again in the clean corpus and tokenize them per source.

    python -m src.eval.val_sets   ->  data/tokens/val_wikipedia.bin, val_gutenberg.bin, val_cc.bin

Check: the three files together must contain exactly as many tokens as val_000.bin.
"""
import glob
import gzip
import json
import os

import numpy as np

from src.eval.common import load_tokenizer
from src.tokenizer.encode import CLEAN, EOT, OUT, is_val


def main():
    tok = load_tokenizer()
    total = 0
    for src in ("wikipedia", "gutenberg", "cc"):
        texts = []
        for p in sorted(glob.glob(f"{CLEAN}/{src}/*.jsonl.gz")):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    if is_val(d["id"]):
                        texts.append(d["text"])
        parts = []
        for enc in tok.encode_batch(texts):
            parts.append(np.asarray([EOT] + enc.ids, dtype=np.uint16))   # same format as shards
        arr = np.concatenate(parts)
        arr.tofile(f"{OUT}/val_{src}.bin")
        total += len(arr)
        print(f"{src}: {len(texts):,} docs, {len(arr):,} tokens", flush=True)
    expected = os.path.getsize(f"{OUT}/val_000.bin") // 2
    print(f"total {total:,} tokens; val_000.bin has {expected:,}")
    assert total == expected, "per-source val sets don't add up to val_000.bin"
    print("OK: per-source val sets match val_000.bin exactly")


if __name__ == "__main__":
    main()
