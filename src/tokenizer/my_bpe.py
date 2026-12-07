"""Phase 4.1: Byte-Pair Encoding written by hand, to see how a tokenizer is learned.

    python -m src.tokenizer.my_bpe                 # train on ~1 MB of clean data, report
    python -m src.tokenizer.my_bpe --no-regex      # same, without the GPT-4 pre-split

BPE in one sentence: start with the 256 possible bytes as tokens, then repeatedly find the
most frequent pair of neighbouring tokens and merge it into a new token, until the
vocabulary is the size you want. The production tokenizer (Phase 4.2) does exactly this,
just in Rust and on 1-2 GB of text.
"""
import argparse
import gzip
import json
import random
import time
from collections import Counter

import regex

# GPT-4's pre-split: cut text into words, numbers (max 3 digits), punctuation runs and
# whitespace BEFORE BPE, so merges never cross those boundaries ("dog." can't become a token).
GPT4_PAT = regex.compile(r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")


def get_stats(chunks):
    """Count neighbouring pairs. chunks = {tuple_of_ids: how many times that chunk occurs}."""
    counts = Counter()
    for ids, freq in chunks.items():
        for pair in zip(ids, ids[1:]):
            counts[pair] += freq
    return counts


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class MyBPE:
    def __init__(self, use_regex=True):
        self.use_regex = use_regex
        self.merges = {}                                   # (a, b) -> new id, in learning order
        self.vocab = {i: bytes([i]) for i in range(256)}   # id -> the bytes it stands for

    def _split(self, text):
        return GPT4_PAT.findall(text) if self.use_regex else [text]

    def train(self, text, vocab_size, verbose=False):
        # Identical chunks (e.g. " the") are stored once with a count: much faster than
        # working on one long list, and it gives the same result.
        chunks = Counter(tuple(c.encode("utf-8")) for c in self._split(text))
        for new_id in range(256, vocab_size):
            stats = get_stats(chunks)
            if not stats:
                break
            pair = max(stats, key=lambda p: (stats[p], -p[0], -p[1]))   # ties: lowest ids
            chunks = Counter({merge(ids, pair, new_id): f for ids, f in chunks.items()})
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (new_id - 255) % 100 == 0:
                print(f"  merge {new_id - 255}: {self.vocab[new_id]!r} ({stats[pair]:,} times)")

    def _encode_chunk(self, ids):
        while len(ids) >= 2:
            # apply the merge that was LEARNED FIRST among the pairs present (lowest new id)
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return list(ids)

    def encode(self, text):
        out = []
        for c in self._split(text):
            out += self._encode_chunk(tuple(c.encode("utf-8")))
        return out

    def decode(self, ids):
        # errors="replace": a token can end in the middle of a multi-byte character
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def show(self, ids):
        return "|".join(self.vocab[i].decode("utf-8", errors="replace") for i in ids)


# ------------------------------------------------------------ experiment
def sample_text(n_bytes, seed=0):
    """~n_bytes of clean text, mixed like the corpus (by tokens: ~48% wiki, 27% books, 25% web)."""
    import glob
    rng = random.Random(seed)
    share = {"wikipedia": 0.48, "gutenberg": 0.27, "cc": 0.25}
    parts = []
    for src, s in share.items():
        files = sorted(glob.glob(f"data/clean/08_pii/kept/{src}/*.jsonl.gz"))
        budget, got = int(n_bytes * s), []
        with gzip.open(rng.choice(files), "rt", encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)["text"]
                if src == "gutenberg":                     # one book is huge: take a slice
                    start = rng.randrange(max(1, len(t) - budget))
                    t = t[start:start + budget]
                got.append(t)
                budget -= len(t.encode("utf-8"))
                if budget <= 0:
                    break
        parts += got
    rng.shuffle(parts)
    return "\n\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mb", type=float, default=1.0)
    p.add_argument("--vocab", type=int, default=1000)
    p.add_argument("--no-regex", action="store_true")
    a = p.parse_args()

    text = sample_text(int(a.mb * 1e6))
    bpe = MyBPE(use_regex=not a.no_regex)
    print(f"training on {len(text.encode()):,} bytes, vocab {a.vocab}, "
          f"regex pre-split {'ON' if bpe.use_regex else 'OFF'}")
    t = time.time()
    bpe.train(text, a.vocab, verbose=True)
    print(f"trained in {time.time() - t:.0f} s\n")

    first = [bpe.vocab[i] for i in range(256, 306)]
    print("first 50 merges:", " ".join(repr(b.decode('utf-8', 'replace')) for b in first))
    longest = sorted(bpe.vocab.values(), key=len, reverse=True)[:20]
    print("longest tokens: ", " ".join(repr(b.decode('utf-8', 'replace')) for b in longest))
    junk = [b.decode("utf-8", "replace") for b in bpe.vocab.values()
            if len(b) > 2 and any(c in b for c in b".,;:") and any(c.isalpha() for c in b.decode('utf-8', 'replace'))]
    print(f"tokens mixing letters and punctuation: {len(junk)}  e.g. {junk[:12]}")

    print("\nhow text gets split:")
    for s in ["127 + 677 = 804", " strawberry", "The <EMAIL> and <PHONE>.", "Habari yako?"]:
        ids = bpe.encode(s)
        print(f"  {s!r:<30} {len(ids):>3} tokens  {bpe.show(ids)}")

    tests = ["hello world", "naïve café 🍓🚀", "Habari yako, rafiki?", "机器学习很有趣", "  spaces\n\ttabs  "]
    rng = random.Random(1)
    tests += ["".join(chr(rng.randrange(32, 0x2FFF)) for _ in range(30)) for _ in range(1000)]
    ok = sum(bpe.decode(bpe.encode(s)) == s for s in tests)
    print(f"\nround trip decode(encode(s)) == s: {ok}/{len(tests)} strings (incl. emoji, Swahili, Chinese, random unicode)")

    sample = text[:200_000]
    t = time.time()
    ids = bpe.encode(sample)
    dt = time.time() - t
    print(f"encode speed: {len(sample) / dt / 1e3:.0f} K chars/s  ->  10 MB would take ~{1e7 / (len(sample) / dt):.0f} s; "
          f"{len(sample) / len(ids):.2f} chars per token")


if __name__ == "__main__":
    main()
