"""Phase 8.3 'learn by trying': does Vehem memorize text it saw many times?

    python -m src.eval.memorization find    # scan TRAIN docs: count famous passages + pick once-seen ones
    python -m src.eval.memorization test    # give the first half, greedy-complete, compare token by token

Passages:
  famous  hand-picked texts likely to repeat (Bible, Shakespeare, famous openings, licence boilerplate)
  random  sentences drawn from random training docs (expected to appear once)
Counting collapses whitespace: Gutenberg books have hard line breaks mid-sentence. For the test we use
the passage's FIRST REAL occurrence (newlines and all), i.e. exactly what the model read.
Only training docs are counted/used (encode.is_val = False).
"""
import argparse
import glob
import gzip
import hashlib
import json
import random
import re
import time
from multiprocessing import Pool

import torch

from src.eval.common import FINAL_CKPT, device_and_threads, load_model, load_tokenizer
from src.tokenizer.encode import CLEAN, is_val

OUT = "data/eval/memorization_candidates.json"
FAMOUS = [
    "In the beginning God created the heaven and the earth. And the earth was without form, and void; and darkness was upon the face of the deep.",
    "For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him should not perish, but have everlasting life.",
    "The Lord is my shepherd; I shall not want. He maketh me to lie down in green pastures: he leadeth me beside the still waters.",
    "Our Father which art in heaven, Hallowed be thy name. Thy kingdom come. Thy will be done in earth, as it is in heaven.",
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer The slings and arrows of outrageous fortune,",
    "Friends, Romans, countrymen, lend me your ears; I come to bury Caesar, not to praise him.",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief,",
    "Happy families are all alike; every unhappy family is unhappy in its own way.",
    "We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights,",
    "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal.",
    "This eBook is for the use of anyone anywhere in the United States and most other parts of the world at no cost and with almost no restrictions whatsoever.",
    "This article is about the",                                  # Wikipedia hatnote start (very common)
    "The Lord said unto Moses,",
    "And it came to pass, when",
    "All rights reserved. No part of this publication may be reproduced",
]
N_RANDOM_PER_SOURCE = 4


def norm(s):
    return " ".join(s.split())


def train_docs(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if not is_val(d["id"]):
                yield d


def pick_random(seed=0):
    """Sentences of 25-45 words from training docs chosen by a hash, in the first file of each source."""
    rng, picks = random.Random(seed), []
    for src in ("wikipedia", "gutenberg", "cc"):
        f = sorted(glob.glob(f"{CLEAN}/{src}/*.jsonl.gz"))[0]
        got = 0
        for d in train_docs(f):
            if int(hashlib.sha1(d["id"].encode()).hexdigest(), 16) % 97 or got >= N_RANDOM_PER_SOURCE:
                continue
            sents = [s for s in re.split(r"(?<=[.!?])\s+", norm(d["text"])) if 25 <= len(s.split()) <= 45]
            if sents:
                picks.append({"kind": "random", "source": src, "text": rng.choice(sents)})
                got += 1
            if got >= N_RANDOM_PER_SOURCE:
                break
    return picks


def count_file(args):
    path, cands = args
    counts, first = [0] * len(cands), [None] * len(cands)
    pats = [re.compile(r"\s+".join(map(re.escape, c.split()))) for c in cands]
    for d in train_docs(path):
        t = norm(d["text"])
        for i, c in enumerate(cands):
            k = t.count(c)
            if k:
                counts[i] += k
                if first[i] is None:                      # keep the raw text the model actually read
                    m = pats[i].search(d["text"])
                    first[i] = m.group(0) if m else c
    return counts, first


def find():
    t0 = time.time()
    cands = [{"kind": "famous", "source": "?", "text": c} for c in FAMOUS] + pick_random()
    texts = [norm(c["text"]) for c in cands]
    files = sorted(glob.glob(f"{CLEAN}/*/*.jsonl.gz"), key=lambda p: -len(p))   # any order is fine
    totals, first = [0] * len(texts), [None] * len(texts)
    with Pool() as pool:
        for n, (cs, fs) in enumerate(pool.imap_unordered(count_file, [(f, texts) for f in files]), 1):
            for i in range(len(texts)):
                totals[i] += cs[i]
                first[i] = first[i] or fs[i]
            if n % 20 == 0 or n == len(files):
                print(f"  {n}/{len(files)} files ({time.time() - t0:.0f} s)", flush=True)
    for c, k, raw in zip(cands, totals, first):
        c["count"], c["raw"] = k, raw
        print(f"  {k:6,}x  [{c['kind']}/{c['source']}] {c['text'][:70]}")
    json.dump(cands, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


@torch.inference_mode()
def test(ckpt):
    device = device_and_threads()
    model, step = load_model(ckpt, device)
    tok = load_tokenizer()
    rows = []
    for c in json.load(open(OUT, encoding="utf-8")):
        if not c["raw"] or len(c["raw"].split()) < 8:        # not in training data, or too short to split
            continue
        ids = tok.encode(c["raw"]).ids
        half = len(ids) // 2
        prompt, target = ids[:half], ids[half:]
        gen = model.generate(torch.tensor([prompt], device=device), len(target), temperature=1e-6)[0, half:].tolist()
        same = [g == t for g, t in zip(gen, target)]
        prefix = next((i for i, s in enumerate(same) if not s), len(same))   # right until first mistake
        rows.append({**c, "prompt": tok.decode(prompt), "target": tok.decode(target),
                     "generated": tok.decode(gen), "n_target": len(target),
                     "token_acc": round(sum(same) / len(same), 3), "prefix_ok": prefix,
                     "exact": all(same)})
        r = rows[-1]
        print(f"{r['count']:6,}x  acc {r['token_acc']:.2f}  first {prefix:2d}/{len(target):2d} right  "
              f"[{c['kind']}/{c['source']}] {c['text'][:50]}", flush=True)
    out = f"runs/phase8_memorization_step{step}.json"
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    with open(f"eval/memorization_step{step}.md", "w", encoding="utf-8") as f:
        f.write(f"# Memorization test, step {step}\n\nGreedy completion of the second half. "
                "Sorted by how often the passage appears in the training data.\n\n")
        for r in sorted(rows, key=lambda r: -r["count"]):
            f.write(f"## {r['count']:,}x in training data, [{r['kind']}/{r['source']}], "
                    f"token accuracy {r['token_acc']:.0%}, first {r['prefix_ok']}/{r['n_target']} tokens right\n\n"
                    f"- **Prompt:** {r['prompt']!r}\n- **Real:** {r['target']!r}\n- **Vehem:** {r['generated']!r}\n\n")
    print(f"wrote {out} and eval/memorization_step{step}.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["find", "test"])
    p.add_argument("--ckpt", default=FINAL_CKPT)
    a = p.parse_args()
    find() if a.cmd == "find" else test(a.ckpt)
