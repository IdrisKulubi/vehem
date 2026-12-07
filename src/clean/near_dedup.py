"""Phase 3.6: near-duplicate removal with MinHash LSH (Common Crawl only).

    python -m src.clean.near_dedup signatures   # 1. MinHash signature per doc (parallel)
    python -m src.clean.near_dedup find         # 2. LSH: which docs copy an earlier doc
    python -m src.clean.near_dedup apply        # 3. drop them -> data/clean/07_near_dedup/
    python -m src.clean.near_dedup pairs        # show some flagged pairs side by side

The web is full of near-copies: the same article with a different date, footer or ad.
Exact hashing misses them. Idea:
  * A doc = the SET of its 5-word phrases ("shingles").
  * Similarity of two docs = Jaccard = |shared shingles| / |all shingles|.
  * MinHash squeezes each set into 128 numbers so that "how many of the 128 match"
    estimates the Jaccard similarity - without comparing the sets themselves.
  * LSH splits the 128 numbers into bands and buckets docs by band, so we only compare
    docs that share a bucket (likely >= 0.8 similar) instead of every pair (~266 billion).

Wikipedia and Gutenberg are skipped: they have very few near-duplicates, and leaving them
out keeps the index small enough for 16 GB of RAM.
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
from datasketch import LeanMinHash, MinHash, MinHashLSH

from src.clean import stage_base

STAGE = "07_near_dedup"
PREV = "06_exact_dedup"
WORK = f"{stage_base.CLEAN}/{STAGE}_work"
NUM_PERM, SHINGLE, THRESHOLD, SEED = 128, 5, 0.8, 1
SCHEME = MinHash(num_perm=1, seed=SEED).scheme   # datasketch >= 2.0 needs this to rebuild sigs


def shingles(text, n=SHINGLE):
    w = text.lower().split()
    return {" ".join(w[i:i + n]).encode("utf-8") for i in range(max(1, len(w) - n + 1))}


def signature(text):
    m = MinHash(num_perm=NUM_PERM, seed=SEED)
    m.update_batch(list(shingles(text)))
    return m.hashvalues


def lean(hashvalues):
    """Rebuild a (read-only) MinHash from saved numbers."""
    return LeanMinHash(seed=SEED, hashvalues=hashvalues, scheme=SCHEME)


# ---------------------------------------------------------------- 1. signatures
def _sign_file(path):
    out = f"{WORK}/sigs/{os.path.basename(path)}.npz"
    if os.path.exists(out):
        return out
    ids, sigs = [], []
    for d in _read(path):
        ids.append(d["id"])
        sigs.append(signature(d["text"]))
    np.savez(out + ".tmp.npz", ids=np.array(ids), sigs=np.array(sigs, dtype=np.uint64))
    os.replace(out + ".tmp.npz", out)
    return out


def _read(path):
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def cc_files():
    return [p for src, p in stage_base.stage_inputs(PREV) if src == "cc"]


def signatures(processes):
    os.makedirs(f"{WORK}/sigs", exist_ok=True)
    files = cc_files()
    with Pool(processes) as pool:
        for i, out in enumerate(pool.imap_unordered(_sign_file, files), 1):
            print(f"  [{i}/{len(files)}] {os.path.basename(out)}", flush=True)


# ---------------------------------------------------------------- 2. find
def find():
    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    print(f"LSH: {lsh.b} bands x {lsh.r} rows", flush=True)
    dups, n = {}, 0
    for path in cc_files():                         # fixed order: first copy wins
        z = np.load(f"{WORK}/sigs/{os.path.basename(path)}.npz")
        for doc_id, hv in zip(z["ids"], z["sigs"]):
            m = lean(hv)
            hits = lsh.query(m)
            if hits:
                dups[str(doc_id)] = hits[0]         # remember one doc it duplicates
            else:
                lsh.insert(str(doc_id), m)
            n += 1
        print(f"  {os.path.basename(path)}: {n:,} docs seen, {len(dups):,} near-dups", flush=True)
    json.dump(dups, open(f"{WORK}/dups.json", "w"))
    print(f"\n{len(dups):,} of {n:,} CC docs ({len(dups) / n:.1%}) are near-duplicates "
          f"(Jaccard >= ~{THRESHOLD}) -> {WORK}/dups.json")


# ---------------------------------------------------------------- 3. apply
_dups = None


def near_dedup(doc):
    global _dups
    if _dups is None:
        _dups = json.load(open(f"{WORK}/dups.json"))
    if doc["source"] == "cc" and doc["id"] in _dups:
        return False, f"near_dup:{_dups[doc['id']]}", doc
    return True, None, doc


# ---------------------------------------------------------------- look at pairs
def pairs(k=8):
    import random
    dups = json.load(open(f"{WORK}/dups.json"))
    rng = random.Random(0)
    pick = dict(rng.sample(sorted(dups.items()), min(k, len(dups))))
    want = set(pick) | set(pick.values())
    docs = {}
    for path in cc_files():
        for d in _read(path):
            if d["id"] in want:
                docs[d["id"]] = d
        if len(docs) == len(want):
            break
    out = "data/samples/near_dup_pairs.txt"
    with open(out, "w", encoding="utf-8") as f:
        for a, b in pick.items():
            da, db = docs[a], docs[b]
            sa, sb = shingles(da["text"]), shingles(db["text"])
            true_j = len(sa & sb) / len(sa | sb)
            est_j = lean(signature(da["text"])).jaccard(lean(signature(db["text"])))
            f.write(f"{'#' * 80}\ntrue Jaccard {true_j:.2f}   MinHash estimate {est_j:.2f}\n"
                    f"KEPT    {db['url']}\nDROPPED {da['url']}\n{'-' * 80}\n"
                    f"KEPT:\n{db['text'][:700]}\n{'-' * 80}\nDROPPED:\n{da['text'][:700]}\n\n")
            print(f"true {true_j:.2f}  est {est_j:.2f}  {da['url'][:60]}  ~  {db['url'][:60]}")
    print(f"\nside-by-side text: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["signatures", "find", "apply", "pairs"])
    p.add_argument("--processes", type=int, default=6)
    a = p.parse_args()
    if a.step == "signatures":
        signatures(a.processes)
    elif a.step == "find":
        find()
    elif a.step == "apply":
        stage_base.run(STAGE, near_dedup, stage_base.stage_inputs(PREV), a.processes)
    else:
        pairs()
