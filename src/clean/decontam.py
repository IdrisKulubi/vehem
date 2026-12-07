"""Phase 3.8: decontamination - does any HellaSwag validation text appear in my training corpus?

    python -m src.clean.decontam scan          # every clean doc vs HellaSwag 13-grams -> matches.jsonl
    python -m src.clean.decontam show [--n 20] # read the matches with their surrounding words

Why: Phase 8 scores the model on HellaSwag. If a HellaSwag question (and worse, its answer) is in
the training data, the model can score well by memory, not understanding - the score would lie.

Method (the GPT-3 paper's): an "overlap" is any run of 13 consecutive words shared by a training
doc and a HellaSwag example. 13 words is long enough that a shared run is almost never chance,
short enough to catch a copied passage with small edits around it.
  * Both sides are normalised the same way: lowercase, keep only letters/digits as words, so
    punctuation or spacing differences don't hide a copy.
  * HellaSwag's WikiHow contexts contain markers like "[header]", "[title]", "[step]" that the
    original web pages don't have. They're removed first, or they'd break every 13-word run.
  * Text checked per example = context + the correct ending (the guide asks for contexts; adding
    the answer also catches the worst leak: question AND answer in training).
  * This only logs. Removing docs means re-tokenizing and re-sharding (~45 min), so first I look
    at what matched and decide.
Result: 9 docs matched, covering 3 HellaSwag examples. All were shared quotes (1 Peter 3:15) or
stock phrases, so the docs were kept and the examples saved as "flagged_examples" in SUMMARY.
Phase 8 must report HellaSwag accuracy on all examples and on the unflagged ones.
"""
import argparse
import glob
import gzip
import json
import os
import re
import time
from multiprocessing import Pool

import pandas as pd

CLEAN = "data/clean/08_pii/kept"
HS = "data/eval/hellaswag/validation.parquet"
OUT = "data/eval/hellaswag/matches.jsonl"
SUMMARY = "runs/phase3_decontam.json"
N = 13

MARKER = re.compile(r"\[[a-z]+\]")        # [header] [title] [step] [substeps] ...
WORD = re.compile(r"[a-z0-9]+")


def words(text):
    return WORD.findall(MARKER.sub(" ", text.lower()))


def ngrams(ws):
    # zip of 13 shifted views = every 13-word window, built in C (fast; no Python loop)
    return zip(*(ws[k:] for k in range(N)))


def hellaswag_targets():
    """{13-gram tuple: HellaSwag example index} for context + correct ending."""
    df = pd.read_parquet(HS)
    targets, short = {}, 0
    for ind, ctx, endings, label in zip(df["ind"], df["ctx"], df["endings"], df["label"]):
        ws = words(ctx + " " + endings[int(label)])
        if len(ws) < N:
            short += 1                      # too short to have any 13-gram: can't be checked
        for g in ngrams(ws):
            targets[g] = int(ind)
    return targets, short, len(df)


TARGETS = None


def _init():
    global TARGETS                          # each worker builds its own copy (Windows: spawn)
    TARGETS, _, _ = hellaswag_targets()


def scan_file(path):
    src = path.replace("\\", "/").split("/")[-2]
    keys = TARGETS.keys()
    n_docs, n_words, hits = 0, 0, []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            ws = words(d["text"])
            n_docs += 1
            n_words += len(ws)
            found = keys & set(ngrams(ws))          # set intersection, also in C
            if found:
                examples = sorted({TARGETS[g] for g in found})
                hits.append({"id": d["id"], "source": src, "file": os.path.basename(path),
                             "n_ngrams": len(found), "examples": examples,
                             "ngram": " ".join(next(iter(found)))})
    return src, n_docs, n_words, hits


def scan(processes):
    targets, short, n_ex = hellaswag_targets()
    print(f"HellaSwag: {n_ex:,} examples, {len(targets):,} distinct 13-grams, "
          f"{short:,} examples too short to check", flush=True)
    files = sorted(glob.glob(f"{CLEAN}/*/*.jsonl.gz"), key=os.path.getsize, reverse=True)
    t0, per_src, all_hits = time.time(), {}, []
    with Pool(processes, initializer=_init) as pool:
        for i, (src, nd, nw, hits) in enumerate(pool.imap_unordered(scan_file, files), 1):
            s = per_src.setdefault(src, {"docs": 0, "words": 0, "docs_matched": 0})
            s["docs"] += nd
            s["words"] += nw
            s["docs_matched"] += len(hits)
            all_hits += hits
            if i % 20 == 0 or i == len(files):
                print(f"  [{i}/{len(files)}] {len(all_hits)} docs matched so far "
                      f"({time.time() - t0:.0f} s)", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for h in all_hits:
            f.write(json.dumps(h) + "\n")
    examples = sorted({e for h in all_hits for e in h["examples"]})
    summary = {"ngram": N, "hellaswag_examples": n_ex, "too_short": short,
               "target_ngrams": len(targets), "sources": per_src,
               "docs_matched": len(all_hits), "examples_matched": len(examples),
               # Decision (2026-12-07): every match was a shared quotation/stock phrase, so the
               # docs stay in training. Phase 8 reports HellaSwag on all examples AND without these.
               "flagged_examples": examples,
               "seconds": round(time.time() - t0)}
    json.dump(summary, open(SUMMARY, "w"), indent=2)
    print(json.dumps(summary, indent=2))


def show(n):
    """Print each matched doc's overlap with ~25 words either side, next to the HellaSwag text."""
    df = pd.read_parquet(HS).set_index("ind")
    hits = [json.loads(l) for l in open(OUT, encoding="utf-8")][:n]
    by_file = {}
    for h in hits:
        by_file.setdefault((h["source"], h["file"]), {})[h["id"]] = h
    for (src, fname), want in by_file.items():
        with gzip.open(f"{CLEAN}/{src}/{fname}", "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] not in want:
                    continue
                h = want[d["id"]]
                ws, g = words(d["text"]), h["ngram"].split()
                i = next(i for i in range(len(ws)) if ws[i:i + N] == g)
                ex = df.loc[h["examples"][0]]
                print(f"=== {src} {d['id']}  ({h['n_ngrams']} shared 13-grams, "
                      f"HellaSwag examples {h['examples'][:5]})")
                print("  training doc: ..." + " ".join(ws[max(0, i - 25):i + N + 25]) + "...")
                print("  hellaswag   : " + ex["ctx"] + " || " + ex["endings"][int(ex["label"])] + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["scan", "show"])
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--n", type=int, default=20)
    a = p.parse_args()
    scan(a.processes) if a.step == "scan" else show(a.n)
