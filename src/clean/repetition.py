"""Phase 3.4: repetition filters (Gopher paper, App. A1.1).

    python -m src.clean.repetition --labels        # your 50 hand-labelled pages
    python -m src.clean.repetition --sample 4000   # per-rule report + examples per source
    python -m src.clean.repetition                 # full run -> data/clean/05_repetition/

Catches documents that say the same thing over and over: keyword spam, auto-generated
pages, scraped tables, and text that loops. Three measures:

  dup_lines   share of lines that are a copy of an earlier line in the same doc
  top_2gram   share of characters taken by the single most common word pair
  dup_5gram   share of characters inside 5-word phrases that already appeared earlier
"""
import argparse
import csv
import os
import random
from collections import Counter, defaultdict

from src.clean import stage_base

STAGE = "05_repetition"
PREV = "04_quality"
LIMITS = {"dup_lines": 0.30, "top_2gram": 0.20, "dup_5gram": 0.15}


def dup_lines_frac(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return 0.0
    seen, dups = set(), 0
    for l in lines:
        if l in seen:
            dups += 1                     # 2nd, 3rd ... copies count; the first one doesn't
        seen.add(l)
    return dups / len(lines)


def top_ngram_frac(words, n=2):
    """Characters covered by the most frequent n-gram / all word characters."""
    total = sum(map(len, words))
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    if not grams or total == 0:
        return 0.0
    gram, count = grams.most_common(1)[0]
    if count < 2:
        return 0.0
    return min(1.0, count * sum(map(len, gram)) / total)


def dup_ngram_frac(words, n=5):
    """Characters of words inside an n-gram that already appeared earlier in the doc."""
    total = sum(map(len, words))
    if len(words) < n or total == 0:
        return 0.0
    seen, covered = set(), [False] * len(words)
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        if g in seen:
            for j in range(i, i + n):
                covered[j] = True
        seen.add(g)
    return sum(len(w) for w, c in zip(words, covered) if c) / total


def measures(text):
    words = text.lower().split()
    return {"dup_lines": dup_lines_frac(text),
            "top_2gram": top_ngram_frac(words, 2),
            "dup_5gram": dup_ngram_frac(words, 5)}


def failed(m):
    return [r for r, limit in LIMITS.items() if m[r] > limit]


def repetition(doc):
    # Web only. On samples, Wikipedia drops were false alarms (short articles that repeat
    # their own long title, e.g. "NAACP Image Award for Outstanding ...") and Gutenberg
    # drops were mostly plays (speaker names repeat), children's books and hearings -
    # repetition there is the writing style, not spam.
    if doc["source"] != "cc":
        return True, None, doc
    fails = failed(measures(doc["text"]))
    return (False, fails[0], doc) if fails else (True, None, doc)


# ------------------------------------------------------------ checks
def check_labels():
    from src.clean.lines import clean_text
    from src.clean.normalize import normalize_text
    from src.clean.quality import failed_rules, features
    from src.collect.cc_sample import pick_docs
    labels = list(csv.DictReader(open("data/samples/cc_labels.csv", encoding="utf-8")))
    docs = pick_docs(len(labels), 0)
    print(f"{'#':>3} {'label':<12} {'dup_lines':>9} {'top_2gram':>9} {'dup_5gram':>9}  result")
    for d, l in zip(docs, labels):
        t = clean_text(normalize_text(d["text"]))
        if failed_rules(features(t), "cc"):
            continue                                   # already gone in an earlier stage
        m = measures(t)
        fails = failed(m)
        print(f"{l['n']:>3} {l['label']:<12} {m['dup_lines']:>9.2f} {m['top_2gram']:>9.2f} "
              f"{m['dup_5gram']:>9.2f}  {','.join(fails) or 'KEPT'}")


def sample(n, seed):
    rng = random.Random(seed)
    files = defaultdict(list)
    for src, p in stage_base.stage_inputs(PREV):
        files[src].append(p)
    plan = {"cc": 8, "wikipedia": 2, "gutenberg": 1}
    out = open("data/samples/repetition_examples.txt", "w", encoding="utf-8")
    for src, n_files in plan.items():
        docs = []
        for p in rng.sample(files[src], n_files):
            docs += stage_base.reservoir(p, n // n_files, rng)
        first, any_, dropped = Counter(), Counter(), defaultdict(list)
        for d in docs:
            m = measures(d["text"])
            fails = failed(m)
            any_.update(fails)
            if fails:
                first[fails[0]] += 1
                dropped[fails[0]].append((d, m))
        kept = len(docs) - sum(first.values())
        print(f"\n{src}: kept {kept}/{len(docs)} ({kept / len(docs):.1%})")
        for r in LIMITS:
            print(f"  {r:<10} drops {first[r]:>5}   fails (any) {any_[r]:>5}")
        for r, ds in dropped.items():
            for d, m in rng.sample(ds, min(5, len(ds))):
                ms = " ".join(f"{k}={v:.2f}" for k, v in m.items())
                out.write(f"{'=' * 80}\n[{src}] dropped by {r} ({ms})  "
                          f"{d.get('url') or d.get('title')}\n{'=' * 80}\n{d['text'][:1200]}\n\n")
    out.close()
    print("\nexamples: data/samples/repetition_examples.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", action="store_true")
    p.add_argument("--sample", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--processes", type=int, default=6)
    a = p.parse_args()
    if a.labels:
        check_labels()
    elif a.sample:
        sample(a.sample, a.seed)
    else:
        stage_base.run(STAGE, repetition, stage_base.stage_inputs(PREV), a.processes)
