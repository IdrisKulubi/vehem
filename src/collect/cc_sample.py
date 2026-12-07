"""Phase 2.5: pull 50 random English Common Crawl pages for hand-labelling.

    python -m src.collect.cc_sample            # -> data/samples/cc_sample.txt + cc_labels.csv
    python -m src.collect.cc_sample --tally    # count your labels once you've filled them in

Read each page in cc_sample.txt, then write one label per row in cc_labels.csv.
Your labels are the "ground truth" we check every Phase 3 filter against.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import random
from collections import Counter

OUT = "data/samples"
LABELS = {
    "good":        "real prose you'd want the model to learn from (article, blog post, story, how-to)",
    "ok":          "mostly fine but with some junk (menus, cookie text, 'share this') around good text",
    "boilerplate": "mostly navigation / menus / footers / cookie banners, little real text",
    "shop":        "product listing, prices, 'add to cart', catalogue pages",
    "spam":        "SEO keyword stuffing, auto-generated nonsense, link farms",
    "list":        "tables, lists of names/dates/numbers, scores, schedules - not sentences",
    "short":       "too little text to be useful (a few lines)",
    "adult":       "porn, gambling, or other content you'd never want in training",
    "notenglish":  "CC said English but it isn't (or is mostly another language)",
    "other":       "anything else - write a note",
}


def pick_docs(n=50, seed=0):
    """The labelled pages, full text, in label order (same seed -> same pages every time)."""
    rng = random.Random(seed)
    files = sorted(glob.glob("data/extracted/cc/*.jsonl.gz"))
    picked = rng.sample(files, 5)               # 5 random WET files, n/5 pages from each
    docs = []
    for fn in picked:
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            eng = [d for d in map(json.loads, f) if (d["cc_lang"] or "").startswith("eng")]
        docs += rng.sample(eng, n // 5)
    rng.shuffle(docs)
    return docs


def sample(n, seed, max_chars):
    docs = pick_docs(n, seed)

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/cc_sample.txt", "w", encoding="utf-8") as f:
        f.write("LABELS (pick one per page, write it in cc_labels.csv):\n")
        for k, v in LABELS.items():
            f.write(f"  {k:<12} {v}\n")
        f.write("\n")
        for i, d in enumerate(docs, 1):
            text = d["text"]
            cut = f"\n[... cut, {len(text):,} chars total]" if len(text) > max_chars else ""
            f.write(f"{'=' * 80}\n#{i}  {d['url']}\n{'=' * 80}\n{text[:max_chars]}{cut}\n\n")
    with open(f"{OUT}/cc_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "label", "note", "chars", "url"])
        for i, d in enumerate(docs, 1):
            w.writerow([i, "", "", len(d["text"]), d["url"]])
    print(f"wrote {len(docs)} pages to {OUT}/cc_sample.txt and a blank {OUT}/cc_labels.csv")
    for k, v in LABELS.items():
        print(f"  {k:<12} {v}")


def tally():
    rows = list(csv.DictReader(open(f"{OUT}/cc_labels.csv", encoding="utf-8")))
    counts = Counter(r["label"].strip().lower() or "(blank)" for r in rows)
    for label, c in counts.most_common():
        print(f"  {label:<12} {c:>3}  {100 * c / len(rows):5.1f}%")
    bad = [k for k in counts if k not in LABELS and k != "(blank)"]
    if bad:
        print("unknown labels (typo?):", bad)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-chars", type=int, default=2000)
    p.add_argument("--tally", action="store_true")
    a = p.parse_args()
    tally() if a.tally else sample(a.n, a.seed, a.max_chars)
