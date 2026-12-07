"""Phase 3.3a: line-level cleaning of web pages (before the document-level quality rules).

    python -m src.clean.lines --build-boilerplate   # count repeated lines on a CC sample
    python -m src.clean.lines --show 48             # before/after for hand-labelled page #48
    python -m src.clean.lines                       # full run -> data/clean/03_lines/

Why: in Common Crawl's text, every menu item is its own line ("Home", "Travail", "×").
Good articles sit inside hundreds of such lines, so judging the whole page by its lines
throws the article away with the menu. Instead we delete the menu-like LINES and keep
the rest. Pages that were nothing but menus end up nearly empty, and the
document-level "too_short" rule removes them in the next stage.

Only Common Crawl is changed; Wikipedia and Gutenberg pass through untouched.
"""
import argparse
import os
import random
import re
from collections import Counter

from src.clean import stage_base

STAGE = "03_lines"
PREV = "02_langid"
BOILERPLATE = "data/clean/boilerplate_lines.txt"

END_PUNCT = (".", "!", "?", '"', "”", "’", "'", ")", ":")
MIN_WORDS = 3
# Lines containing these are almost always site furniture, not content.
BAD_PHRASES = ("cookie", "javascript", "all rights reserved", "privacy policy",
               "terms of use", "terms and conditions", "skip to content", "sign up for our newsletter")
_boiler = None


def key(line):
    """Normalized form for counting repeats: lowercase, single spaces, digits -> 0."""
    return re.sub(r"\d", "0", " ".join(line.lower().split()))


def boilerplate():
    global _boiler
    if _boiler is None:
        _boiler = set(open(BOILERPLATE, encoding="utf-8").read().split("\n")) \
            if os.path.exists(BOILERPLATE) else set()
    return _boiler


def line_reason(line):
    """Why a line is removed, or None to keep it."""
    s = line.strip()
    if not s:
        return None                                     # blank lines keep paragraph breaks
    if s.endswith(("...", "…")):
        return "truncated"                              # "Read more..." teaser snippets
    if not s.endswith(END_PUNCT):
        return "no_end_punct"                           # menus, headings, tags, buttons
    if len(s.split()) < MIN_WORDS:
        return "few_words"                              # "Home.", "Share!", "Yes."
    low = s.lower()
    if any(p in low for p in BAD_PHRASES):
        return "bad_phrase"
    if key(s) in boilerplate():
        return "boilerplate"                            # repeated on many different sites
    return None


def clean_text(text):
    kept = [l for l in text.split("\n") if line_reason(l) is None]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def clean_lines(doc):
    if doc["source"] != "cc":
        return True, None, doc
    before = len(doc["text"])
    doc["text"] = clean_text(doc["text"])
    doc["line_keep_frac"] = round(len(doc["text"]) / max(1, before), 3)
    if not doc["text"]:
        return False, "no_lines_left", doc
    return True, None, doc


# ------------------------------------------------------------ boilerplate list
def build_boilerplate(n_files, min_docs, seed):
    """Lines (that would otherwise be kept) appearing on >= min_docs different pages."""
    rng = random.Random(seed)
    files = [p for src, p in stage_base.stage_inputs(PREV) if src == "cc"]
    counts, n_docs = Counter(), 0
    for p in rng.sample(files, n_files):
        print(f"  counting {os.path.basename(p)}", flush=True)
        for d in stage_base.reservoir(p, 10**9, rng):                 # whole file
            n_docs += 1
            seen = {key(l) for l in d["text"].split("\n")
                    if l.strip().endswith(END_PUNCT) and len(l.split()) >= MIN_WORDS}
            counts.update(seen)                     # set: count each line once per page
    common = [(k, c) for k, c in counts.items() if c >= min_docs]
    common.sort(key=lambda kc: -kc[1])
    with open(BOILERPLATE, "w", encoding="utf-8") as f:
        f.write("\n".join(k for k, _ in common))
    print(f"\n{len(common):,} lines appear on >= {min_docs} of {n_docs:,} pages -> {BOILERPLATE}")
    print("most common 25:")
    for k, c in common[:25]:
        print(f"  {c:>6,}  {k[:100]}")


def show(n):
    import csv
    from src.clean.normalize import normalize_text
    from src.collect.cc_sample import pick_docs
    labels = list(csv.DictReader(open("data/samples/cc_labels.csv", encoding="utf-8")))
    d = pick_docs(len(labels), 0)[n - 1]
    t = normalize_text(d["text"])
    print(f"#{n} [{labels[n - 1]['label']}] {d['url']}\n")
    reasons = Counter()
    for l in t.split("\n"):
        r = line_reason(l)
        reasons[r or "KEPT"] += 1
        print(f"  {'KEEP' if r is None else '  - '} {(r or ''):<13} {l[:100]}")
    print(f"\n{dict(reasons)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build-boilerplate", action="store_true")
    p.add_argument("--files", type=int, default=10)
    p.add_argument("--min-docs", type=int, default=10)
    p.add_argument("--show", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--processes", type=int, default=6)
    a = p.parse_args()
    if a.build_boilerplate:
        build_boilerplate(a.files, a.min_docs, a.seed)
    elif a.show:
        show(a.show)
    else:
        stage_base.run(STAGE, clean_lines, stage_base.stage_inputs(PREV), a.processes)
