"""Phase 3.3: heuristic quality filters (adapted from DeepMind's Gopher paper, App. A1.1).

    python -m src.clean.quality --labels          # test the rules on your 50 hand-labelled pages
    python -m src.clean.quality --sample 1000     # per-rule report + examples on a sample
    python -m src.clean.quality                   # full run -> data/clean/04_quality/

A document is dropped by the FIRST rule it fails; the reason is that rule's name.
Some rules only apply to some sources (see RULES_FOR) - book and encyclopedia text
has a different shape from web pages.

Runs AFTER line cleaning (src/clean/lines.py), which already removed web lines that
don't end in punctuation - so the Gopher "lines ending in punctuation" rule is off.
(Before line cleaning it dropped all 9 of the 50 hand-labelled "good" pages.)
"""
import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

from src.clean import stage_base

STAGE = "04_quality"
PREV = "03_lines"

STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}
BULLETS = ("•", "-", "*", "·", "▪", "‣", "◦", "–")
END_PUNCT = (".", "!", "?", '"', "”", "'", "’", ")")
HAS_LETTER = re.compile(r"[^\W\d_]")     # any letter, in any script

# Which rules apply to which source. Order = the order they are checked.
ALL = ["too_short", "too_long", "word_length", "symbols", "bullets", "ellipsis",
       "alpha_words", "stop_words", "line_punct"]
RULES_FOR = {
    # web: line cleaning already kept only lines ending in punctuation
    "cc": [r for r in ALL if r != "line_punct"],
    # books: many novels are > 100k words; poetry and plays don't end lines with "."
    "gutenberg": [r for r in ALL if r not in ("too_long", "line_punct")],
    # Wikipedia articles are full of list lines and headings without "."
    "wikipedia": [r for r in ALL if r != "line_punct"],
}


def features(text):
    """Every number the rules need, computed once."""
    words = text.split()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    n_w, n_l = max(1, len(words)), max(1, len(lines))
    lower = {w.strip(".,;:!?\"'()[]").lower() for w in words}
    return {
        "words": len(words),
        "mean_word_len": sum(map(len, words)) / n_w,
        "symbol_ratio": (text.count("#") + text.count("...") + text.count("…")) / n_w,
        "bullet_frac": sum(l.startswith(BULLETS) for l in lines) / n_l,
        "ellipsis_frac": sum(l.endswith(("...", "…")) for l in lines) / n_l,
        "alpha_frac": sum(bool(HAS_LETTER.search(w)) for w in words) / n_w,
        "stop_words": len(STOP_WORDS & lower),
        "punct_frac": sum(l.endswith(END_PUNCT) for l in lines) / n_l,
    }


def failed_rules(f, source):
    """All rules this document fails (in check order)."""
    fails = {
        "too_short": f["words"] < 50,
        "too_long": f["words"] > 100_000,
        "word_length": not 3 <= f["mean_word_len"] <= 10,
        "symbols": f["symbol_ratio"] > 0.1,
        "bullets": f["bullet_frac"] > 0.9,
        "ellipsis": f["ellipsis_frac"] > 0.3,
        "alpha_words": f["alpha_frac"] < 0.8,
        "stop_words": f["stop_words"] < 2,
        "line_punct": f["punct_frac"] < 0.3,
    }
    return [r for r in RULES_FOR[source] if fails[r]]


def quality(doc):
    fails = failed_rules(features(doc["text"]), doc["source"])
    return (False, fails[0], doc) if fails else (True, None, doc)


# ------------------------------------------------------------ check vs hand labels
def check_labels():
    from src.clean.lines import clean_text
    from src.clean.normalize import normalize_text
    from src.collect.cc_sample import pick_docs
    labels = list(csv.DictReader(open("data/samples/cc_labels.csv", encoding="utf-8")))
    docs = pick_docs(len(labels), 0)
    assert all(d["url"] == l["url"] for d, l in zip(docs, labels)), "labels don't match sample"

    table = defaultdict(Counter)          # label -> {"kept": n, "<rule>": n}
    rows = []
    for d, l in zip(docs, labels):
        f = features(clean_text(normalize_text(d["text"])))    # same steps as the pipeline
        fails = failed_rules(f, "cc")
        table[l["label"]][fails[0] if fails else "kept"] += 1
        rows.append((l["n"], l["label"], ",".join(fails) or "KEPT", f))

    print(f"{'#':>3} {'your label':<12} {'rules failed':<35} words stop punct alpha")
    for n, lab, fails, f in rows:
        print(f"{n:>3} {lab:<12} {fails:<35} {f['words']:>5} {f['stop_words']:>4} "
              f"{f['punct_frac']:>5.2f} {f['alpha_frac']:>5.2f}")
    print("\nyour label -> what the rules did")
    for lab in ("good", "ok", "short", "boilerplate", "list", "shop", "spam", "adult", "notenglish"):
        if lab in table:
            c = table[lab]
            print(f"  {lab:<12} kept {c['kept']}/{sum(c.values())}   dropped by: "
                  f"{dict((k, v) for k, v in c.items() if k != 'kept')}")


# ------------------------------------------------------------ sample report
def sample(n, seed):
    rng = random.Random(seed)
    files = defaultdict(list)
    for src, p in stage_base.stage_inputs(PREV):
        files[src].append(p)
    plan = {"cc": 8, "wikipedia": 2, "gutenberg": 1}           # files per source
    os.makedirs("data/samples", exist_ok=True)
    out = open("data/samples/quality_examples.txt", "w", encoding="utf-8")
    for src, n_files in plan.items():
        docs = []
        for p in rng.sample(files[src], n_files):
            docs += stage_base.reservoir(p, n // n_files, rng)
        first, any_ = Counter(), Counter()
        dropped = defaultdict(list)
        for d in docs:
            fails = failed_rules(features(d["text"]), src)
            any_.update(fails)
            if fails:
                first[fails[0]] += 1
                dropped[fails[0]].append(d)
        kept = len(docs) - sum(first.values())
        print(f"\n{src}: kept {kept}/{len(docs)} ({kept / len(docs):.1%})")
        print(f"  {'rule':<12} {'drops (first fail)':>18} {'fails (any)':>12}")
        for r in RULES_FOR[src]:
            print(f"  {r:<12} {first[r]:>18} {any_[r]:>12}")
        for r, ds in dropped.items():
            for d in rng.sample(ds, min(5, len(ds))):
                out.write(f"{'=' * 80}\n[{src}] dropped by {r}  {d.get('url') or d.get('title')}\n"
                          f"{'=' * 80}\n{d['text'][:1200]}\n\n")
    out.close()
    print("\nexamples of dropped docs (5 per rule per source): data/samples/quality_examples.txt")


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
        stage_base.run(STAGE, quality, stage_base.stage_inputs(PREV), a.processes)
