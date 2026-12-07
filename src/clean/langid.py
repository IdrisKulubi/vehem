"""Phase 3.2: keep English documents (fastText language ID).

Runs in the Python 3.10 env (fasttext doesn't build on 3.13):

    .venv310\\Scripts\\python.exe -m src.clean.langid --sample 20000   # look before choosing
    .venv310\\Scripts\\python.exe -m src.clean.langid --threshold 0.65  # full run

Model: Meta's NLLB fastText LID (218 languages), data/models/lid218e.bin.
English is the label __label__eng_Latn.
"""
import argparse
import functools
import gzip
import json
import os
import random
from collections import Counter

from src.clean import stage_base

STAGE = "02_langid"
PREV = "01_normalize"
MODEL = "data/models/lid218e.bin"
ENGLISH = "__label__eng_Latn"
_model = None          # loaded once per worker process (1.2 GB, so not per document)


WINDOW = 1000          # chars per window


def predict(text):
    """Returns (most common top label, English score).

    English score = average P(English) over 3 windows: start, middle and end of the doc.
    Looking only at the start missed pages that switch language part-way through
    (foreign header then English, or English with a Chinese/German section at the bottom).
    """
    global _model
    if _model is None:
        import fasttext
        fasttext.FastText.eprint = lambda *a, **k: None    # silence a harmless warning
        _model = fasttext.load_model(MODEL)
    # fastText reads one line, so join all whitespace (incl. newlines) into single spaces.
    # .lower(): this model was trained on lowercased text - with capitals, English title
    # pages and menus come out as Cantonese/Korean (1,364 of 1,455 such misfires fixed).
    t = " ".join(text.split()).lower()
    mid = max(0, len(t) // 2 - WINDOW // 2)
    windows = [t[:WINDOW], t[mid:mid + WINDOW], t[-WINDOW:]]
    tops, eng = [], []
    for w in windows:
        labels, probs = _model.predict(w, k=5)              # top 5 languages for this window
        tops.append(labels[0].replace("__label__", ""))
        eng.append(dict(zip(labels, probs)).get(ENGLISH, 0.0))
    return Counter(tops).most_common(1)[0][0], float(sum(eng) / len(eng))


def langid(doc, threshold):
    label, score = predict(doc["text"])
    doc["lang"] = label
    doc["lang_score"] = round(score, 4)                    # English score, not top-label score
    if score >= threshold:
        return True, None, doc
    return False, f"lang={label}:{score:.2f}", doc


# ---------------------------------------------------------------- sample mode
def excerpt(t, n=500):
    """Start, middle and end of a doc - the same three places the model looks."""
    if len(t) <= 3 * n:
        return t
    m = len(t) // 2 - n // 2
    return t[:n] + "\n  [...]\n" + t[m:m + n] + "\n  [...]\n" + t[-n:]


def sample(n, seed):
    rng = random.Random(seed)
    files = {}
    for src, p in stage_base.stage_inputs(PREV):
        files.setdefault(src, []).append(p)
    # 80% web (where the language problem is), 10% each of the two "already English" sources
    plan = {"cc": (8, int(n * 0.8) // 8), "wikipedia": (2, n // 20), "gutenberg": (1, n // 10)}
    docs = []
    for src, (n_files, per_file) in plan.items():
        for p in rng.sample(files[src], min(n_files, len(files[src]))):
            print(f"  sampling {per_file:,} from {src}/{os.path.basename(p)}", flush=True)
            for d in stage_base.reservoir(p, per_file, rng):
                label, prob = predict(d["text"])
                docs.append({"source": src, "id": d["id"], "url": d.get("url", d.get("title", "")),
                             "cc_lang": d.get("cc_lang"), "lang": label.replace("__label__", ""),
                             "score": round(prob, 4), "chars": len(d["text"]),
                             "text": excerpt(d["text"])})

    os.makedirs("data/samples", exist_ok=True)
    with open("data/samples/langid_sample.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    # 1. how many docs would each threshold keep?
    print("\n% of docs kept (English score >= threshold)")
    print(f"{'source':<10}" + "".join(f"{t:>7}" for t in (0.3, 0.5, 0.65, 0.8, 0.9)))
    for src in plan:
        ds = [d for d in docs if d["source"] == src]
        row = [sum(d["score"] >= t for d in ds) / len(ds) for t in (0.3, 0.5, 0.65, 0.8, 0.9)]
        print(f"{src:<10}" + "".join(f"{r:>7.1%}" for r in row))

    # 2. English-score histogram
    print("\nEnglish-score histogram (# = 1% of that source's docs; scores < 0.20 not shown)")
    for src in plan:
        eng = [d["score"] for d in docs if d["source"] == src]
        print(f"  {src}  ({len(eng):,} docs)")
        for lo in [i / 20 for i in range(4, 20)]:            # 0.20 .. 0.95 in 0.05 bins
            c = sum(lo <= s < lo + 0.05 or (lo == 0.95 and s == 1.0) for s in eng)
            print(f"    {lo:.2f}-{lo + .05:.2f} {c:>6,}  {'#' * round(100 * c / max(1, len(eng)))}")

    # 3. our model vs Common Crawl's own label (CLD2)
    cc = [d for d in docs if d["source"] == "cc"]
    ours = Counter((d["score"] >= 0.65, (d["cc_lang"] or "").startswith("eng")) for d in cc)
    print("\nCC: ours English (score >= 0.65)? vs Common Crawl says English?")
    for (a, b), c in sorted(ours.items(), reverse=True):
        print(f"  ours={a!s:<5} CC={b!s:<5} {c:>6,}  {c / len(cc):.1%}")
    print("  top labels of the rest:",
          Counter(d["lang"] for d in cc if d["score"] < 0.65).most_common(8))

    # 4. documents for a human to read
    def dump(fn, title, ds):
        with open(fn, "w", encoding="utf-8") as f:
            f.write(title + "\n\n")
            for i, d in enumerate(ds, 1):
                f.write(f"{'=' * 80}\n#{i}  [{d['source']}] {d['lang']} {d['score']:.2f}  "
                        f"(CC said: {d['cc_lang']})  {d['url']}\n{'=' * 80}\n{d['text']}\n\n")
        print(f"wrote {len(ds)} docs to {fn}")

    border = [d for d in docs if 0.65 <= d["score"] < 0.75]
    dump("data/samples/langid_borderline.txt",
         "English score 0.65-0.75, kept at 0.65 (start [...] middle [...] end shown): keep?",
         rng.sample(border, min(10, len(border))))
    low = [d for d in docs if 0.4 <= d["score"] < 0.65]
    dump("data/samples/langid_low.txt", "English score 0.40-0.65, dropped at 0.65: should they be?",
         rng.sample(low, min(10, len(low))))
    disagree = [d for d in cc if d["score"] < 0.65 and (d["cc_lang"] or "").startswith("eng")]
    dump("data/samples/langid_disagree.txt",
         "CC said English, our score < 0.65: who is right?",
         rng.sample(disagree, min(10, len(disagree))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, help="score N random docs and report, change nothing")
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--processes", type=int, default=4)   # each worker holds the 1.2 GB model
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.sample:
        sample(a.sample, a.seed)
    else:
        stage_base.run(STAGE, functools.partial(langid, threshold=a.threshold),
                       stage_base.stage_inputs(PREV), a.processes)
