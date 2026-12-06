"""Phase 2.5: measure what we have.

    python -m src.collect.stats

For each source: documents, characters, estimated tokens (chars / 4.2 for English) and
size on disk. Also writes the table to runs/phase2_stats.json so numbers are never retyped.
"""
import glob
import gzip
import json
import os

CHARS_PER_TOKEN = 4.2
SOURCES = {
    "wikipedia": "data/extracted/wiki/*.jsonl.gz",
    "gutenberg": "data/extracted/gutenberg.jsonl.gz",
    "cc": "data/extracted/cc/*.jsonl.gz",
}


def scan(pattern):
    files = sorted(glob.glob(pattern))
    s = {"files": len(files), "docs": 0, "chars": 0, "disk_mb": 0.0, "short_docs_<200_words": 0}
    if pattern.endswith("cc/*.jsonl.gz"):
        s["cc_english_docs"] = s["cc_english_chars"] = 0
    for fn in files:
        s["disk_mb"] += os.path.getsize(fn) / 1e6
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                n = len(d["text"])
                s["docs"] += 1
                s["chars"] += n
                if len(d["text"].split()) < 200:
                    s["short_docs_<200_words"] += 1
                if "cc_english_docs" in s and (d.get("cc_lang") or "").startswith("eng"):
                    s["cc_english_docs"] += 1
                    s["cc_english_chars"] += n
    s["est_tokens"] = int(s["chars"] / CHARS_PER_TOKEN)
    if "cc_english_chars" in s:
        s["cc_english_est_tokens"] = int(s["cc_english_chars"] / CHARS_PER_TOKEN)
    s["disk_mb"] = round(s["disk_mb"], 1)
    return s


if __name__ == "__main__":
    out = {name: scan(pat) for name, pat in SOURCES.items()}
    print(f"{'source':<10} {'files':>6} {'docs':>12} {'chars':>16} {'~tokens':>15} {'disk MB':>9}")
    for name, s in out.items():
        print(f"{name:<10} {s['files']:>6} {s['docs']:>12,} {s['chars']:>16,} {s['est_tokens']:>15,} {s['disk_mb']:>9,.0f}")
        if "cc_english_est_tokens" in s:
            print(f"{'  (eng)':<10} {'':>6} {s['cc_english_docs']:>12,} {s['cc_english_chars']:>16,}"
                  f" {s['cc_english_est_tokens']:>15,}   <- Common Crawl's own language guess")
    total = sum(s["est_tokens"] for s in out.values())
    print(f"{'TOTAL':<10} {'':>6} {'':>12} {'':>16} {total:>15,}")
    os.makedirs("runs", exist_ok=True)
    json.dump(out, open("runs/phase2_stats.json", "w"), indent=2)
    print("written to runs/phase2_stats.json")
