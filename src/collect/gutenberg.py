"""Phase 2.3: Project Gutenberg.

    python -m src.collect.gutenberg download --n 8000     # slow, polite: ~1 book / 2 s
    python -m src.collect.gutenberg extract                # -> data/extracted/gutenberg.jsonl.gz

download: picks a fixed random sample of English text books from the catalog and saves each
          raw book (license header included) to data/raw/gutenberg/books/<id>.txt.gz.
          Safe to stop and re-run: books already on disk are skipped.
extract:  strips the Project Gutenberg header/footer and writes our common JSONL format.
"""
import argparse
import csv
import gzip
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

CATALOG = "data/raw/gutenberg/pg_catalog.csv"
BOOK_DIR = "data/raw/gutenberg/books"
OUT = "data/extracted/gutenberg.jsonl.gz"
NO_MARKER_LOG = "data/extracted/gutenberg_no_marker.txt"
MIRROR = "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt"
DELAY_S = 2.0  # Gutenberg's robot policy example uses a 2-second wait between requests

# The license text sits between these markers. Older books use variants
# ("THIS PROJECT GUTENBERG EBOOK", "ETEXT"), so match loosely and case-insensitively.
START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG E(BOOK|TEXT).*?\*\*\*", re.I)
END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG E(BOOK|TEXT)", re.I)


def english_books():
    with open(CATALOG, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Type"] == "Text" and r["Language"] == "en"]
    return {r["Text#"]: r for r in rows}


def download(n, seed=0):
    books = english_books()
    ids = sorted(books, key=int)
    random.Random(seed).shuffle(ids)          # fixed seed -> same sample every time
    sample = ids[:n]
    os.makedirs(BOOK_DIR, exist_ok=True)
    todo = [i for i in sample if not os.path.exists(f"{BOOK_DIR}/{i}.txt.gz")]
    print(f"{len(books):,} English text books in catalog; sample {n:,}; {len(todo):,} still to download")

    failed = 0
    for k, book_id in enumerate(todo, 1):
        url = MIRROR.format(id=book_id)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llm-from-scratch-learning-project"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            tmp = f"{BOOK_DIR}/{book_id}.txt.gz.tmp"
            with gzip.open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, f"{BOOK_DIR}/{book_id}.txt.gz")   # only "done" once fully written
        except (urllib.error.URLError, TimeoutError) as e:
            failed += 1
            with open(f"{BOOK_DIR}/../failed.txt", "a") as f:
                f.write(f"{book_id}\t{e}\n")
        if k % 100 == 0:
            print(f"  {k:,}/{len(todo):,} done, {failed} failed", flush=True)
        time.sleep(DELAY_S)
    print(f"finished: {len(todo) - failed:,} downloaded, {failed} failed")


def strip_license(text):
    """Return (body, found_markers)."""
    s, e = START_RE.search(text), END_RE.search(text)
    if not s or not e or e.start() < s.end():
        return text, False
    return text[s.end():e.start()].strip(), True


def extract():
    books = english_books()
    files = sorted(os.listdir(BOOK_DIR))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    kept = no_marker = 0
    with gzip.open(OUT, "wt", encoding="utf-8") as out, open(NO_MARKER_LOG, "w") as log:
        for fn in files:
            if not fn.endswith(".txt.gz"):
                continue
            book_id = fn.split(".")[0]
            with gzip.open(f"{BOOK_DIR}/{fn}", "rb") as f:
                text = f.read().decode("utf-8", errors="replace")
            text = text.replace("\r\n", "\n")
            body, ok = strip_license(text)
            if not ok:
                no_marker += 1
                log.write(f"{book_id}\t{books.get(book_id, {}).get('Title', '?')}\n")
                continue  # don't keep a book whose license text we couldn't remove
            meta = books.get(book_id, {})
            out.write(json.dumps({
                "id": f"gutenberg-{book_id}", "source": "gutenberg", "text": body,
                "title": meta.get("Title"), "authors": meta.get("Authors"), "issued": meta.get("Issued"),
            }) + "\n")
            kept += 1
    print(f"kept {kept:,} books; {no_marker} had no START/END marker (listed in {NO_MARKER_LOG})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--n", type=int, default=8000)
    sub.add_parser("extract")
    a = p.parse_args()
    download(a.n) if a.cmd == "download" else extract()
