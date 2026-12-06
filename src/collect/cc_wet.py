"""Phase 2.4: Common Crawl WET files -> common JSONL format.

    python -m src.collect.cc_wet download --n 1      # next N files from sample_paths.txt
    python -m src.collect.cc_wet extract             # every .warc.wet.gz -> data/extracted/cc/*.jsonl.gz

WET = Common Crawl's own plain-text extraction of each web page (no HTML).
Each extracted WET file gets its own output file, so the work can resume and run in parallel.
Pass --delete-raw to remove each raw WET file once it has been extracted (saves disk).
"""
import argparse
import gzip
import json
import os
import urllib.request

from warcio.archiveiterator import ArchiveIterator

RAW = "data/raw/cc"
OUT = "data/extracted/cc"
PATHS = f"{RAW}/sample_paths.txt"   # 150 random WET paths from CC-MAIN-2026-47 (fixed)


def download(n):
    paths = [p.strip() for p in open(PATHS) if p.strip()]
    done = set(os.listdir(RAW)) | {f.replace(".jsonl.gz", ".warc.wet.gz") for f in os.listdir(OUT)} \
        if os.path.isdir(OUT) else set(os.listdir(RAW))
    todo = [p for p in paths if os.path.basename(p) not in done][:n]
    for i, p in enumerate(todo, 1):
        name = os.path.basename(p)
        urllib.request.urlretrieve(f"https://data.commoncrawl.org/{p}", f"{RAW}/{name}.tmp")
        os.replace(f"{RAW}/{name}.tmp", f"{RAW}/{name}")
        print(f"  [{i}/{len(todo)}] {name}  {os.path.getsize(f'{RAW}/{name}') / 1e6:.0f} MB", flush=True)


def extract_one(path, delete_raw=False):
    name = os.path.basename(path).replace(".warc.wet.gz", "")
    out_path = f"{OUT}/{name}.jsonl.gz"
    n = chars = 0
    with open(path, "rb") as f, gzip.open(out_path + ".tmp", "wt", encoding="utf-8") as out:
        for rec in ArchiveIterator(f):
            if rec.rec_type != "conversion":     # "conversion" records hold the page text
                continue
            h = rec.rec_headers
            text = rec.content_stream().read().decode("utf-8", errors="replace")
            out.write(json.dumps({
                "id": h.get_header("WARC-Record-ID"),
                "source": "cc",
                "url": h.get_header("WARC-Target-URI"),
                # Common Crawl's own language guess - compare with our fastText in Phase 3
                "cc_lang": h.get_header("WARC-Identified-Content-Language"),
                "text": text,
            }) + "\n")
            n += 1
            chars += len(text)
    os.replace(out_path + ".tmp", out_path)
    if delete_raw:
        os.remove(path)
    print(f"  {name}: {n:,} docs, {chars / 1e6:.0f}M chars", flush=True)


def extract(delete_raw):
    os.makedirs(OUT, exist_ok=True)
    for fn in sorted(os.listdir(RAW)):
        if fn.endswith(".warc.wet.gz"):
            extract_one(f"{RAW}/{fn}", delete_raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--n", type=int, default=1)
    e = sub.add_parser("extract")
    e.add_argument("--delete-raw", action="store_true")
    a = p.parse_args()
    download(a.n) if a.cmd == "download" else extract(a.delete_raw)
