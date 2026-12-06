"""Phase 2.2: Wikipedia dump parts -> common JSONL format.

    python -m src.collect.wiki                 # extract every downloaded part not yet done
    python -m src.collect.wiki --delete-raw    # ...and delete each .bz2 afterwards (saves disk)

Runs wikiextractor (in the Python 3.10 env, .venv310 - it breaks on 3.11+) on each dump part,
turning MediaWiki markup into plain text, then merges its output into
data/extracted/wiki/<part>.jsonl.gz with one article per line.
"""
import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import urllib.request

RAW = "data/raw/wiki"
OUT = "data/extracted/wiki"
PY310 = os.path.join(".venv310", "Scripts", "python.exe")


def extract_part(bz2_path, processes, delete_raw):
    part = os.path.basename(bz2_path).replace("enwiki-latest-pages-", "").replace(".bz2", "")
    out_path = f"{OUT}/{part}.jsonl.gz"
    if os.path.exists(out_path):
        return
    tmp = f"{OUT}/_tmp_{part}"
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"extracting {part} ...", flush=True)
    subprocess.run([PY310, "-m", "wikiextractor.WikiExtractor", bz2_path, "--json",
                    "--processes", str(processes), "-q", "-o", tmp], check=True)

    n = empty = 0
    with gzip.open(out_path + ".tmp", "wt", encoding="utf-8") as out:
        for fn in sorted(glob.glob(f"{tmp}/*/wiki_*")):
            with open(fn, encoding="utf-8") as f:
                for line in f:
                    a = json.loads(line)
                    if not a["text"].strip():   # redirects / empty pages
                        empty += 1
                        continue
                    # wikiextractor drops the title from the text; put it back as the first line
                    out.write(json.dumps({"id": f"wiki-{a['id']}", "source": "wikipedia",
                                          "title": a["title"], "url": a["url"],
                                          "text": a["title"] + "\n\n" + a["text"]}) + "\n")
                    n += 1
    os.replace(out_path + ".tmp", out_path)
    shutil.rmtree(tmp)
    if delete_raw:
        os.remove(bz2_path)
    print(f"  {part}: {n:,} articles kept, {empty:,} empty skipped", flush=True)


def fully_downloaded(bz2_path):
    """True only if the local file is as big as the server's copy (skip parts still downloading)."""
    url = "https://dumps.wikimedia.org/enwiki/latest/" + os.path.basename(bz2_path)
    # Wikimedia rejects Python's default user agent (HTTP 403), so send a descriptive one.
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "llm-from-scratch-learning-project"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"]) == os.path.getsize(bz2_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processes", type=int, default=6)
    p.add_argument("--delete-raw", action="store_true")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for bz2 in sorted(glob.glob(f"{RAW}/*.bz2")):
        part = os.path.basename(bz2).replace("enwiki-latest-pages-", "").replace(".bz2", "")
        if os.path.exists(f"{OUT}/{part}.jsonl.gz"):
            continue
        if not fully_downloaded(bz2):
            print(f"skipping {part}: still downloading")
            continue
        extract_part(bz2, a.processes, a.delete_raw)
