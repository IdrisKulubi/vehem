"""Phase 3.5: exact deduplication.

    python -m src.clean.dedup          # -> data/clean/06_exact_dedup/

Two documents are "the same" if their text is identical after lowercasing and collapsing
whitespace. We keep the first copy and drop the rest.

Must run in ONE process, in a fixed order: the set of seen hashes is shared by every file.
Order = Wikipedia, Gutenberg, then Common Crawl, so when a web page copies a Wikipedia
article it's the web copy that gets dropped.
"""
import hashlib

from src.clean import stage_base

STAGE = "06_exact_dedup"
PREV = "05_repetition"
ORDER = {"wikipedia": 0, "gutenberg": 1, "cc": 2}
_seen = {}                       # hash -> id of the first doc with that text


def exact_dedup(doc):
    h = hashlib.sha1(" ".join(doc["text"].lower().split()).encode("utf-8")).digest()
    if h in _seen:
        first = _seen[h]
        src = first.split("|")[0]
        return False, f"exact_dup_of_{src}:{first}", doc     # reason groups by source of 1st copy
    _seen[h] = f"{doc['source']}|{doc['id']}"
    return True, None, doc


if __name__ == "__main__":
    inputs = sorted(stage_base.stage_inputs(PREV), key=lambda sp: (ORDER[sp[0]], sp[1]))
    stage_base.run(STAGE, exact_dedup, inputs, processes=1)
