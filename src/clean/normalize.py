"""Phase 3.1: normalize text so later stages see one consistent format.

    python -m src.clean.normalize                # all sources -> data/clean/01_normalize/
    python -m src.clean.normalize --processes 4

Changes the text but drops nothing except documents that end up empty.
"""
import argparse
import html
import re
import unicodedata

from src.clean import stage_base

STAGE = "01_normalize"

# HTML entities WITH a closing semicolon: &amp;  &quot;  &#39;  &#x2019;
# (html.unescape alone also decodes "&copy" without ";", which would break text like "&copyright")
ENTITY = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
# control characters except \t (09) and \n (0a); includes the C1 range 80-9f
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
BLANK_RUNS = re.compile(r"\n{3,}")


def normalize_text(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")          # Windows/old-Mac line endings
    t = ENTITY.sub(lambda m: html.unescape(m.group(0)), t)    # &amp; -> &
    t = unicodedata.normalize("NFC", t)                       # e + ◌́  -> é (one code point)
    t = CONTROL.sub("", t)
    t = t.replace(" ", " ")                              # non-breaking space -> space
    t = "\n".join(line.rstrip() for line in t.split("\n"))    # trailing whitespace
    t = BLANK_RUNS.sub("\n\n", t)                             # 3+ newlines -> 1 blank line
    return t.strip()


def normalize(doc):
    doc["text"] = normalize_text(doc["text"])
    if not doc["text"]:
        return False, "empty", doc
    return True, None, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processes", type=int, default=6)
    a = p.parse_args()
    stage_base.run(STAGE, normalize, stage_base.raw_inputs(), a.processes)
