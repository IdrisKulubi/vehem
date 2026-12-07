"""Phase 3.7: scrub personal information (emails, phone numbers, IP addresses).

    python -m src.clean.pii --test            # regexes on hand-written examples
    python -m src.clean.pii --sample 4000     # how often each type matches, per source
    python -m src.clean.pii                   # full run -> data/clean/08_pii/ (the clean corpus)

Matches are replaced with placeholders: <EMAIL>, <PHONE>, <IP>. Nothing is dropped.
A model trained on raw web text can memorise and later repeat real people's contact
details; placeholders keep the sentence shape ("email us at <EMAIL>") without the person.
"""
import argparse
import random
import re
from collections import Counter, defaultdict

from src.clean import stage_base

STAGE = "08_pii"
PREV = "07_near_dedup"

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
# North-American style: (555) 123-4567, 555-123-4567, 555.123.4567, +1 555 123 4567
PHONE_NA = re.compile(r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])")
# International, must start with "+" and a 1-3 digit country code FOLLOWED BY a separator:
# +44 20 7946 0958, +254 712 345 678. (Without the separator rule, Gutenberg's italic
# date ranges like "+1399-1485." matched.)
PHONE_INTL = re.compile(r"(?<!\w)\+\d{1,3}[\s.-]\(?\d{1,4}\)?(?:[\s.-]\(?\d{1,4}\)?){1,4}(?!\w)")

# Addresses that identify no person (loopback, broadcast, private networks).
IP_NOT_PERSONAL = re.compile(r"^(?:127\.|0\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|255\.255\.255\.255$)")


def _intl_ok(m):
    return 8 <= sum(c.isdigit() for c in m.group(0)) <= 15


def _ip_ok(m):
    """Real-looking public IP. Needs a 3-digit part: rules out hymn metres (11.10.11.10),
    dates (1.5.9.1) and maths (1.2.3.4) found in Gutenberg."""
    ip = m.group(0)
    return any(len(part) == 3 for part in ip.split(".")) and not IP_NOT_PERSONAL.match(ip)


def scrub(text):
    counts = Counter()

    def sub(pattern, label, text, check=None):
        def repl(m):
            if check and not check(m):
                return m.group(0)
            counts[label.strip("<>").lower()] += 1
            return label
        return pattern.sub(repl, text)

    text = sub(EMAIL, "<EMAIL>", text)          # emails first: they can contain digits
    text = sub(IPV4, "<IP>", text, _ip_ok)
    text = sub(PHONE_INTL, "<PHONE>", text, _intl_ok)
    text = sub(PHONE_NA, "<PHONE>", text)
    return text, counts


def pii(doc):
    doc["text"], counts = scrub(doc["text"])
    if counts:
        doc["_counts"] = counts
    return True, None, doc


# ------------------------------------------------------------ checks
TESTS = [
    ("Contact jane.doe@example.co.uk for details", True),
    ("Call (555) 123-4567 or 555.123.4567 today", True),
    ("WhatsApp +254 712 345 678 anytime", True),
    ("Server at 192.168.0.1 is down", False),   # private network: identifies no one
    ("The war lasted from 1914-1918 and 1939-1945.", False),
    ("ISBN 978-0-14-044913-6", False),
    ("Population 1,234,567 in 2020", False),
    ("Version 3.10.12 was released", False),
    ("Scores were 12-15-18 in the final", False),
    # false positives found in the Gutenberg sample
    ("+1399-1485. York and Lancaster.+ Edited by", False),
    ("a prayer in three stanzas, 11.10.11.10, offered by", False),
    ("6th Aprilis 1.5.9.1", False),
    ("the loopback interface [127.0.0.1]", False),
    ("telnet to the numeric address 140.147.248.7", True),
    ("call +44 20 7946 0958 now", True),
]


def test():
    for text, should in TESTS:
        out, c = scrub(text)
        ok = bool(c) == should
        print(f"{'ok  ' if ok else 'FAIL'} {text!r:<52} -> {out!r}")


def sample(n, seed):
    rng = random.Random(seed)
    files = defaultdict(list)
    for src, p in stage_base.stage_inputs(PREV):
        files[src].append(p)
    plan = {"cc": 8, "wikipedia": 2, "gutenberg": 1}
    out = open("data/samples/pii_examples.txt", "w", encoding="utf-8")
    print(f"{'source':<10} {'docs':>6} {'email':>7} {'phone':>7} {'ip':>7}   (matches; docs with any)")
    for src, k in plan.items():
        docs = []
        for p in rng.sample(files[src], k):
            docs += stage_base.reservoir(p, n // k, rng)
        tot, with_any = Counter(), 0
        examples = defaultdict(list)
        for d in docs:
            _, c = scrub(d["text"])
            tot.update(c)
            with_any += bool(c)
            for label, pat in (("email", EMAIL), ("ip", IPV4), ("phone", PHONE_NA), ("phone", PHONE_INTL)):
                for m in pat.finditer(d["text"]):
                    if (pat is PHONE_INTL and not _intl_ok(m)) or (pat is IPV4 and not _ip_ok(m)):
                        continue
                    s = d["text"]
                    examples[label].append(s[max(0, m.start() - 50):m.end() + 50].replace("\n", " "))
        print(f"{src:<10} {len(docs):>6} {tot['email']:>7} {tot['phone']:>7} {tot['ip']:>7}   "
              f"{with_any} docs ({with_any / len(docs):.1%})")
        for label, ex in examples.items():
            out.write(f"\n===== {src} / {label} ({len(ex)} matches, 15 shown) =====\n")
            for e in rng.sample(ex, min(15, len(ex))):
                out.write(f"  ...{e}...\n")
    out.close()
    print("\nmatches in context: data/samples/pii_examples.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--sample", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--processes", type=int, default=6)
    a = p.parse_args()
    if a.test:
        test()
    elif a.sample:
        sample(a.sample, a.seed)
    else:
        stage_base.run(STAGE, pii, stage_base.stage_inputs(PREV), a.processes)
