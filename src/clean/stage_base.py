"""Phase 3: shared runner for every cleaning stage.

A stage is just a function  fn(doc) -> (ok, reason, doc).
The runner feeds it every document of every input file and writes:

    data/clean/<stage>/kept/<source>/<file>.jsonl.gz      documents that passed
    data/clean/<stage>/dropped/<source>/<file>.jsonl.gz   documents removed, with doc["reason"]
    runs/phase3_<stage>.json                              kept/dropped counts per source and reason

Files are processed in parallel (one file per worker) and finished files are skipped,
so a stage can be stopped and restarted.
"""
import contextlib
import glob
import gzip
import json
import os
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

CLEAN = "data/clean"


def raw_inputs():
    """The Phase 2 outputs, as (source, path) pairs."""
    return ([("wikipedia", p) for p in sorted(glob.glob("data/extracted/wiki/*.jsonl.gz"))]
            + [("gutenberg", "data/extracted/gutenberg.jsonl.gz")]
            + [("cc", p) for p in sorted(glob.glob("data/extracted/cc/*.jsonl.gz"))])


def stage_inputs(stage):
    """The documents a previous stage kept, as (source, path) pairs."""
    paths = sorted(glob.glob(f"{CLEAN}/{stage}/kept/*/*.jsonl.gz"))
    return [(os.path.basename(os.path.dirname(p)), p) for p in paths]


def reservoir(path, k, rng):
    """k random docs from a file we can only read once, front to back (reservoir sampling)."""
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < k:
                out.append(line)
            elif (j := rng.randrange(i + 1)) < k:
                out[j] = line
    return [json.loads(l) for l in out]


def _run_file(args):
    stage, fn, source, in_path = args
    name = os.path.basename(in_path)
    keep_path = f"{CLEAN}/{stage}/kept/{source}/{name}"
    drop_path = f"{CLEAN}/{stage}/dropped/{source}/{name}"
    stats_path = f"{CLEAN}/{stage}/stats/{source}/{name}.json"
    if os.path.exists(stats_path):                     # finished on an earlier run
        return json.load(open(stats_path))
    for p in (keep_path, drop_path, stats_path):
        os.makedirs(os.path.dirname(p), exist_ok=True)

    kept = dropped = kept_chars = dropped_chars = 0
    reasons, counts = Counter(), Counter()
    with gzip.open(in_path, "rt", encoding="utf-8") as fi, \
         gzip.open(keep_path + ".tmp", "wt", encoding="utf-8") as fk, \
         gzip.open(drop_path + ".tmp", "wt", encoding="utf-8") as fd:
        for line in fi:
            doc = json.loads(line)
            n = len(doc["text"])
            ok, reason, doc = fn(doc)
            counts.update(doc.pop("_counts", {}))     # optional per-doc tallies (e.g. PII found)
            if ok:
                fk.write(json.dumps(doc) + "\n")
                kept += 1
                kept_chars += len(doc["text"])
            else:
                doc["reason"] = reason
                fd.write(json.dumps(doc) + "\n")
                dropped += 1
                dropped_chars += n
                reasons[reason.split(":")[0]] += 1     # "lang=de:0.98" -> group by "lang=de"
    os.replace(keep_path + ".tmp", keep_path)
    os.replace(drop_path + ".tmp", drop_path)
    stats = {"source": source, "file": name, "kept": kept, "dropped": dropped,
             "kept_chars": kept_chars, "dropped_chars": dropped_chars, "reasons": dict(reasons),
             "counts": dict(counts)}
    json.dump(stats, open(stats_path, "w"))            # written last = "this file is done"
    return stats


def run(stage, fn, inputs, processes=6):
    t0 = time.time()
    jobs = [(stage, fn, src, p) for src, p in inputs]
    per_source = defaultdict(lambda: Counter())
    reasons = defaultdict(lambda: Counter())
    counts = defaultdict(lambda: Counter())
    if processes == 1:
        # Sequential, in the given order: for stages with memory across documents (dedup),
        # where "first copy wins" must mean the same thing every run.
        results = map(_run_file, jobs)
        pool = None
    else:
        # biggest files first so one huge file (Gutenberg) doesn't start last and finish alone
        jobs.sort(key=lambda j: -os.path.getsize(j[3]))
        pool = Pool(processes)
        results = pool.imap_unordered(_run_file, jobs)
    with pool or contextlib.nullcontext():
        for i, s in enumerate(results, 1):
            for k in ("kept", "dropped", "kept_chars", "dropped_chars"):
                per_source[s["source"]][k] += s[k]
            reasons[s["source"]].update(s["reasons"])
            counts[s["source"]].update(s.get("counts", {}))
            print(f"  [{i}/{len(jobs)}] {s['source']}/{s['file']}: kept {s['kept']:,} "
                  f"dropped {s['dropped']:,}", flush=True)

    summary = {"stage": stage, "seconds": round(time.time() - t0), "sources": {}}
    print(f"\n{stage}: {'source':<10} {'kept':>11} {'dropped':>10} {'% docs':>7} {'% chars':>8}")
    for src, c in per_source.items():
        docs_pct = c["dropped"] / max(1, c["kept"] + c["dropped"])
        chars_pct = c["dropped_chars"] / max(1, c["kept_chars"] + c["dropped_chars"])
        summary["sources"][src] = {**c, "reasons": dict(reasons[src].most_common()),
                                   "counts": dict(counts[src].most_common())}
        print(f"{'':>{len(stage) + 2}}{src:<10} {c['kept']:>11,} {c['dropped']:>10,} "
              f"{docs_pct:>7.1%} {chars_pct:>8.1%}")
        for r, n in reasons[src].most_common(8):
            print(f"{'':>{len(stage) + 4}}- {r}: {n:,}")
        for k, n in counts[src].most_common():
            print(f"{'':>{len(stage) + 4}}# {k}: {n:,}")
    os.makedirs("runs", exist_ok=True)
    json.dump(summary, open(f"runs/phase3_{stage}.json", "w"), indent=2)
    print(f"({summary['seconds']} s, summary in runs/phase3_{stage}.json)")
    return summary
