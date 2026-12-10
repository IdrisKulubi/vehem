"""Phase 8.2: HellaSwag, a 4-way multiple-choice test of commonsense.

Each example is a context ("A man is sitting on a roof. he") and 4 endings; one is right.
The model never "answers": we ask it how likely each ending is after the context and pick
the most likely one. Random guessing = 25%. GPT-2 124M ~ 29.5% (acc_norm).

    python -m src.eval.hellaswag                  # our final checkpoint, all 10,042 examples
    python -m src.eval.hellaswag --limit 200      # quick check
    python -m src.eval.hellaswag --hf gpt2        # validate the eval code on GPT-2 (needs transformers)

Two scores (both reported):
  acc_norm: average log-prob per ending token (length-normalized)  <- the headline number
  acc:      total log-prob of the ending (sum): favors short endings, fewer tokens to "pay" for
Also reported without the 3 examples flagged in Phase 3.8 decontamination.
"""
import argparse
import json
import time

import pandas as pd
import torch
import torch.nn.functional as F

from src.eval.common import FINAL_CKPT, device_and_threads, load_model, load_tokenizer

DATA = "data/eval/hellaswag/validation.parquet"


@torch.inference_mode()
def score(logits_fn, encode, ctx, endings, device):
    """Returns (sum of log-probs, mean log-prob) for each ending, given the context."""
    ctx_ids = encode(ctx)
    rows = [ctx_ids + encode(" " + e) for e in endings]
    L = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    mask = torch.zeros(len(rows), L)                     # 1 where the token belongs to the ending
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, len(ctx_ids):len(r)] = 1
    ids, mask = ids.to(device), mask.to(device)
    logp = F.log_softmax(logits_fn(ids[:, :-1]).float(), -1)          # predicts tokens 1..L-1
    token_lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)  # log-prob of each real next token
    m = mask[:, 1:]                                                     # shift the mask the same way
    total = (token_lp * m).sum(1)
    return total.tolist(), (total / m.sum(1)).tolist()


def ours(ckpt, device):
    model, step = load_model(ckpt, device)
    tok = load_tokenizer()
    return (lambda x: model(x)[0]), (lambda s: tok.encode(s).ids), f"vehem_step{step}"


def hf(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer     # only needed for validation
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    tok = AutoTokenizer.from_pretrained(name)
    return (lambda x: model(x).logits), (lambda s: tok.encode(s)), name.replace("/", "_")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=FINAL_CKPT)
    p.add_argument("--hf", default=None, help="Hugging Face model id, e.g. gpt2")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    device = device_and_threads()
    logits_fn, encode, tag = hf(a.hf, device) if a.hf else ours(a.ckpt, device)
    flagged = set(json.load(open("runs/phase3_decontam.json"))["flagged_examples"])

    df = pd.read_parquet(DATA)
    if a.limit:
        df = df.iloc[:a.limit]
    # The file is ~3,200 short ActivityNet examples, then ~6,800 WikiHow ones that are ~2.7x
    # longer, so the speed drops a lot after the first third. We print the RECENT speed and an
    # ETA based on it, not the average since the start (which hides the slowdown).
    preds, t0 = [], time.time()
    t_last, n_last = t0, 0
    for n, r in enumerate(df.itertuples(), 1):
        s_sum, s_mean = score(logits_fn, encode, r.ctx, list(r.endings), device)
        label = int(r.label)
        preds.append({"ind": int(r.ind), "split_type": r.split_type, "label": label,
                      "pred_norm": max(range(4), key=lambda i: s_mean[i]),
                      "pred_sum": max(range(4), key=lambda i: s_sum[i])})
        if n % 500 == 0 or n == len(df):
            acc = sum(q["pred_norm"] == q["label"] for q in preds) / n
            now = time.time()
            rate = (n - n_last) / (now - t_last)
            print(f"  {n:,}/{len(df):,}  acc_norm so far {acc:.4f}  last {n - n_last} at "
                  f"{rate:.2f} ex/s  elapsed {(now - t0) / 60:.0f} min  "
                  f"~{(len(df) - n) / rate / 60:.0f} min left", flush=True)
            t_last, n_last = now, n

    def accs(rows):
        k = len(rows)
        return {"n": k, "acc_norm": round(sum(q["pred_norm"] == q["label"] for q in rows) / k, 4),
                "acc": round(sum(q["pred_sum"] == q["label"] for q in rows) / k, 4)}

    res = {"model": tag, "limit": a.limit, "all": accs(preds),
           "unflagged": accs([q for q in preds if q["ind"] not in flagged]),
           "flagged_present": sorted(q["ind"] for q in preds if q["ind"] in flagged)}
    for st in sorted({q["split_type"] for q in preds}):
        res[st] = accs([q for q in preds if q["split_type"] == st])
    suffix = f"_limit{a.limit}" if a.limit else ""
    json.dump(res, open(f"runs/phase8_hellaswag_{tag}{suffix}.json", "w"), indent=2)
    with open(f"runs/phase8_hellaswag_{tag}{suffix}_preds.jsonl", "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in preds)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
