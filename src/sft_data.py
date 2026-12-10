"""Phase 9.1-9.2: turn chat data into token ids + a loss mask.

    python -m src.sft_data      ->  data/sft/train.npz, data/sft/val.npz

Template (special tokens from Phase 4):
    <|endoftext|><|user|>question<|end|><|assistant|>answer<|end|><|user|>...<|end|><|assistant|>...<|end|>
Every conversation starts with <|endoftext|>, like every pretraining document did.

Loss mask: the model only LEARNS from assistant replies (answer + its <|end|>, so it learns to stop).
User turns are context: their targets become -100, which cross_entropy ignores.

Data: smol-smoltalk shard 0 (train) and its test split (val), plus Vehem identity conversations.
  - system messages are folded into the first user turn (we have no <|system|> token)
  - dropped: self-oss-instruct (code: the base model never saw code)
  - over 1,024 tokens: keep the first whole user+assistant ROUNDS that fit; never cut inside a reply
    (a cut reply has no <|end|> and would teach the model not to stop). If even round 1 doesn't fit: drop.
"""
import json
import random

import numpy as np
import pandas as pd

from src.eval.common import load_tokenizer
from src.sft_identity import identity_conversations

SRC = "data/sft/smol-smoltalk"
T = 1024
DROP_SOURCES = {"self-oss-instruct"}
BOS, USER, ASSISTANT, END = "<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>"


def fold_system(msgs):
    msgs = [dict(m) for m in msgs]
    if msgs and msgs[0]["role"] == "system":
        sys_ = msgs.pop(0)["content"]
        if msgs and msgs[0]["role"] == "user":
            msgs[0]["content"] = sys_.strip() + "\n\n" + msgs[0]["content"]
    return msgs


def build(msgs, tok):
    """-> (ids, mask, rounds_cut) where mask[i] = 1 if token i is a target the model should learn.
    Adds one user+assistant round at a time and stops before a round that would not fit in T+1."""
    ids, mask, cut = tok.encode(BOS).ids, [0], False
    roles = [m["role"] for m in msgs]
    if roles[::2] != ["user"] * len(roles[::2]) or roles[1::2] != ["assistant"] * len(roles[1::2]):
        return None                                       # not user/assistant alternating: skip
    for u, a in zip(msgs[0::2], msgs[1::2]):
        t = tok.encode(f"{USER}{u['content']}{END}").ids
        head, body = tok.encode(ASSISTANT).ids, tok.encode(f"{a['content']}{END}").ids
        if len(ids) + len(t) + len(head) + len(body) > T + 1:   # x = ids[:-1] must fit in T
            cut = True
            break
        ids += t + head + body
        mask += [0] * (len(t) + len(head)) + [1] * len(body)
    return ids, mask, cut


def encode_all(convs, tok):
    out, dropped, shortened = [], 0, 0
    for msgs in convs:
        r = build(msgs, tok)
        if r is None or sum(r[1]) == 0:                   # odd roles, or round 1 alone is too long
            dropped += 1
            continue
        shortened += r[2]
        out.append(r[:2])
    return out, (dropped, shortened)


def save(path, rows):
    lens = np.array([len(i) for i, _ in rows], dtype=np.int64)
    np.savez(path, ids=np.concatenate([np.array(i, dtype=np.uint16) for i, _ in rows]),
             mask=np.concatenate([np.array(m, dtype=np.uint8) for _, m in rows]),
             offsets=np.concatenate([[0], np.cumsum(lens)]))
    return lens


def main():
    tok = load_tokenizer()
    for t in (BOS, USER, ASSISTANT, END):
        assert len(tok.encode(t).ids) == 1, f"{t} is not a single special token"
    stats = {}
    for split, file in (("train", "train-00000-of-00004"), ("val", "test-00000-of-00001")):
        df = pd.read_parquet(f"{SRC}/{file}.parquet")
        n0 = len(df)
        df = df[~df.source.isin(DROP_SOURCES)]
        convs = [fold_system(list(m)) for m in df.messages]
        if split == "val":
            convs = random.Random(0).sample(convs, 2000)  # 2,000 chats is plenty for a val loss
        rows, (dropped, shortened) = encode_all(convs, tok)
        ident = identity_conversations(1000 if split == "train" else 50, seed=0 if split == "train" else 1)
        id_rows, _ = encode_all(ident, tok)
        rows += id_rows
        random.Random(0).shuffle(rows)
        lens = save(f"data/sft/{split}.npz", rows)
        n_target = int(sum(sum(m) for _, m in rows))
        stats[split] = {"source_rows": n0, "dropped_code": int(n0 - len(df)), "dropped": dropped, "shortened_to_fit": shortened,
                        "identity": len(id_rows), "conversations": len(rows), "tokens": int(lens.sum()),
                        "target_tokens": n_target, "mean_len": round(float(lens.mean()), 1),
                        "p95_len": int(np.percentile(lens, 95))}
        print(split, stats[split], flush=True)
    json.dump(stats, open("runs/phase9_sft_data.json", "w"), indent=2)
    # show one example exactly as the model sees it, with the masked part in [brackets]
    d = np.load("data/sft/train.npz")
    i0, i1 = d["offsets"][0], d["offsets"][1]
    ids, mask = d["ids"][i0:i1].tolist(), d["mask"][i0:i1].tolist()
    shown = "".join(tok.decode([t], skip_special_tokens=False) if m else
                    "[" + tok.decode([t], skip_special_tokens=False) + "]" for t, m in zip(ids, mask))
    print("\nexample ([...] = context, no loss):\n" + shown[:1200])


if __name__ == "__main__":
    main()
