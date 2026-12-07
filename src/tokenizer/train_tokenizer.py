"""Phase 4.2: train the production BPE tokenizer (Hugging Face `tokenizers`, written in Rust).

    python -m src.tokenizer.train_tokenizer sample      # ~1.5 GB training sample + held-out eval text
    python -m src.tokenizer.train_tokenizer train       # -> tokenizer/tokenizer.json (vocab 32,768)
    python -m src.tokenizer.train_tokenizer report      # compression vs GPT-2, longest tokens, checks

Design choices:
  * Byte-level BPE with GPT-4's regex pre-split (Phase 4.1 showed why: no phrase/punctuation junk).
  * Vocab 32,768: a power of two, and < 65,536 so every id fits in uint16 (half the disk of int32).
  * Reserved tokens with fixed ids 0-7:
      special (hidden by default when decoding): <|endoftext|> <|pad|> <|user|> <|assistant|> <|end|>
      placeholders (normal tokens, always shown): <EMAIL> <PHONE> <IP> - one token each instead of ~7.
  * The sample takes a random slice of EVERY book and a share of every file - Phase 4.1's 1 MB
    sample was one Bible slice, and its phrases became tokens.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import time

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from src.tokenizer.my_bpe import GPT4_PAT

CLEAN = "data/clean/08_pii/kept"
OUT_DIR = "tokenizer"
SAMPLE = "data/tokenizer/train_sample.txt.gz"
EVAL = "data/tokenizer/eval_{}.txt"
VOCAB = 32768
SPECIAL = ["<|endoftext|>", "<|pad|>", "<|user|>", "<|assistant|>", "<|end|>"]
PLACEHOLDERS = ["<EMAIL>", "<PHONE>", "<IP>"]


def is_eval(doc_id):
    """1% of docs, chosen by hash of the id, never go into the tokenizer's training sample."""
    return int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 100 == 0


def docs(source):
    for p in sorted(glob.glob(f"{CLEAN}/{source}/*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


# ------------------------------------------------------------------ 1. sample
def sample(frac, seed, eval_mb):
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(SAMPLE), exist_ok=True)
    total = 0
    with gzip.open(SAMPLE, "wt", encoding="utf-8") as out:
        for src in ("wikipedia", "gutenberg", "cc"):
            n_chars, n_docs = 0, 0
            ev, ev_chars = open(EVAL.format(src), "w", encoding="utf-8"), 0
            for d in docs(src):
                t = d["text"]
                if is_eval(d["id"]):
                    if ev_chars < eval_mb * 1e6:
                        ev.write(t + "\n\n")
                        ev_chars += len(t)
                    continue
                if src == "gutenberg":
                    # every book contributes a random slice of `frac` of its length
                    k = int(len(t) * frac)
                    start = rng.randrange(max(1, len(t) - k))
                    t = t[start:start + k]
                elif rng.random() >= frac:
                    continue
                # one doc per line in the sample file: escape newlines so lines = docs
                out.write(t.replace("\\", "\\\\").replace("\n", "\\n") + "\n")
                n_chars += len(t)
                n_docs += 1
            ev.close()
            total += n_chars
            print(f"  {src:<10} {n_docs:>8,} docs  {n_chars / 1e6:>7,.0f}M chars   eval {ev_chars / 1e6:.1f}M chars",
                  flush=True)
    print(f"sample: {total / 1e9:.2f}B chars -> {SAMPLE}")


def sample_texts():
    with gzip.open(SAMPLE, "rt", encoding="utf-8") as f:
        for line in f:
            yield line[:-1].replace("\\n", "\n").replace("\\\\", "\\")


# ------------------------------------------------------------------ 2. train
def build_empty():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(GPT4_PAT.pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def train(vocab, out_path):
    tok = build_empty()
    # All 8 reserved tokens go through the trainer so they get ids 0-7 and the vocab is exactly
    # `vocab`. (Adding the placeholders as normal tokens before training let the trainer
    # renumber them: ids 11267 / 9728 / 32768 and a 32,769 vocab.)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=SPECIAL + PLACEHOLDERS, min_frequency=2,
        show_progress=True, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    t = time.time()
    tok.train_from_iterator(sample_texts(), trainer=trainer)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tok.save(out_path)
    unspecial_placeholders(out_path)
    print(f"trained in {time.time() - t:.0f} s; vocab {Tokenizer.from_file(out_path).get_vocab_size():,} -> {out_path}")


def unspecial_placeholders(path):
    """The trainer marks every reserved token 'special', and decode() hides special tokens.
    <EMAIL>/<PHONE>/<IP> must stay visible, so switch their flag off in the saved file."""
    j = json.load(open(path, encoding="utf-8"))
    for t in j["added_tokens"]:
        if t["content"] in PLACEHOLDERS:
            t["special"] = False
    json.dump(j, open(path, "w", encoding="utf-8"), ensure_ascii=False)


# ------------------------------------------------------------------ 3. report
def report(path):
    import tiktoken
    tok = Tokenizer.from_file(path)
    gpt2 = tiktoken.get_encoding("gpt2")
    print(f"vocab size: {tok.get_vocab_size():,}  (max id {tok.get_vocab_size() - 1} < 65,536: fits uint16)")
    print("reserved ids:", {t: tok.token_to_id(t) for t in SPECIAL + PLACEHOLDERS})

    print("\ncharacters per token on held-out text (higher = better compression)")
    print(f"  {'source':<10} {'ours':>6} {'GPT-2':>6}  {'ours/GPT-2':>10}")
    for src in ("wikipedia", "gutenberg", "cc"):
        text = open(EVAL.format(src), encoding="utf-8").read()
        ours = len(text) / len(tok.encode(text).ids)
        theirs = len(text) / len(gpt2.encode(text, disallowed_special=()))
        print(f"  {src:<10} {ours:>6.2f} {theirs:>6.2f}  {ours / theirs:>9.1%}")

    vocab = tok.get_vocab()
    dec = decoders.ByteLevel()
    longest = sorted(vocab, key=lambda t: -len(dec.decode([t])))[:25]
    print("\nlongest tokens:", " | ".join(repr(dec.decode([t])) for t in longest))

    print("\nchecks:")
    for s in ["Contact <EMAIL> or <PHONE>.", "127 + 677 = 804", " strawberry", "Habari yako, rafiki?",
              "naïve café 🍓", "end of doc<|endoftext|>Next doc"]:
        e = tok.encode(s)
        print(f"  {s!r:<34} {len(e.ids):>3} tokens  {e.tokens}")
        print(f"  {'':<34}     decode -> {tok.decode(e.ids)!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["sample", "train", "report"])
    p.add_argument("--frac", type=float, default=0.14)      # ~14% of 10.8B chars ~ 1.5 GB
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-mb", type=float, default=10)
    p.add_argument("--vocab", type=int, default=VOCAB)
    p.add_argument("--out", default=f"{OUT_DIR}/tokenizer.json")
    a = p.parse_args()
    if a.step == "sample":
        sample(a.frac, a.seed, a.eval_mb)
    elif a.step == "train":
        train(a.vocab, a.out)
    else:
        report(a.out)
