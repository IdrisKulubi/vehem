"""Phase 8.3: a FIXED prompt set, 3 samples each at temperature 0.8, saved to eval/samples_step<N>.md.

    python -m src.eval.samples                     # final checkpoint
    python -m src.eval.samples --ckpt <path>       # any other checkpoint: same prompts, same seed

Fixed prompts + fixed seed = you can compare checkpoints (or SFT later) side by side.
Temperature 0.8: a bit sharper than the model's raw probabilities (1.0), less repetitive than greedy (0).
"""
import argparse
import os
import time

import torch

from src.eval.common import FINAL_CKPT, device_and_threads, load_model, load_tokenizer

PROMPTS = [
    # factual: does it know things?
    ("factual", "The capital of France is"),
    ("factual", "The largest planet in the solar system is"),
    ("factual", "Water is made of hydrogen and"),
    ("factual", "The Second World War ended in"),
    # Wikipedia style
    ("wikipedia", "Albert Einstein was a"),
    ("wikipedia", "Nairobi is the capital city of"),
    ("wikipedia", "The Python programming language"),
    ("wikipedia", "Photosynthesis is the process by which"),
    # story / book style
    ("story", "Once upon a time, in a small village,"),
    ("story", "It was a dark and stormy night"),
    ("story", "The old man looked at the sea and said"),
    ("book", "Chapter 1\n\nThe morning sun"),
    # reasoning / maths
    ("reasoning", "If I have 3 apples and eat one, I have"),
    ("reasoning", "2 + 2 ="),
    ("reasoning", "The opposite of hot is"),
    # web style
    ("web", "Top 10 tips for a healthy lifestyle:"),
    ("web", "Click here to subscribe to our newsletter"),
    # NOT in the data: code, chat, Swahili (language filter kept English only)
    ("unseen", "def fibonacci(n):"),
    ("unseen", "User: Hi! How are you today?\nAssistant:"),
    ("unseen", "Habari za asubuhi, rafiki yangu."),
]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=FINAL_CKPT)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = device_and_threads()
    model, step = load_model(a.ckpt, device)
    tok = load_tokenizer()
    torch.manual_seed(a.seed)
    os.makedirs("eval", exist_ok=True)
    out = f"eval/samples_step{step}.md"
    lines = [f"# Vehem samples, step {step}", "",
             f"Checkpoint `{a.ckpt}`; {a.n} samples per prompt, temperature {a.temperature}, "
             f"{a.tokens} new tokens, no top-k, seed {a.seed}. **Bold** = the prompt.", ""]
    t0 = time.time()
    for cat, prompt in PROMPTS:
        ids = tok.encode(prompt).ids
        idx = torch.tensor([ids] * a.n, dtype=torch.long, device=device)   # n samples in one batch
        gen = model.generate(idx, a.tokens, temperature=a.temperature)
        lines += [f"## [{cat}] {prompt!r}", ""]
        for row in gen.tolist():
            # keep <|endoftext|> visible: it marks where the model ended one document and began another
            cont = tok.decode(row[len(ids):], skip_special_tokens=False)
            text = f"**{prompt}**{cont}".replace("\n", " / ")
            lines += [f"- {text}", ""]
        print(f"  {cat:9s} {prompt[:40]!r} done ({time.time() - t0:.0f} s)", flush=True)
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
