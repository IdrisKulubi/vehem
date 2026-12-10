"""Phase 10.1: sampling, with or without the KV cache.

    from src.generate import generate
    for tok_id in generate(model, ids, temperature=0.8, top_k=50, top_p=0.95, stop_id=END): ...

Each step turns the model's scores (logits) for the next token into a choice:
  temperature  divide the scores: <1 sharpens (safer, duller), >1 flattens (wilder). 0 = greedy (argmax)
  top_k        keep only the k highest-scoring tokens
  top_p        keep the smallest set of tokens whose probabilities add up to p ("nucleus")
  repetition_penalty  make tokens that already appeared less likely (fights greedy loops)
It's a generator: it yields each new token id as soon as it's chosen (needed for streaming).
"""
import torch
import torch.nn.functional as F

from src.model import KVCache


def pick(logits, temperature, top_k, top_p):
    """logits: (vocab,) float -> one token id."""
    if temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k:
        v = torch.topk(logits, min(top_k, logits.size(-1))).values
        logits[logits < v[-1]] = -float("inf")
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, -1)
        drop = probs.cumsum(-1) - probs > top_p          # tokens AFTER the set reaching top_p
        sorted_logits[drop] = -float("inf")
        logits = torch.full_like(logits, -float("inf")).scatter(0, idx, sorted_logits)
    return int(torch.multinomial(F.softmax(logits, -1), 1))


@torch.inference_mode()
def generate(model, ids, max_new=200, temperature=0.8, top_k=50, top_p=0.95,
             repetition_penalty=1.0, stop_id=None, use_cache=True):
    """ids: list of prompt token ids. Yields new token ids (stop_id is NOT yielded)."""
    device = next(model.parameters()).device
    seq = list(ids)
    max_new = min(max_new, model.c.block_size - len(seq))     # the cache can't go past 1,024 positions
    cache = KVCache(model.c.n_layer) if use_cache else None
    x = torch.tensor([seq], device=device)                    # first step: the whole prompt ("prefill")
    for _ in range(max_new):
        logits, _ = model(x, cache=cache) if use_cache else model(x)
        logits = logits[0, -1].float()
        if repetition_penalty != 1.0:
            seen = torch.tensor(sorted(set(seq)), device=device)
            s = logits[seen]                                  # CTRL-style: shrink positive scores,
            logits[seen] = torch.where(s > 0, s / repetition_penalty, s * repetition_penalty)  # grow negative
        nxt = pick(logits, temperature, top_k, top_p)
        if nxt == stop_id:
            return
        seq.append(nxt)
        yield nxt
        # with the cache: feed ONLY the new token. Without: feed everything again.
        x = torch.tensor([[nxt]], device=device) if use_cache else torch.tensor([seq], device=device)
