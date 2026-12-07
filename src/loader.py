"""Phase 6.1: feed the model (input, target) batches from the uint16 token shards.

    python -m src.loader          # check: decode a batch and confirm y is x shifted by one token

How it works: each shard is memory-mapped (numpy reads only the bytes we touch, so 5 GB of
shards cost ~0 RAM). A batch is B random windows of T+1 consecutive tokens:
    window = t0 t1 t2 ... tT
    x      = t0 t1 ... t(T-1)      what the model reads
    y      = t1 t2 ...  tT         what it must predict: at every position, the NEXT token
So one window of T+1 tokens gives T training examples at once, one per position.

Random windows (instead of reading the shards in order) are simple, need no bookkeeping, and
the shards were already shuffled by document in Phase 4. The cost: a few tokens get seen twice
and a few never, in one pass. For 2.5B tokens that's fine.
Windows can cross <|endoftext|>: the model then learns that after EOT a new, unrelated text
starts (as GPT-2/nanoGPT do).
"""
import glob

import numpy as np
import torch


class Loader:
    def __init__(self, pattern, B, T, device, seed=0):
        self.paths = sorted(glob.glob(pattern))
        assert self.paths, f"no shards match {pattern}"
        self.shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.paths]
        sizes = np.array([len(s) for s in self.shards], dtype=np.float64)
        self.p = sizes / sizes.sum()          # pick shards by size: every token equally likely
        self.B, self.T, self.device = B, T, device
        self.rng = np.random.default_rng(seed)  # own RNG so its state can be checkpointed
        self.tokens = int(sizes.sum())

    def batch(self):
        data = self.shards[self.rng.choice(len(self.shards), p=self.p)]
        ix = self.rng.integers(0, len(data) - self.T - 1, self.B)
        w = np.stack([data[i:i + self.T + 1] for i in ix]).astype(np.int64)
        # w[:, 1:] is a strided VIEW (each row skips its first element), not a compact block of
        # memory; .view(-1) in the loss refuses it. ascontiguousarray makes real copies.
        x = torch.from_numpy(np.ascontiguousarray(w[:, :-1]))
        y = torch.from_numpy(np.ascontiguousarray(w[:, 1:]))
        if self.device.startswith("cuda"):     # pinned memory -> faster, async copy to the GPU
            return x.pin_memory().to(self.device, non_blocking=True), \
                   y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    # resume support: the data stream continues where it stopped instead of repeating
    def state(self):
        return self.rng.bit_generator.state

    def load_state(self, s):
        self.rng.bit_generator.state = s


if __name__ == "__main__":
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    L = Loader("data/tokens/train_*.bin", B=2, T=24, device="cpu", seed=0)
    print(f"{len(L.paths)} shards, {L.tokens:,} tokens")
    x, y = L.batch()
    print("x shape", tuple(x.shape), x.dtype)
    assert torch.equal(x[:, 1:], y[:, :-1]), "y must be x shifted left by one"
    for i in range(2):
        print(f"\nrow {i}")
        print("  x:", tok.decode(x[i].tolist(), skip_special_tokens=False).replace("\n", "\\n"))
        print("  y:", tok.decode(y[i].tolist(), skip_special_tokens=False).replace("\n", "\\n"))
    print("\nposition by position (first 8): x token -> y token (the target)")
    for a, b in zip(x[0, :8].tolist(), y[0, :8].tolist()):
        print(f"  {tok.decode([a], skip_special_tokens=False)!r:>16} -> {tok.decode([b], skip_special_tokens=False)!r}")
    # resume check: same RNG state -> same next batch
    s = L.state(); a = L.batch()[0]; L.load_state(s); b = L.batch()[0]
    assert torch.equal(a, b)
    print("\nOK: y = x shifted by one, and a restored loader state replays the same batch")
