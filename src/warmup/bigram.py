"""Phase 1.3: the bigram model — each character predicts the next using a lookup table."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.warmup.char_data import CharData

torch.manual_seed(1337)

# --- hyperparameters ---
batch_size = 32
block_size = 8
max_steps = 5000
eval_every = 500
eval_iters = 200
lr = 1e-3
device = "cuda" if torch.cuda.is_available() else "cpu"


class Bigram(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # A (V, V) table. Row i holds the scores ("logits") for which char follows char i.
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # (B, T) -> (B, T, V)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            # cross_entropy wants (N, V) scores and (N,) correct answers, so flatten B and T.
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                    # only the last position matters
            probs = F.softmax(logits, dim=-1)            # scores -> probabilities
            nxt = torch.multinomial(probs, num_samples=1)  # sample one char
            idx = torch.cat([idx, nxt], dim=1)           # append and repeat
        return idx


@torch.no_grad()
def estimate_loss(model, data):
    """Average loss over many batches, so the number isn't noisy."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = data.get_batch(split, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def sample(model, data, n=300):
    start = torch.zeros((1, 1), dtype=torch.long, device=device)  # ID 0 = '\n'
    return data.decode(model.generate(start, n)[0].tolist())


if __name__ == "__main__":
    data = CharData()
    model = Bigram(data.vocab_size).to(device)

    # Check 1: a fresh model should be roughly uniform, so loss ≈ ln(V).
    l0 = estimate_loss(model, data)
    print(f"initial loss: train {l0['train']:.4f} val {l0['val']:.4f}   expected ln({data.vocab_size}) = {math.log(data.vocab_size):.4f}")
    print("--- sample BEFORE training ---")
    print(sample(model, data, 200))

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            l = estimate_loss(model, data)
            print(f"step {step:5d}  train {l['train']:.4f}  val {l['val']:.4f}")
        if step == max_steps:
            break
        x, y = data.get_batch("train", batch_size, block_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)  # clear old gradients
        loss.backward()                  # compute new gradients
        opt.step()                       # nudge weights downhill

    print("--- sample AFTER training ---")
    print(sample(model, data, 300))
