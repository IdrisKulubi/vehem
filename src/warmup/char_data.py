"""Phase 1: character-level tokenizer and batching for tiny Shakespeare."""
import torch

DATA_PATH = "data/raw/shakespeare.txt"


class CharData:
    def __init__(self, path=DATA_PATH, train_frac=0.9):
        with open(path, encoding="utf-8") as f:
            self.text = f.read()

        # Vocabulary = every distinct character in the text, sorted so IDs are stable.
        self.chars = sorted(set(self.text))
        self.vocab_size = len(self.chars)

        # Two lookup tables: character -> integer ID, and back.
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

        # Encode the whole book once as one long 1-D tensor of IDs.
        data = torch.tensor(self.encode(self.text), dtype=torch.long)

        # First 90% for training, last 10% for validation (a contiguous split,
        # so the model is validated on passages it has never seen).
        n = int(train_frac * len(data))
        self.train, self.val = data[:n], data[n:]

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def get_batch(self, split, batch_size, block_size, device="cpu"):
        data = self.train if split == "train" else self.val
        # Pick batch_size random starting positions.
        ix = torch.randint(len(data) - block_size, (batch_size,))
        # x = a window of block_size characters; y = the same window shifted by one.
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
        return x.to(device), y.to(device)


if __name__ == "__main__":
    d = CharData()
    print(f"characters in text: {len(d.text):,}")
    print(f"vocab size: {d.vocab_size}")
    print(f"vocab: {''.join(d.chars)!r}")
    print(f"train tokens: {len(d.train):,}   val tokens: {len(d.val):,}")
    print("encode('hii there') =", d.encode("hii there"))
    print("round trip ok:", d.decode(d.encode("hii there")) == "hii there")
    x, y = d.get_batch("train", batch_size=2, block_size=8)
    print("x[0] =", x[0].tolist(), repr(d.decode(x[0].tolist())))
    print("y[0] =", y[0].tolist(), repr(d.decode(y[0].tolist())))
