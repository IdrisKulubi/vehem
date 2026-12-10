"""Shared helpers for Phase 8 evaluation: load a checkpoint and the tokenizer."""
import os

import torch
from tokenizers import Tokenizer

from src.model import GPT, GPTConfig

TOKENIZER = "tokenizer/tokenizer.json"
FINAL_CKPT = "checkpoints/main/ckpt_004767.pt"


def device_and_threads():
    if torch.cuda.is_available():
        return "cuda"
    torch.set_num_threads(os.cpu_count())      # CPU: use every core for the matrix maths
    return "cpu"


def load_model(path=FINAL_CKPT, device="cpu"):
    """Rebuild the model from the config saved inside the checkpoint, then load its weights.
    We ignore the optimizer state: evaluation never updates weights."""
    s = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**s["config"]))
    model.load_state_dict(s["model"])
    return model.to(device).eval(), s["step"]


def load_tokenizer():
    return Tokenizer.from_file(TOKENIZER)
