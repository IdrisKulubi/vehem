"""Phase 11: build the Hugging Face release folder hf_release/ (gitignored).

    python hf/make_release.py

hf_release/
  README.md            model card (hf/MODEL_CARD.md)
  config.json          architecture + special tokens
  model.safetensors    Vehem 1.0 chat model (SFT, checkpoints/sft/final.pt)
  base/model.safetensors  the pretrained base model (checkpoints/main/ckpt_004767.pt), no chat format
  tokenizer.json       byte-level BPE, 32,768 tokens
  vehem.py             ONE self-contained file: model + KV cache + sampling + load() + chat()
                       (built from src/model.py and src/generate.py, so it can't drift from training)
  figures/*.png        the report figures shown in the card
Weights are stored in fp32, without optimizer state; the tied output head is stored once.
"""
import json
import os
import re
import shutil

import torch
from safetensors.torch import save_file

OUT = "hf_release"
SOURCES = {"": "checkpoints/sft/final.pt", "base": "checkpoints/main/ckpt_004767.pt"}


def build_vehem_py():
    model = open("src/model.py", encoding="utf-8").read()
    model = model.split("\n# ------------------------------------------------------------------ checks")[0]
    gen = open("src/generate.py", encoding="utf-8").read()
    gen = re.sub(r'^""".*?"""\n', "", gen, flags=re.S)                 # drop its docstring
    gen = gen.replace("import torch\nimport torch.nn.functional as F\n\nfrom src.model import KVCache\n", "")
    head = ('"""Vehem 1.0: a 110M-parameter Llama-style language model trained from scratch by Idris Kulubi.\n\n'
            '    pip install torch tokenizers safetensors\n'
            '    python vehem.py            # chat in the terminal, from this folder\n\n'
            '    from vehem import load, chat\n'
            '    model, tok = load(".")\n'
            '    print(chat(model, tok, [{"role": "user", "content": "Who are you?"}]))\n\n'
            'Built from the training repo\'s src/model.py + src/generate.py."""\n')
    model = re.sub(r'^""".*?"""\n', head, model, count=1, flags=re.S)
    tail = open("hf/vehem_tail.py", encoding="utf-8").read()
    return model.rstrip() + "\n\n\n# ---------------------------------------------------------------- sampling (src/generate.py)\n" + gen + tail


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(f"{OUT}/base")
    for sub, ck in SOURCES.items():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        sd = {k: v.contiguous() for k, v in s["model"].items() if k != "lm_head.weight"}
        assert torch.equal(s["model"]["lm_head.weight"], s["model"]["tok_emb.weight"]), "head not tied?"
        save_file(sd, os.path.join(OUT, sub, "model.safetensors"),
                  metadata={"source_checkpoint": ck, "step": str(s["step"])})
        cfg = s["config"]
    json.dump({"model_type": "vehem", "architecture": "Llama-style decoder (RoPE, RMSNorm, SwiGLU, tied embeddings)",
               **{k: cfg[k] for k in ("vocab_size", "block_size", "n_layer", "n_head", "d_model")},
               "mlp_hidden": 2048, "n_params": 110119680, "dtype": "float32",
               "special_tokens": {"<|endoftext|>": 0, "<|pad|>": 1, "<|user|>": 2, "<|assistant|>": 3, "<|end|>": 4},
               "chat_template": "<|endoftext|><|user|>{message}<|end|><|assistant|>{reply}<|end|>"},
              open(f"{OUT}/config.json", "w"), indent=2)
    shutil.copy("tokenizer/tokenizer.json", OUT)
    open(f"{OUT}/vehem.py", "w", encoding="utf-8").write(build_vehem_py())
    shutil.copy("hf/MODEL_CARD.md", f"{OUT}/README.md")
    shutil.copytree("report/figures", f"{OUT}/figures")
    for root, _, files in os.walk(OUT):
        for f in files:
            p = os.path.join(root, f)
            print(f"{os.path.getsize(p) / 1e6:9.1f} MB  {p}")


if __name__ == "__main__":
    main()
