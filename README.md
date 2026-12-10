<div align="center">

# Vehem 1.0

**A 110M-parameter chat model built completely from scratch: from raw web pages to a chat app, for $20 of GPU time.**

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-IdrisKulubi%2Fvehem--1.0-yellow)](https://huggingface.co/IdrisKulubi/vehem-1.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/params-110M-555)
![Tokens](https://img.shields.io/badge/pretraining-2.5B%20tokens-555)

[Quick start](#quick-start) · [Results](#results) · [How it was built](#how-it-was-built) · [Reproduce](#reproduce-it) · [Full report](REPORT.md) · [47 lessons learned](CHALLENGES.md)

<img src="report/figures/hero.svg" alt="Vehem 1.0: 2.5B clean tokens, 32,768-token BPE, 110M parameters, 1.5 h on one H100, 26.7% HellaSwag, 31 tokens/s on a laptop CPU, $20 total GPU cost" width="100%">

</div>

---

## What is this?

Vehem is a small language model I built end to end, as a way to really understand how models
like GPT and Llama are made. Nothing is borrowed except PyTorch and a few data tools:

- **Data:** I collected 4+ billion tokens of raw Wikipedia, Project Gutenberg books and Common Crawl
  web pages, and cleaned them down to **2.5 billion tokens** with my own pipeline (language ID, line
  cleaning, quality rules, deduplication, PII removal, benchmark decontamination).
- **Tokenizer:** my own byte-level BPE (32,768 tokens), which matches GPT-2's compression on this
  data with a 35% smaller vocabulary.
- **Model:** a Llama-style transformer (RoPE, RMSNorm, SwiGLU) written from scratch in under 300 lines of PyTorch.
- **Training:** a scaling-law study on free Kaggle GPUs, then **1.5 hours on one rented H100**.
- **Evaluation:** HellaSwag (checked against GPT-2 first), per-source validation loss, a memorization test.
- **Chat:** supervised fine-tuning on 102k conversations, plus a KV cache and a streaming web chat
  that runs on a laptop CPU.

Every number in this README comes from a saved log in [`runs/`](runs/). The full write-up is
[REPORT.md](REPORT.md), and every problem I hit (47 of them) is in [CHALLENGES.md](CHALLENGES.md).

> **Honest expectations:** Vehem is tiny by modern standards. It writes fluent English and follows
> the chat format, but it often gets facts wrong with full confidence and cannot do arithmetic.
> It's a learning project, not an assistant to rely on.

## At a glance

| | |
|---|---|
| **Parameters** | 110,119,680 (12 layers, 12 heads, d_model 768, context 1,024) |
| **Pretraining data** | 2.50B tokens: Wikipedia 1.17B · Gutenberg 0.73B · Common Crawl 0.59B |
| **Pretraining** | 4,768 steps × 524,288 tokens on 1× H100 in 1.53 h (~453k tokens/s, ~35% MFU) |
| **Final validation loss** | 3.2311 (scaling law predicted 2.787) |
| **HellaSwag** | **26.68%** vs GPT-2 124M 29.55% (same eval code) and 25% random |
| **Chat fine-tuning** | 102,076 conversations, 2 epochs, ~12 min on 1× H100 |
| **Inference** | ~31 tokens/s on a laptop CPU with the KV cache (22× faster than without) |
| **Total GPU cost** | **$20** of RunPod credit (scaling study and evals on free Kaggle T4s) |

## Quick start

### Chat with the released model

```bash
pip install torch tokenizers safetensors huggingface_hub
hf download IdrisKulubi/vehem-1.0 --local-dir vehem-1.0
cd vehem-1.0
python vehem.py                      # chat in the terminal
```

```python
from vehem import load, chat

model, tok = load(".")               # the chat model; load(".", base=True) gives the base model
reply = chat(model, tok, [{"role": "user", "content": "What is photosynthesis?"}],
             temperature=0.7, top_p=0.95, repetition_penalty=1.1, max_new=200)
print(reply)
```

### Run the web chat from this repo

```bash
git clone https://github.com/IdrisKulubi/vehem && cd vehem
python -m venv .venv && .venv/Scripts/activate      # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch tokenizers safetensors fastapi uvicorn numpy
# put the chat weights at checkpoints/sft/final.pt (see "Checkpoints" below), then:
python -m uvicorn src.serve:app --port 8000          # open http://localhost:8000
```

The page streams the reply token by token and has sliders for temperature, top-p and repetition
penalty. Long chats are trimmed from the oldest message so they always fit in 1,024 tokens.

## Results

### Pretraining

![Pretraining loss](report/figures/pretrain_loss.png)

Smooth from start to finish: no loss spikes, no restarts, and train and validation loss stay within
~0.06 of each other (no overfitting in one epoch).

### Scaling law: prediction vs reality

![Scaling law](report/figures/scaling.png)

Before renting the H100, I trained three small models (3M to 26M non-embedding parameters) and fitted
a power law to predict the big run: **2.787**. The real result was **3.2311**, 16% worse. A pure
power law has no floor, and I extrapolated 17× past my largest point, so the prediction was
optimistic. Writing it down beforehand is what made the miss measurable. ([CHALLENGES #45](CHALLENGES.md))

### Benchmarks

| | Vehem 1.0 | GPT-2 124M |
|---|---|---|
| HellaSwag acc_norm, all 10,042 | **26.68%** | 29.55% |
| … ActivityNet part | 32.32% | 34.75% |
| … WikiHow part | 23.99% | 27.06% |
| … without 3 examples flagged by decontamination | 26.69% | 29.53% |

| Validation loss (all 13.05M held-out tokens) | Loss | Perplexity |
|---|---|---|
| Wikipedia | 3.021 | 20.5 |
| Books (Gutenberg) | 3.382 | 29.4 |
| Web (Common Crawl) | 3.477 | 32.4 |
| **Overall** | **3.241** | **25.6** |

I ran GPT-2 through my HellaSwag code first: 29.55% matches its published score, so the comparison
is fair. Vehem is clearly above chance but below GPT-2, which saw far more text.

### Chat fine-tuning

![SFT loss](report/figures/sft_loss.png)

| You ask | Base model (before SFT) | Vehem 1.0 (after SFT) |
|---|---|---|
| Who are you? | *"Who are you? Goblin Who are you? Goblin…"* (never stops) | *"I'm Vehem 1.0, a small model with about 110 million parameters… Because I'm small, I often get facts wrong, so please double-check anything important."* |
| Are you ChatGPT? | *"Are you ChatGPT?BNNN?BNNN?…"* | *"I'm not ChatGPT. My name is Vehem 1.0, and I was created by Idris Kulubi."* |
| What is the capital of France? | invents provinces | *"The capital of France is Paris."* |
| 3 apples, eat one: how many left? | — | *"…3 - 3 = 4 apples… The answer is: 4"* 🙃 |

The chat format and identity are learned well; reasoning is not (expected at this size). The second
epoch mostly memorized conversations: training loss fell sharply while validation barely moved.

### Fast generation with a KV cache

![KV cache](report/figures/kvcache.png)

Without a cache, every new token re-reads the whole conversation, so generation slows down as it goes.
With it, the cost per token stays flat: 1,000 tokens in 73 s instead of 1,586 s on a laptop CPU,
with bit-identical output.

## How it was built

```mermaid
flowchart LR
    A[Raw data<br/>Wikipedia · Gutenberg · Common Crawl<br/>~4B tokens] --> B[Cleaning pipeline<br/>8 stages]
    B --> C[Clean corpus<br/>2.5B tokens]
    C --> D[BPE tokenizer<br/>32,768 tokens]
    D --> E[Token shards<br/>25 × 100M]
    E --> F[Scaling study<br/>Kaggle T4]
    F --> G[Pretraining<br/>1× H100, 1.5 h]
    G --> H[Evaluation<br/>HellaSwag · val loss]
    G --> I[SFT<br/>102k chats]
    I --> J[Serving<br/>KV cache · FastAPI · web chat]
```

### 1. Data cleaning

Common Crawl needed the most work: only 21% of the raw pages survive.

| Stage | Common Crawl pages left |
|---|---|
| Raw (150 WET files) | 3,214,534 |
| Language ID (fastText NLLB, 3 windows, ≥ 0.65) | 1,308,041 |
| Line cleaning (menus, cookie banners, 2,950 boilerplate lines) | 1,133,107 |
| Quality rules (Gopher-style) | 841,064 |
| Repetition rules | 729,349 |
| Exact dedup (SHA-1) | 699,872 |
| Near dedup (MinHash LSH, Jaccard ≥ 0.8) | **678,793** |

Then PII replacement (`<EMAIL>`, `<PHONE>`, `<IP>`) and a 13-gram decontamination check against
HellaSwag. Some things I learned the hard way: a standard "lines end in punctuation" rule dropped
*all* my best web pages, English books came out as Cantonese from the language ID model until I
lowercased them, and 56% of web text characters were navigation menus.

### 2. Tokenizer

Byte-level BPE with the GPT-4 pre-split regex, trained on a 1.5B-character sample. Five special
tokens for documents and chat: `<|endoftext|> <|pad|> <|user|> <|assistant|> <|end|>`.

| Characters per token | Vehem (32,768) | GPT-2 (50,257) |
|---|---|---|
| Wikipedia | 4.37 | 4.51 |
| Books | **3.99** | 3.75 |
| Web | **4.62** | 4.59 |

### 3. Architecture

```mermaid
flowchart TB
    T[token ids] --> E[Token embedding 32,768 × 768]
    E --> B1
    subgraph B1 [Transformer block × 12]
        direction TB
        N1[RMSNorm] --> AT[Causal self-attention<br/>12 heads × 64, RoPE on q and k]
        AT --> R1((+))
        R1 --> N2[RMSNorm] --> M[SwiGLU MLP<br/>768 → 2,048 → 768]
        M --> R2((+))
    end
    B1 --> NF[Final RMSNorm]
    NF --> H[Output head<br/>tied to the embedding]
    H --> L[next-token probabilities]
```

No biases anywhere; residual-branch weights initialised smaller by 1/√(2·12) so the residual stream
keeps a steady size through all 12 blocks. The tied output head saves 25.2M parameters (23% of the model).

### 4. Training

Before spending money: initial loss checked against theory (10.54 vs ln 32,768 = 10.40 plus a
predicted 0.15), one batch overfitted to 0.0006, and kill-and-resume reproduced 40 losses exactly.
Then three scaling runs on Kaggle, a 40-step smoke test on the H100 to pick the batch size, and
the main run: bf16, `torch.compile`, AdamW (β 0.9/0.95, weight decay 0.1), LR 6e-4 with warmup
and cosine decay, gradient clipping at 1.0.

### 5. Chat fine-tuning

```
<|endoftext|><|user|>What is photosynthesis?<|end|><|assistant|>Photosynthesis is…<|end|>
```

The loss only counts the assistant's tokens and its `<|end|>`, so the model learns to answer and to
stop, not to imitate users. Long conversations are cut at a whole-round boundary so no reply loses
its `<|end|>`. 1,000 generated identity conversations teach it its name and its limits.

## Tech stack

| Area | Tools |
|---|---|
| Model and training | **PyTorch** (`scaled_dot_product_attention`, `torch.compile`, bf16/fp16 autocast, fused AdamW) |
| Tokenizer | Hugging Face **tokenizers** (byte-level BPE), plus a hand-written BPE for learning |
| Data collection | `wikiextractor`, Gutenberg mirror, Common Crawl WET files (`warcio`) |
| Data cleaning | **fastText** language ID (NLLB `lid218e`), **datasketch** MinHash LSH, `regex`, NumPy memmaps |
| Evaluation | HellaSwag, GPT-2 via `transformers` (validation only), pandas, matplotlib |
| Serving | **FastAPI** + Uvicorn, Server-Sent Events, a plain HTML/JS chat page |
| Compute | Laptop CPU (i7-1255U) for data and tests · **Kaggle** T4 for the scaling study · **RunPod** H100 SXM for training |
| Release | `safetensors`, Hugging Face Hub |

## Repository layout

```
vehem/
├── src/
│   ├── warmup/          Phase 1: bigram → full char-level GPT on Tiny Shakespeare
│   ├── collect/         Phase 2: Wikipedia, Gutenberg and Common Crawl downloaders
│   ├── clean/           Phase 3: normalize → langid → lines → quality → repetition → dedup → near-dedup → PII, + decontam
│   ├── tokenizer/       Phase 4: hand-written BPE, production tokenizer, encoding into shards
│   ├── model.py         Phase 5: the Llama-style GPT (+ KV cache, Phase 10)
│   ├── loader.py        Phase 6: memory-mapped random-window data loader
│   ├── train.py         Phase 6/7: training loop (accumulation, mixed precision, resume)
│   ├── scaling.py       Phase 6: scaling-law fit and prediction
│   ├── eval/            Phase 8: val loss per source, HellaSwag, samples, memorization
│   ├── sft_data.py      Phase 9: chat template + loss mask
│   ├── sft_identity.py  Phase 9: "I'm Vehem 1.0" conversations
│   ├── sft.py           Phase 9: fine-tuning loop
│   ├── generate.py      Phase 10: temperature / top-k / top-p / repetition penalty
│   ├── serve.py         Phase 10: FastAPI streaming chat server
│   ├── chat.html        Phase 10: the web chat page
│   └── report_figures.py  figures for this README and the report
├── kaggle/              notebooks + bundle scripts for free Kaggle GPUs
├── runpod/              scripts for the rented H100 (setup, smoke test, train, SFT)
├── hf/                  Hugging Face release builder and model card
├── runs/                every run's logs and results (the source of every number)
├── eval/                generated samples and the memorization test
├── report/figures/      the charts above
├── tokenizer/           tokenizer.json
├── REPORT.md            the full write-up
└── CHALLENGES.md        47 problems: the challenge → how I solved it → what I learned
```

`data/` (raw and cleaned text, ~80 GB at peak) and `checkpoints/` are not in git.

## Reproduce it

Each phase is a set of plain Python modules. Rough order:

```bash
# Phase 2-3: collect and clean (laptop CPU, many hours, ~80 GB of disk at peak)
python -m src.collect.wiki ; python -m src.collect.gutenberg ; python -m src.collect.cc_wet
python -m src.clean.normalize ; python -m src.clean.langid ; python -m src.clean.lines
python -m src.clean.quality ; python -m src.clean.repetition ; python -m src.clean.dedup
python -m src.clean.near_dedup ; python -m src.clean.pii ; python -m src.clean.decontam

# Phase 4: tokenizer and shards
python -m src.tokenizer.train_tokenizer
python -m src.tokenizer.encode tokenize && python -m src.tokenizer.encode shard

# Phase 6-7: checks, then pretraining on a GPU (see runpod/README.md for the H100 walkthrough)
python -m src.train --config tiny --name tiny_overfit --overfit --max-steps 200
bash runpod/setup.sh && bash runpod/train.sh 64

# Phase 8: evaluation
python -m src.eval.val_sets && python -m src.eval.val_loss && python -m src.eval.hellaswag

# Phase 9: chat fine-tuning
python -m src.sft_data && bash runpod/sft.sh

# Phase 10: chat
python -m uvicorn src.serve:app --port 8000
```

Each module's docstring explains its options. [runpod/README.md](runpod/README.md) and
[kaggle/README.md](kaggle/README.md) walk through the GPU steps.

### Checkpoints

The training scripts write PyTorch checkpoints to `checkpoints/` (not in git). To use the released
weights with this repo's code instead, download them from
[Hugging Face](https://huggingface.co/IdrisKulubi/vehem-1.0); `vehem.py` there loads them directly.

## Limitations

- Confidently wrong facts, no arithmetic, weak instruction following beyond simple questions.
- English only; never saw code.
- Trained partly on filtered web text, so it can reproduce biased or false content. No safety tuning.
- 1,024-token context.

## Data and licences

Code and weights: **Apache-2.0** ([LICENSE](LICENSE)). The training data keeps its own terms:
Wikipedia (CC BY-SA), Project Gutenberg (public domain in the US), Common Crawl (Common Crawl terms of
use), [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (Apache-2.0).
The raw and cleaned text is not redistributed here.

## Acknowledgements

Built while learning from the open work of many others: Andrej Karpathy's nanoGPT and
"Let's build GPT" lessons, the Llama architecture papers, DeepMind's Gopher quality rules,
the FineWeb data-cleaning write-ups, the HellaSwag authors, and Hugging Face's smol-smoltalk dataset.

## Citation

```bibtex
@misc{kulubi2026vehem,
  title  = {Vehem 1.0: a 110M-parameter language model trained from scratch},
  author = {Kulubi, Idris},
  year   = {2026},
  url    = {https://github.com/IdrisKulubi/vehem}
}
```
