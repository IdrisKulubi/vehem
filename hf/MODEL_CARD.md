---
license: apache-2.0
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- from-scratch
- llama-style
- small-language-model
- educational
- chat
datasets:
- HuggingFaceTB/smol-smoltalk
---

# Vehem 1.0

![Vehem 1.0 at a glance](figures/hero.svg)

**A 110M-parameter chat model trained from scratch**: data collection, cleaning, tokenizer,
architecture, pretraining, evaluation, chat fine-tuning and serving, all built by
[Idris Kulubi](https://github.com/IdrisKulubi) as a learning project. Total GPU cost: **$20**.

Code, full report and the 47 problems solved along the way: **https://github.com/IdrisKulubi/vehem**

> Vehem is small. It writes fluent English and follows the chat format, but it **often states
> wrong facts with confidence** and cannot do arithmetic. Use it to learn and experiment, not as a
> source of truth.

## Quick start

```bash
pip install torch tokenizers safetensors huggingface_hub
hf download IdrisKulubi/vehem-1.0 --local-dir vehem-1.0
cd vehem-1.0 && python vehem.py          # chat in the terminal
```

```python
from vehem import load, chat

model, tok = load(".")                    # chat model; load(".", base=True) for the base model
print(chat(model, tok, [{"role": "user", "content": "Who are you?"}],
           temperature=0.7, top_p=0.95, repetition_penalty=1.1, max_new=200))
# -> "I'm Vehem 1.0, a small language model built from scratch by Idris Kulubi. ..."
```

`vehem.py` is one self-contained file (model, KV cache, sampling, loader). It runs fine on a CPU:
about 31 tokens/s on a laptop i7-1255U. This is a plain PyTorch model, **not** a `transformers`
architecture, so `AutoModel` won't load it.

## Files

| File | What it is |
|---|---|
| `model.safetensors` | **Vehem 1.0 chat model** (pretrained + SFT), fp32, 110.1M parameters |
| `base/model.safetensors` | The pretrained base model before chat tuning: continues text, doesn't chat |
| `tokenizer.json` | Byte-level BPE, 32,768 tokens (Hugging Face `tokenizers` format) |
| `config.json` | Architecture and special tokens |
| `vehem.py` | Model code + `load()` + `chat()` + a terminal chat |

## Model

| | |
|---|---|
| Architecture | Decoder-only transformer, Llama-style: RoPE, RMSNorm (pre-norm), SwiGLU MLP, no biases, tied input/output embeddings |
| Size | 110,119,680 parameters: 12 layers, 12 heads, d_model 768, MLP hidden 2,048 |
| Context | 1,024 tokens |
| Tokenizer | Byte-level BPE, GPT-4 pre-split regex, vocab 32,768, trained on the same data |
| Chat format | `<\|endoftext\|><\|user\|>message<\|end\|><\|assistant\|>reply<\|end\|>` |

## Training

**Pretraining:** 2.50B tokens, about 1 epoch, of cleaned English:

| Source | Tokens | Notes |
|---|---|---|
| Wikipedia (English, Dec 2026 dump) | 1.17B | 746,670 articles |
| Project Gutenberg | 0.73B | 7,902 public-domain books |
| Common Crawl (CC-MAIN-2026-47, 150 WET files) | 0.59B | 678,793 pages kept of 3.2M (language ID, line cleaning, quality and repetition rules, exact + MinHash dedup) |

Emails, phone numbers and IP addresses were replaced with `<EMAIL>`, `<PHONE>`, `<IP>`. 1× H100,
bf16, 4,768 steps × 524,288 tokens, AdamW, LR 6e-4 (cosine to 6e-5), 1.53 h at ~453k tokens/s.

**Chat fine-tuning (SFT):** 102,076 conversations from
[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (one quarter of it,
code removed) plus 1,000 identity conversations. Loss on assistant tokens only, 2 epochs, LR 5e-5,
1× H100, ~12 minutes.

## Evaluation

| | Vehem 1.0 (base) | GPT-2 124M |
|---|---|---|
| HellaSwag acc_norm (10,042 val examples) | **26.68%** | 29.55% (same eval code) |
| Validation loss, all 13.05M held-out tokens | 3.241 (Wikipedia 3.02, books 3.38, web 3.48) | not comparable (different tokenizer) |

Random guessing on HellaSwag is 25%. The training data was checked for HellaSwag overlap: 3
examples touched by shared quotations; excluding them changes nothing (26.69%).

![Pretraining loss](figures/pretrain_loss.png)

## Limitations and risks

- **Facts are often wrong.** "The Second World War ended in 1935" is a typical base-model output;
  the chat model gets simple facts (Paris) right more often but still invents details.
- **No arithmetic or reasoning**: "3 apples, eat one" → "The answer is: 4".
- **English only.** Other languages were filtered out; code was never seen.
- **Web data**: despite filtering, Common Crawl text can contain biased, offensive or false content,
  which the model may reproduce. No safety tuning (RLHF/DPO) was done.
- In a memorization test, the base model reproduced none of 28 passages from its training data
  word for word, but that test is small.

## License

Apache-2.0 for the weights and code. Training data keeps its own terms: Wikipedia (CC BY-SA),
Project Gutenberg (public domain in the US), Common Crawl (its terms of use), smol-smoltalk (Apache-2.0).

## Citation

```bibtex
@misc{kulubi2026vehem,
  title  = {Vehem 1.0: a 110M-parameter language model trained from scratch},
  author = {Kulubi, Idris},
  year   = {2026},
  url    = {https://github.com/IdrisKulubi/vehem}
}
```
