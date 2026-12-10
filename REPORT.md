# Vehem 1.0: a 110M-parameter language model built from scratch

I am Idris Kulubi 22 years old  a student  and ML &AI  upcoming researcher .
I  built a small chat model, **Vehem 1.0**, end to end: collected and cleaned 2.5 billion tokens of
English text, trained my own tokenizer, wrote a Llama-style transformer, pretrained it on one rented
H100 for 1.5 hours, evaluated it against GPT-2, fine-tuned it to chat, and served it in a browser
from my laptop's CPU. This report covers what I did, what the numbers say, and what went wrong.

Every number here comes from a saved file in `runs/` (or `NOTES.md`, my lab notebook). The 47
problems I hit along the way, and how I solved each one, are in [CHALLENGES.md](CHALLENGES.md).

| | |
|---|---|
| Model | 110,119,680 parameters, 12 layers, 12 heads, d=768, context 1,024 |
| Data | 2.50B tokens: Wikipedia 1.17B, Project Gutenberg 0.73B, Common Crawl 0.59B |
| Pretraining | 4,768 steps × 524,288 tokens, 1× H100, 1.53 h, final val loss **3.2311** |
| HellaSwag | **26.68%** (GPT-2 124M with the same code: 29.55%; random: 25%) |
| Chat fine-tuning | 102,076 conversations, 2 epochs, 1× H100, ~12 min, answer-only val loss 2.72 → **1.74** |
| Serving | FastAPI + KV cache, ~31 tokens/s on a laptop CPU |
| GPU cost | **$20** of rented H100 time (pretraining + SFT); everything else on free Kaggle T4s and my laptop |

---

## 1. Warm-up: a character-level GPT on Tiny Shakespeare

Before the real model I rebuilt a GPT one piece at a time on Tiny Shakespeare (1.1M characters,
vocabulary 65), adding one component per stage and measuring validation loss each time:

| Stage | Params | Val loss |
|---|---|---|
| Bigram (one character of context) | — | 2.573 |
| + token & position embeddings | 10K | 2.487 |
| + 1 attention head | 23K | 2.325 |
| + 4 heads | 27K | 2.133 |
| + MLP | 60K | 1.939 |
| + residual connections | 60K | 1.907 |
| + LayerNorm | 60K | 1.895 |
| 4 blocks | 210K | 1.749 |
| Full preset (Kaggle T4) | 10.8M | **1.4871** (best, step 3,500)* |

 Read from a notebook screenshot: that run's output files were lost.

Multi-head attention gave the biggest single jump. The full model hit the target and then overfit:
training loss kept falling while validation loss rose after step 3,500. That taught me to keep the
best checkpoint, not the last.

## 2. Data

Target: about 2.5B tokens from three sources with different characters.

| Source | Raw | After cleaning | Training tokens |
|---|---|---|---|
| Wikipedia (dump of 3 Dec 2026, parts 1–9) | 851,000 articles | 746,670 | 1.169B |
| Project Gutenberg (random English books) | 7,968 books | 7,902 | 0.728B |
| Common Crawl (150 WET files, CC-MAIN-2026-47) | 3,214,534 pages | 678,793 | 0.593B |
| **Total** | | | **2.489B train + 13.0M val** |

### 2.1 The Common Crawl funnel

Web text needed by far the most work. Before building any filters, I hand-labelled 50 random English
pages: only 58% were usable (40% "ok", 18% "good"). The rest were menus, shops, spam and boilerplate.

| Stage | Pages left | What it removed |
|---|---|---|
| Raw | 3,214,534 | |
| Language ID (fastText NLLB, mean of 3 windows ≥ 0.65) | 1,308,041 | 59% not English |
| Line cleaning (drop menu/boilerplate lines; 2,950 lines seen on ≥10 pages) | 1,133,107 | 56% of remaining *characters* were menu lines |
| Quality rules (Gopher-style) | 841,064 | mostly pages left too short after line cleaning |
| Repetition rules | 729,349 | repeated lines and 5-grams |
| Exact dedup (SHA-1) | 699,872 | 29,477 copies |
| Near dedup (MinHash, Jaccard ≥ 0.8) | **678,793** | 21,079 near-copies (templates, T&Cs) |

That's 21% of raw pages and about 13% of raw characters. Things that surprised me:

- **The "lines end in punctuation" rule dropped all 9 of my "good" pages.** Web text files put every
menu item on its own line, so even good articles are 80–99% "lines without punctuation". Line-level
cleaning first, then document rules, fixed it: good pages kept 9/9, junk pages kept 9/21 but
stripped of their menus.
- **The single most common boilerplate line** was a bot-check page ("please wait while your request
is being verified") on 3.2% of all pages.
- **English books were labelled Cantonese.** The language model was trained on lowercase text, and
Gutenberg title pages are in capitals: 24% of a Gutenberg sample came out "not English" until I
lowercased the input.
- **Document counts mislead.** Quality filtering removed 11.8% of Wikipedia *articles* but only 0.3%
of its *characters* (they were stubs).

Personal information: emails, phone numbers and IP addresses were replaced with `<EMAIL>`, `<PHONE>`
and `<IP>` (CC: 42,708 phones, 35,317 emails, 616 IPs).

### 2.2 Decontamination

I checked every training document for 13-word overlaps with the HellaSwag validation set (501,025
n-grams, 1.43M documents). 9 documents matched, touching 3 HellaSwag examples. All were shared
quotations or stock phrases (a Bible verse, "preheat oven to 375 F", a login prompt), not leaked test
items. I kept them and report HellaSwag both with and without those 3 examples (Section 5).

## 3. Tokenizer

A byte-level BPE with the GPT-4 pre-split regex, vocabulary 32,768, trained on a 1.5B-character
sample. Ids 0–4 are special (`<|endoftext|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`, `<|end|>`).

| Characters per token | Mine (32,768) | GPT-2 (50,257) |
|---|---|---|
| Wikipedia | 4.37 | 4.51 |
| Gutenberg | **3.99** | 3.75 |
| Common Crawl | **4.62** | 4.59 |

With 35% fewer tokens in its vocabulary, mine matches GPT-2, because it's trained on this exact data,
and beats it on old-style English books. I also wrote a BPE by hand first: without the regex
pre-split, it spent its vocabulary on phrases like `' And thou shalt '` (the Bible was 27% of that
sample).

## 4. Model and training

**Architecture** (Llama-style decoder): RoPE positions, RMSNorm (pre-norm), SwiGLU MLP (hidden 2,048),
no biases, tied input/output embeddings (saves 25.2M parameters), residual-branch init scaled by
1/√(2·n_layer). 110,119,680 parameters: embedding 25.2M + 12 blocks × 7.08M.

**Checks before spending money:** initial loss 10.54 (≈ ln 32,768 = 10.40, plus 0.15 from the
initial logit spread, which I predicted at 10.55); overfitting one batch to loss 0.0006; resuming
after a kill reproduced all 40 losses exactly.

### 4.1 Scaling law

On free Kaggle T4s I trained three smaller models (xs 3.2M, s 10.6M, m 25.7M non-embedding
parameters on 0.1B, 0.25B and 0.5B tokens) and fitted L = a·C^−b:
L = 144·C^−0.0946, predicting **2.787** for the main model.

![Scaling-law prediction vs actual](report/figures/scaling.png)

**The real run finished at 3.2311: 0.44 nats (16%) worse.** A pure power law has no floor (the
irreducible loss of text), and I extrapolated 17× beyond my largest point, so the straight line kept
falling where the real curve bends. My 2-point fit had already shown the same bias (predicted 3.49
for m, actual 3.67). Next time: fit L = E + a·C^−b with more, wider-spread points.

### 4.2 Pretraining run

1× H100 SXM on RunPod, bf16 + `torch.compile`, micro-batch 64 × 1,024 tokens × 8 accumulation =
524,288 tokens per step; AdamW (β = 0.9, 0.95, weight decay 0.1), LR 6e-4 with 300 warmup steps
and cosine decay to 6e-5, gradient clip 1.0.

![Pretraining loss curve](report/figures/pretrain_loss.png)

| | |
|---|---|
| Steps | 4,768 (2.50B tokens, ~1 epoch) |
| Throughput | 452,785 tokens/s on average, MFU ~35% |
| Training time | 5,522 s (1.53 h) |
| Final val loss | 3.2311 (train ≈ 3.17: no overfitting) |
| Crashes / restarts | none |
| Cost | **$20 of RunPod credit in total**, for this run and the SFT run (Section 6) together, upload time included |

Getting there cost more effort than the run itself. On Kaggle's T4 my "mixed precision" was 3×
slower than fp32: PyTorch said bf16 was supported, but the T4 only *emulates* it. And a benchmark
that blamed `torch.compile` for a 4× slowdown turned out to be the GPU waiting on a slow disk mount.
On RunPod, uploading 5 GB of tokens from home (~1.3 MB/s) took longer than training on them.

## 5. Evaluation

### 5.1 Validation loss, every token

| Source | Loss | Perplexity |
|---|---|---|
| Wikipedia | 3.021 | 20.5 |
| Books (Gutenberg) | 3.382 | 29.4 |
| Web (Common Crawl) | 3.477 | 32.4 |
| **All 13.05M val tokens** | **3.241** | **25.6** |

Web text is hardest (every style mixed together); Wikipedia is easiest (formulaic, and the largest
share of training data). The full-set number agrees with the training log's 20-batch estimate (3.231).

### 5.2 HellaSwag

I first ran my eval code on GPT-2 124M to check it: **29.55%**, matching the published ~29.5%.

| acc_norm (length-normalised) | Vehem 1.0 | GPT-2 124M |
|---|---|---|
| All 10,042 | **26.68%** | 29.55% |
| Without the 3 flagged examples | 26.69% | 29.53% |
| ActivityNet part (3,243) | 32.32% | 34.75% |
| WikiHow part (6,799) | 23.99% | 27.06% |

Vehem is clearly above chance (1.7 points over 25% is about 4 standard errors) but below GPT-2, which
was trained on far more text (WebText, about 40 GB). Contamination made no difference. On WikiHow, Vehem is *below* random:
those wrong endings were machine-generated to fool language models, and my corpus has none of
WikiHow's `[header]`/`[step]` formatting. I couldn't plot accuracy against training step: the
intermediate checkpoints were deleted with the rented machine.

### 5.3 Samples and memorization

At temperature 0.8 the base model writes fluent English in the right style for each source (Gutenberg
line breaks, Wikipedia section headings, web "Thanks for subscribing!") with invented facts: "The
Second World War ended in 1935", "the largest planet… is Mars, at 991 light-years". It can't do
arithmetic ("2 + 2 = 0.76"). Fixed prompts: [eval/samples_step4767.md](eval/samples_step4767.md).

Memorization test: I found 16 famous passages and 12 random sentences in the training data and gave
the model the first half of each. **It reproduced none of them**: at most 2 tokens right before the
first mistake, the same for passages seen 18 times as for those seen once. Deduplication kept
repetition low (18× at most), training was about one epoch, and 110M parameters is small.

## 6. Chat fine-tuning (SFT)

Data: one quarter of `HuggingFaceTB/smol-smoltalk` (Apache-2.0) without the code conversations, plus
1,000 generated identity conversations ("I'm Vehem 1.0, a small language model built from scratch by
Idris Kulubi"; polite corrections for "Are you ChatGPT?"; honest limitations). Template:

```
<|endoftext|><|user|>question<|end|><|assistant|>answer<|end|>
```

Loss only on assistant tokens and their `<|end|>`, so the model learns to answer and to *stop*.
Conversations longer than 1,024 tokens were cut at a whole-round boundary, never mid-reply: that kept
102,076 conversations (63.4M tokens) instead of 58k if I had dropped them. 2 epochs at LR 5e-5
(12× lower than pretraining, to avoid erasing what it knows), 32 conversations per step.

![SFT loss curve](report/figures/sft_loss.png)

Validation loss on answers: 2.72 → 1.96 (step 1,000) → **1.74** (end). When the second epoch started,
the training loss dropped from about 1.77 to 1.62 (averaged over the steps either side), while
validation only went from 1.81 (step 3,000) to 1.74 (end): the model began memorizing conversations
it had already seen. One epoch would have given most of the benefit.

| Prompt | Base model | After SFT |
|---|---|---|
| Who are you? | "Who are you? Goblin Who are you? Goblin…" (never stops) | "I'm Vehem 1.0, a small model with about 110 million parameters… I often get facts wrong, so please double-check anything important." |
| Are you ChatGPT? | "Are you ChatGPT?BNNN?BNNN?…" | "I'm not ChatGPT. My name is Vehem 1.0, and I was created by Idris Kulubi." |
| What is the capital of France? | (invented provinces) | "The capital of France is Paris." |
| 3 apples, eat one? | — | "…3 - 3 = 4 apples… The answer is: 4" |

The format and identity are learned well. Paris shows knowledge the base model had but couldn't
use in a question/answer format. Reasoning didn't appear: arithmetic is wrong, and rewriting or
summarizing mostly copies the input back. That's expected at 110M parameters.

## 7. Serving

A KV cache (each layer keeps past keys and values; RoPE applied at the token's absolute position),
sampling with temperature, top-k, top-p and a repetition penalty, and a FastAPI server streaming
tokens to a small chat page. Greedy output is identical with and without the cache (200 tokens), which
confirms the position offset is right.

![KV cache speed](report/figures/kvcache.png)

On my laptop CPU, 1,000 tokens took 73 s with the cache and 1,586 s without: 22× faster, and the
cost per token stays flat instead of growing. Chat replies stream at about 31 tokens/s.

## 8. What I'd do differently

1. **Keep a few intermediate checkpoints off the rented machine** before terminating it: I lost the

   HellaSwag-vs-step plot.
2. **Put the data near the GPU first** (a cheap storage volume) instead of uploading from home while

   paying for an H100.
3. **Fit the scaling law with a floor term** and more points; treat the prediction as a range.
4. **Time samples on representative data**: my HellaSwag estimate was based on the short first third

   of the file and was 3.5× too optimistic.
5. **One SFT epoch**, or more varied chat data, instead of two passes over the same chats.
6. **Never assume an "id" column is unique**: HellaSwag's `ind` has 9,609 distinct values for 10,042

   rows.

## 9. Not done (yet)

- Phase 5 architecture ablations (e.g. RoPE vs learned positions on the small model).
- The raw-vs-clean data experiment (train the same small model on unfiltered web text).
- SFT ablations: no loss mask, and higher learning rates to measure forgetting.
- int8 quantization for faster CPU serving.

## Reproduce

| Step | Command |
|---|---|
| Clean data | `python -m src.clean.<stage>` (stages 01–08, see `src/clean/`) |
| Tokenizer + shards | `python -m src.tokenizer.train_tokenizer`, `python -m src.tokenizer.encode tokenize` then `shard` |
| Pretrain (H100) | `bash runpod/setup.sh`, `bash runpod/train.sh 64` |
| Evaluate | `python -m src.eval.val_sets`, `src.eval.val_loss`, `src.eval.hellaswag`, `src.eval.samples`, `src.eval.memorization` |
| SFT | `python -m src.sft_data`, then `bash runpod/sft.sh` |
| Chat | `python -m uvicorn src.serve:app --port 8000` |
| Figures | `python -m src.report_figures` |
