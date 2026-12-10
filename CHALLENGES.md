# Challenges & Learnings

The problems I faced while building an LLM from scratch, how I solved each one, and what I learned.
Numbers come from my lab notebook and the `runs/` folder.

Each entry: **The challenge** → **How I solved it** → **What I learned**

---

## Phase 0: Setup

### 1. Python 3.13 was too new for some data tools
- **The challenge:** `fasttext-wheel` wouldn't build on Python 3.13, and `wikiextractor` breaks on Python 3.11+.
- **How I solved it:** I installed `uv` and used it to create a second environment (`.venv310`) with Python 3.10, just for those tools. My scripts call `.venv310\Scripts\python.exe` when they need it.
- **What I learned:** ML tooling often lags behind the newest Python. Rather than downgrading everything, I keep my main environment modern and give old tools their own small environment.

---

## Phase 1: Tiny Shakespeare GPT

### 2. My bigram model started at loss 4.72 instead of ln(65) = 4.17
- **The challenge:** An untrained model should be equally unsure about all 65 characters, giving a loss of about 4.17. Mine started higher.
- **How I solved it:** I found that `nn.Embedding` initialises weights with std = 1.0, so the model starts out confidently wrong. With std = 0.02, the initial loss was 4.17.
- **What I learned:** I now check the loss at step 0 against ln(vocab_size). It's a free sanity test of initialisation.

### 3. My Kaggle run finished, but the output files were gone
- **The challenge:** I ran the full 10.8M-parameter model (best val 1.4871) in a Kaggle *draft* session. When the session ended, `/kaggle/working` was wiped, and I lost the checkpoint and logs.
- **How I solved it:** I recorded the numbers from my notebook screenshot and marked them as such in my notes. For future runs I use **Save Version → Save & Run All**, which keeps the outputs.
- **What I learned:** Cloud notebooks are temporary machines. I now decide where results will live *before* starting a long run.

### 4. My model overfit after step 3,500
- **The challenge:** Train loss kept falling (to 0.99), but validation loss rose from 1.487 to 1.514. The final weights were worse than the step-3,500 weights.
- **How I solved it:** `gpt.py` now saves a checkpoint whenever validation loss improves and reloads the best one at the end (early stopping).
- **What I learned:** The last checkpoint isn't necessarily the best. A widening gap between train and validation loss means the model is memorising, not learning.

### 5. Test runs polluted my experiment log
- **The challenge:** Quick smoke tests of `gpt.py` added rows to `runs/phase1_log.csv` alongside my real experiments.
- **How I solved it:** I restored the CSV from a backup, deleted the test checkpoints, and moved the log to a fuller header (variant, best_val, best_step).
- **What I learned:** A log is only trustworthy if every row is a real experiment. I keep tests out of the real log.

---

## Phase 2: Data collection

### 6. Wikimedia blocked my downloads with HTTP 403 Forbidden
- **The challenge:** Checking a dump file's size with Python's default user agent was blocked.
- **How I solved it:** I sent a descriptive `User-Agent` header.
- **What I learned:** Many data hosts block anonymous scripts, so I identify my client politely.

### 7. I risked extracting a half-downloaded file
- **The challenge:** Extraction could start on a Wikipedia part that was still downloading, silently producing a truncated dataset.
- **How I solved it:** `fully_downloaded()` compares the local file size with the server's `Content-Length` and skips incomplete parts.
- **What I learned:** A pipeline running alongside downloads needs an explicit "is this file complete?" check. I write to `.tmp` and rename only when the file is done.

### 8. "Broken characters" that weren't broken
- **The challenge:** Wikipedia text printed `�` in my terminal, which looked like corrupted data.
- **How I solved it:** I counted U+FFFD in the actual files: 1 article in 20,386. The Windows terminal (cp1252) just couldn't display the characters. I later fixed printing with `PYTHONIOENCODING=utf-8`.
- **What I learned:** I check the data, not the terminal. Display problems and data problems look the same on screen.

### 9. My Gutenberg download estimate was wrong
- **The challenge:** The first hour ran at about 7 books a minute, which predicted about 19 hours for 8,000 books.
- **How I solved it:** I let it run. It sped up a lot and finished far sooner (7,963 downloaded, 32 failed).
- **What I learned:** Early throughput is a poor predictor. I re-estimate from later progress before making decisions on it.

### 10. I had limited disk space for a multi-billion-token corpus
- **The challenge:** With about 105 GB free, raw dumps, WET files and every cleaning stage's output all competed for space.
- **How I solved it:** I stored everything as `.jsonl.gz`, extracted only 9 Wikipedia parts, deleted raw WET files after extraction (`--delete-raw`), and later deleted the 12 GB normalize-stage copy.
- **What I learned:** I plan disk like a budget: compress everything and delete intermediates I can regenerate.

### 11. Only 44% of Common Crawl was English
- **The challenge:** One WET file gave about 14M English tokens, far short of my 0.8B target.
- **How I solved it:** I sampled 150 random WET files out of the crawl's 100,000, which gave about 2.2B English tokens before cleaning.
- **What I learned:** I estimate yield from a small sample, then scale up. Random sampling avoids bias from the order of the crawl.

### 12. My hand labels used one word for two meanings
- **The challenge:** I used "short" for both "few characters" and "long page with little real text". I had to correct three labels after review (#15, #26, #28).
- **How I solved it:** I relabelled them as `ok`, recounted, and noted that label definitions must be fixed before labelling starts.
- **What I learned:** Real labelling teams write a guideline and test it on a few examples first. Ambiguous labels make evaluation meaningless.

---

## Phase 3: Cleaning

### 13. `html.unescape` would have corrupted normal text
- **The challenge:** Python's `html.unescape` also decodes entities without a semicolon, so "&copyright" would become "©right".
- **How I solved it:** I used a regex that only decodes entities ending in `;` (`&amp;`, `&#8212;`).
- **What I learned:** I read what a library function *really* does on edge cases before running it on billions of characters.

### 14. The language-ID model download was gone (HTTP 403)
- **The challenge:** Meta's `lid.176.bin` link, used by my guide and most tutorials, now returns 403.
- **How I solved it:** I used Meta's newer official model on Hugging Face (`facebook/fasttext-language-identification`, 218 languages, 1.18 GB) and avoided unofficial re-uploads.
- **What I learned:** Tutorials go out of date. I prefer official sources, even when they're bigger.

### 15. English books were labelled as Cantonese
- **The challenge:** On a sample, only 76% of Gutenberg, which is all English, came out as English. Title pages and ALL-CAPS headings were labelled Cantonese or Korean with high confidence.
- **How I solved it:** I lowercase the text and collapse whitespace before predicting, because this model was trained on lowercased text. That fixed 1,364 of the 1,455 misfires.
- **What I learned:** I test every model on data where I already know the answer. Without Gutenberg as a check, this bug would have silently skewed my web data.

### 16. Mixed-language pages were judged only by their start
- **The challenge:** Reading the borderline samples, I saw pages that switch language part-way through, while the model only looked at the first 2,000 characters.
- **How I solved it:** I score three 1,000-character windows (start, middle, end) and average the English probability.
- **What I learned:** Reading borderline cases myself finds design flaws that summary numbers hide.

### 17. A low "language score" often meant "not prose"
- **The challenge:** The lowest-scoring Gutenberg "books" were copyright-renewal lists, indexes and synonym lists. A website menu scored Korean 0.75.
- **How I solved it:** I kept the threshold at 0.65. It keeps scholarly books with Latin and French quotes and drops list-type books.
- **What I learned:** A confidence score only means something on the kind of input the model was trained on.

### 18. Running a 1.2 GB model in parallel
- **The challenge:** Each worker process loads its own copy of the model, and the full run took about 2.5 hours instead of the 1 hour I'd estimated.
- **How I solved it:** I limited it to 4 workers, loaded the model lazily once per worker, and checked a 20,000-document sample first. The sample predicted 40.0% kept; the full run kept 40.7%.
- **What I learned:** A small sample run is cheap insurance before a multi-hour job, and it predicts the result well.

### 19. The "lines end in punctuation" rule dropped all my good pages
- **The challenge:** The Gopher rule from my guide (drop a page if under 30% of its lines end in `.!?"`) kept only 2 of my 50 hand-labelled pages and dropped **all 9 "good" ones**. In Common Crawl text every menu item is its own line, so good articles are buried among hundreds of unpunctuated lines.
- **How I solved it:** I added a line-level cleaning stage before the page rules. It deletes menu-like lines: no end punctuation, fewer than 3 words, cookie or JavaScript text, "Read more…" teasers, and boilerplate repeated across sites. Afterwards 9 of 9 good pages and 15 of 20 ok pages survived.
- **What I learned:** Web pages should be fixed line by line, not judged page by page. I test filters against my hand labels, because a rule from a paper can fail completely on my data.

### 20. The same boilerplate repeated across thousands of sites
- **The challenge:** Many sentences appear on thousands of unrelated sites.
- **How I solved it:** I counted lines on 86,810 pages, counting each line once per page, and remove the 2,950 lines that appear on 10 or more pages. The most common was a bot-check screen ("please wait while your request is being verified…"), which made up 3.2% of pages.
- **What I learned:** Some "pages" in a crawl aren't content at all, like bot checks and parked domains. Counting how often a line appears across documents exposes them.

### 21. Document counts and character counts told different stories
- **The challenge:** The quality rules dropped 11.8% of Wikipedia articles, which sounded alarming.
- **How I solved it:** I checked characters: only 0.3% of the text. The dropped articles were stubs under 50 words.
- **What I learned:** I always report both the share of documents and the share of text removed.

### 22. Repetition rules punished curated text
- **The challenge:** On samples, the repetition rules flagged 4.3% of Wikipedia and 1.4% of Gutenberg: short articles repeating their own long title, plays (speaker names), and children's books.
- **How I solved it:** I applied the repetition filters to Common Crawl only, where they dropped 13.3% of pages.
- **What I learned:** Filters are per-source decisions. Repetition is a style in books and a spam signal on the web.

### 23. Windows-specific friction
- **The challenge:** Printing Unicode crashed with `UnicodeEncodeError` (cp1252 console). Multiprocessing on Windows re-imports modules in each worker, so settings made in `__main__` never reached the workers.
- **How I solved it:** I set `PYTHONIOENCODING=utf-8` for runs, passed settings through `functools.partial` instead of globals, and loaded models lazily in each worker.
- **What I learned:** Code from Linux tutorials may need small changes on Windows, so I need to know my platform's quirks.

### 24. "First copy wins" needed one process and a fixed order
- **The challenge:** Exact dedup keeps a set of every text hash seen so far. My parallel runner gives each worker its own memory, so duplicates in different files would be missed, and it processes files in a random order.
- **How I solved it:** I added a sequential mode (`processes=1`) to my stage runner. Dedup runs Wikipedia → Gutenberg → Common Crawl, so when a web page copies a Wikipedia article, the web copy is the one dropped.
- **What I learned:** Stages that remember things across documents can't simply be parallelised, and the order decides *which* copy survives.

### 25. A library API changed under my guide's code
- **The challenge:** My guide's MinHash code assumes an older `datasketch`. Version 2.0 refuses to rebuild a MinHash from saved numbers unless its hashing `scheme` is given.
- **How I solved it:** I read the error, inspected the object (`scheme = 'affine32'`), and passed the scheme explicitly through a small `lean()` helper. I checked it on toy texts: true Jaccard 0.52, MinHash estimate 0.52.
- **What I learned:** I pin library versions for reproducibility, and I test a component on a toy case where I know the answer before running it on a million documents.

### 26. Most "near-duplicates" were templates, not copied articles
- **The challenge:** I expected near-dedup to catch copied news articles. Reading the flagged pairs, I found mostly pages built from one template: an RV dealer's inventory pages, a shop's product-tag pages, baby-registry pages, and the same Terms & Conditions text on unrelated sites.
- **How I solved it:** I kept the 0.8 threshold (21,079 web pages, 3.0%, removed), and checked MinHash against the true Jaccard on 8 sampled pairs. The estimates were within 0.06.
- **What I learned:** On the web, near-duplicates are mostly machine-generated pages that differ only in a name or number. Repetition and dedup filters are working on the same problem from two angles.

### 27. Cleaning pushed my web data below target
- **The challenge:** After all the filters, Common Crawl went from ~2.2B English tokens to ~0.65B, below my 0.8B target. Line cleaning alone removed 56% of web text.
- **How I solved it:** The total (~2.57B) still meets the 2.5B target because Wikipedia and Gutenberg are over theirs. More WET files can be processed later with the same pipeline if I want more web text.
- **What I learned:** Plan collection with the cleaning yield in mind. For this crawl, keeping ~30% of English web text is realistic, so I'd need ~3× the raw data I think I need.

### 28. A "stuck" job that wasn't stuck
- **The challenge:** My PII sample report printed nothing for over 10 minutes, so I suspected a regex with catastrophic backtracking.
- **How I solved it:** I timed each regex on real pages (a whole file in about 4 s) and on long pathological strings, and all were fast. The real cause: without `-u`, Python buffers `print` output when it goes to a file, so nothing appeared until the end. I reran it with `python -u`.
- **What I learned:** Measure before blaming the code. For long jobs, always run Python unbuffered (`-u`) so the log shows real progress.

### 29. PII regexes matched hymn metres and medieval dates
- **The challenge:** My first PII patterns passed all 9 hand-written tests, but on a Gutenberg sample they "found" IP addresses in hymn metres (`11.10.11.10`), dates (`1.5.9.1`) and maths (`1.2.3.4`), and "phone numbers" in italic date ranges (`+1399-1485.`).
- **How I solved it:** I read every type of match in context. An IP now needs a 3-digit part and must not be a loopback/private address (`127.0.0.1` in a networking book isn't personal). An international phone needs a separator right after the country code. I added the false positives to the test list. The remaining matches were real: transcribers' emails, embassy numbers in the CIA World Factbook, 1990s dial-up providers.
- **What I learned:** Hand-written tests only check the cases I thought of. Real data finds the ones I didn't, and each false positive I find becomes a new test. For PII I chose precision over recall: missing a local-format number is better than corrupting dates and facts across the corpus.

---

## Phase 4: Tokenizer

### 30. My tokenizer learned the Bible
- **The challenge:** My hand-written BPE without the regex pre-split produced tokens like `'children of Isra'` and `' And thou shalt '`. The 27% "Gutenberg" share of my 1 MB training sample was a slice of a single book, the Bible.
- **How I solved it:** I recognised it as a sampling problem, not a BPE problem. The regex pre-split stops merges from crossing word boundaries, so whole phrases can't become tokens. The production tokenizer will train on text drawn from many books and files.
- **What I learned:** A tokenizer memorises whatever its training sample over-represents, and its vocabulary is a mirror of that sample. The pre-split made training 4.4× faster and encoding 56× faster, and removed the 33 junk tokens that glued punctuation to words.

### 31. My placeholder tokens vanished when decoding
- **The challenge:** I wanted `<EMAIL>`, `<PHONE>` and `<IP>` to be single tokens. Listing them in the trainer's `special_tokens` worked for encoding, but the trainer forced them to be "special", and the default `decode()` silently deleted them: "Mail <EMAIL> or call" came back as "Mail  or call".
- **How I solved it:** First I added them as normal (non-special) tokens *before* training. Decoding worked on a toy tokenizer, but on the real run the trainer renumbered them (ids 11267, 9728 and 32768), making the vocab 32,769 instead of 32,768. Final fix: reserve them in the trainer with the other reserved tokens (fixed ids 5–7, vocab exactly 32,768), then switch off only their `special` flag in the saved `tokenizer.json`.
- **What I learned:** "Special" has a precise meaning in a library (here, "hide when decoding"), which may not be what I mean. A fix that works on a toy run can still break on the real run, so I check the ids and vocab size in the report, not just the round trip.

### 32. The longest tokens in my vocabulary were runs of spaces
- **The challenge:** The 20 longest tokens were 17–37 spaces in a row, plus a line of 32 dashes. They come from Gutenberg books, which centre titles and indent poetry with spaces.
- **How I solved it:** I've noted it rather than fixed it. It costs about 20 of 32,768 vocab slots, and the layout is real text the model will see. If it matters later, normalization could collapse long space runs.
- **What I learned:** A tokenizer's longest tokens are a free data-quality report: they show the most repeated long strings in the corpus.

### 33. Reading the encoded data showed Wikipedia is missing its numbers
- **The challenge:** After encoding 2.5B tokens I decoded a random 1,000-token slice of a shard (a dinosaur article). It read cleanly, but had holes: "This member is approximately in thickness", "The on the rear surface". `wikiextractor` drops MediaWiki templates such as `{{convert|100|m}}`, so measurements and some words silently disappear.
- **How I solved it:** Logged it rather than fixing it now. A fix means re-extracting Wikipedia with template expansion (hours of work and re-running every later stage). I'll judge whether it's worth it after seeing how the model behaves.
- **What I learned:** None of my filters or statistics caught this: only reading the final data did. Counts tell me how much data I have; reading tells me what it is.

### 34. My character-based token estimate was 2.7% too high, and wrong per source
- **The challenge:** All through Phases 2–3 I estimated tokens as characters ÷ 4.2 (2.57B). The real count after encoding is 2,502,040,911.
- **How I solved it:** Used the real counts from now on (`runs/phase4_shards.json`). Per source the error differs: web text came out lower than estimated (0.59B vs 0.65B), books higher (0.73B vs 0.70B).
- **What I learned:** Rules of thumb are fine for planning, but the tokenizer decides the real number, and it compresses each kind of text differently.

## Phase 5: Model architecture

### 35. My untrained model's loss wasn't exactly ln(vocab)
- **The challenge:** The textbook says a fresh model should guess uniformly, so its loss should be ln(32,768) = 10.397. Mine started at 10.540. I had to decide whether that was a bug.
- **How I solved it:** I worked out the size of the logits instead of guessing. The final RMSNorm rescales every vector to length ~âˆš768 â‰ˆ 27.7, and the tied output weights have std 0.02, so each logit has std about 27.7 Ã— 0.02 â‰ˆ 0.55. Random logits with that spread cost about Â½ Ã— 0.55Â² â‰ˆ 0.15 nats above uniform, predicting 10.551. The measured 10.540 matches.
- **What I learned:** "Loss â‰ˆ ln V at init" is a sanity check, not an exact law. A small, explainable gap is fine; a big gap (say 15) would mean a broken init. The way to tell them apart is to predict the number before trusting it.

### 36. I almost mislabelled what residual scaling does
- **The challenge:** I printed the residual stream's size after each of the 12 layers (0.020 â†’ 0.187) and first described it as "stays flat". It doesn't: it grows about 9Ã—. Without a comparison I couldn't tell whether that was good or bad.
- **How I solved it:** I ran the same check with the residual scaling switched off. The stream then grew to 1.006, 5.4Ã— bigger. So scaling the output layers of each block by (2Â·12)^-0.5 doesn't stop growth, it slows it.
- **What I learned:** A number on its own says little; I need a baseline to compare it with. Each block adds to the residual stream, so its size grows with depth, and the init scaling keeps that growth in check so deep models start stable.

## Phase 3 (finished before training): Decontamination

### 37. My contamination check found matches, but none of them was a leak
- **The challenge:** Before training I checked whether any HellaSwag benchmark text (which I'll use in Phase 8 to score my model) was in my training data. Three problems came up. The official GitHub repo was blocked (HTTP 451), so I used the author's Hugging Face copy instead. HellaSwag's WikiHow contexts contain markers like `[header]` and `[step]` that real web pages don't have, so without removing them a copied page would never match. And the scan of all 1.43M docs found 9 matches, so I had to decide whether that was contamination.
- **How I solved it:** I normalized both sides the same way (lowercase, letters and digits only, markers removed) and tested a planted copy before the real run. Then I read all 9 matches instead of trusting the count. Eight were the same Bible verse (1 Peter 3:15), quoted in one HellaSwag answer and in church blogs. One was a "log in with your email and password" phrase, and one was an oven-temperature recipe step. None was a copied HellaSwag page. I kept the docs and flagged the 3 affected examples. In Phase 8 I'll report the score with and without them.
- **What I learned:** A 13-word overlap shows that two texts share words, not that one copied the other: famous quotes and stock phrases are shared by everyone. I also predicted the wrong source: I expected copies of WikiHow pages, and none showed up. Checking the evaluation side (with and without the flagged examples) turns "I assume it doesn't matter" into a number I can show.

## Phase 6: Training loop and pre-flight checks

### 38. My loader passed its own test but crashed the model
- **The challenge:** My loader's self-check confirmed that `y` is `x` shifted by one token. But the first real training step crashed inside the loss with "view size is not compatible with input tensor's size and stride". `y = w[:, 1:]` isn't a new array: it's a *view* into the same memory that skips the first element of each row. `targets.view(-1)` can only flatten memory that's one compact block.
- **How I solved it:** I made both `x` and `y` real compact copies with `np.ascontiguousarray` in the loader, so every batch is safe whatever the model does with it.
- **What I learned:** A test that checks values can miss problems with memory layout. My loader test only compared numbers; it never fed `y` to the model. The tiny "overfit one batch" run caught it in seconds, which is exactly why the pre-flight checks run on the tiny model before anything expensive.

### 39. Proving that resume really works
- **The challenge:** The guide's resume check is "the loss curve should continue smoothly". That's a weak test: a resume that forgets Adam's state or the data position can still *look* smooth.
- **How I solved it:** I saved everything a run depends on (weights, optimizer state, gradient scaler, step counter and the data loader's random-number state). Then I ran the same 40 steps twice: once straight through, once killed at step 19 and resumed. On CPU all 40 losses matched exactly, to four decimals.
- **What I learned:** Compare against an uninterrupted run, not against "looks fine". If any piece of state were missing, the numbers after step 19 would differ. The loader's RNG state is easy to forget: without it, a resumed run replays batches it has already trained on.

### 40. My speed log counted evaluation as training time
- **The challenge:** The tokens-per-second log dropped from about 459 to 72–95 at every eval step. Training wasn't slowing down: the step timer started before the validation pass and sample generation.
- **How I solved it:** I restarted the timer right before the training micro-batches.
- **What I learned:** A measurement is only as good as what's inside its timer. Throughput and MFU will decide how much the GPU run costs, so the timer must measure only training.

### 41. My GPU run used a number format the GPU can't do natively, and was 3x slower
- **The challenge:** On Kaggle's T4, the main model trained at only about 1,400 tokens/s in "mixed precision", but at 4,256 tokens/s in plain fp32. Mixed precision is supposed to be the *fast* option. My code chose bf16 because `torch.cuda.is_bf16_supported()` said True. The T4 has no bf16 hardware (it needs compute capability 8, and the T4 is 7.5); PyTorch was emulating bf16 in software.
- **How I solved it:** I choose the format by compute capability instead: bf16 only on 8.0 or newer (A100, RTX 30xx and later), fp16 with loss scaling on older GPUs like the T4. The fp32 run is what gave it away, because I had benchmarked one change at a time against a baseline.
- **What I learned:** "Supported" doesn't mean "fast". A library can make something work in software that the hardware can't do. The ablation table caught the bug, because I had a baseline to compare against. The xs and s scaling runs are still usable: their maths really was bf16, just slow.

### 42. Three runs crashed and my results didn't say why
- **The challenge:** Two benchmark runs and the `m` scaling run stopped early, but `results.zip` only held my JSON logs. The error messages had gone to the notebook screen, not to a file. The pattern (no_compile died after step 0, B=16 before step 0, `m` at B=16 right after its first eval) points to out of memory, but I can't prove it.
- **How I solved it:** The notebook now saves every run's console output to `runs/train/<name>.out` and zips the results after each stage. `m` now runs at B=8 with twice the gradient accumulation: the same 131,072 tokens per step and the same maths, at half the memory.
- **What I learned:** Log failures as carefully as successes: a crash with no error text is a guess, not a result. Out of memory often strikes at step 1, not step 0, because AdamW allocates its two state buffers (2 × params) on the first optimizer step. Gradient accumulation trades speed for memory without changing what the model learns.

### 43. My GPU was waiting on the hard drive, and I almost blamed the compiler
- **The challenge:** After fixing the precision bug, the compiled model benchmarked at 3,472 tokens/s, while the *uncompiled* one did 15,021. It looked as if `torch.compile` made training 4× slower. But the `m` scaling run was also compiled, and it ran at a steady 42k tokens/s by the end.
- **How I solved it:** I looked at the time of every step instead of the summary number. `m` didn't speed up once (as it would after compiling); it sped up *gradually* over about 1,000 steps, from 28 s to 3 s per step. That's a cache filling up. My notebook read the token files straight from Kaggle's `/kaggle/input`, a slow mounted drive, so each random window waited on the disk until it was cached in RAM. All the B=8 benchmarks used the same seed, so they read the same windows: the first one (compiled) paid for the cold disk, and the uncompiled run after it got the cached data for free. The notebook now copies the tokens to the local disk first (about 1 minute for 2 GB).
- **What I learned:** A benchmark measures the whole pipeline, not only the part I'm testing. The order of runs matters when they share a cache, so the first run can be unfairly slow. Look at the per-step times: a one-off delay at the start and a slow gradual climb point to different causes. Saving the console output (fix #42) and the per-step log is what made this visible.

## Phase 7: Main pretraining run (RunPod H100)

### 44. On the rented GPU, my upload was the slowest part, not the training
- **The challenge:** On the H100 the whole run needs about 1.5 hours, but uploading 5 GB of tokens from my laptop took longer than that, while the pod was billing $4.40/h. Several small problems piled up: `tar` complaints about Windows file owners, Python refusing `pip install` (PEP 668), `sftp put -a` refusing to create new files, an SSH session that dropped, and a size check (`du`) that made a working upload look stalled.
- **How I solved it:** Each fix was small: `tar --no-same-owner`, `pip install --break-system-packages` (the container is thrown away afterwards), an upload script that sends one file at a time, checks its exact byte size and retries, and starts the smoke test with `nohup` so a dropped SSH session can't kill it. I uploaded the small validation file first, so the speed test could run while the big files were still uploading. Three parallel uploads didn't help: the limit was my home connection (about 10 Mbit/s to the datacentre), not the single connection.
- **What I learned:** Price the whole job, not only the GPU time. Here, moving the data cost more pod time than training on it. Next time I'd upload the data to a cheap storage volume before renting the GPU, or rent near where the data already is. Check progress with exact byte counts, not `du`, which can jump around while files are being written. And measure before reacting: my "the upload stalled" alarm was wrong.

### 45. My scaling law promised a val loss of 2.79, and I got 3.23
- **The challenge:** I fitted a power law to three small runs (xs, s, m) and it predicted 2.787 for the main model. The real run finished at 3.2311: 0.44 nats worse, about 16% off. Nothing was broken: the loss fell smoothly, with no spikes or NaNs, and train and val loss stayed close.
- **How I solved it:** I didn't "fix" the number; I recorded both and worked out why they differ. My fit was `L = a·C^-b`, a straight line on log-log axes. Real loss curves bend and level off towards a floor, the irreducible loss (the randomness in text that no model can predict). A straight line through three points from small, cheap runs keeps going down forever, so the further I extrapolated (17× beyond my largest run), the more optimistic it got. The 2-point fit had already shown the same problem: it predicted 3.49 for `m`, and `m` got 3.67.
- **What I learned:** A scaling law is only as good as its form and its range. Fitting `L = E + a·C^-b`, with a floor `E`, needs more points, spread over a wider range. Extrapolating far beyond the data is where predictions go wrong, so I treat them as a rough guide with error bars, not as a promise. Writing the prediction down *before* the run is what made the miss measurable and honest.

## Phase 8: Evaluation

### 46. My eval took 3.5 hours instead of 1, and I nearly mixed up results by joining on a non-unique id
- **The challenge:** I timed HellaSwag on the first 100 examples and estimated about 1 hour on my laptop. The GPT-2 run took over 3.5 hours, and the progress line kept showing a falling speed. Later, my per-source breakdown came out with 10,908 rows for 10,042 examples.
- **How I solved it:** The HellaSwag file isn't shuffled: the first ~3,200 examples are short video captions (ActivityNet), the remaining ~6,800 are WikiHow articles that are 2.7× longer. My sample only covered the short ones, and the progress line showed the average speed since the start, which hid the slowdown. It now prints the speed of the last 500 examples and the time left. Then I moved the real evaluation to a free Kaggle GPU: 5 minutes instead of 3.5 hours. For the breakdown, the `ind` column turned out to have only 9,609 distinct values, so joining on it duplicated rows. I joined by row order instead (and checked the ids line up).
- **What I learned:** A timing sample has to look like the whole job; the first rows of a file often don't. Show recent speed, not the average since the start. And never assume an "id" column is unique: check `nunique()` before joining on it. The flagged-examples filter was still right, because each of the 3 flagged ids matched exactly one row, but I only know that because I checked.

### 47. My samples seemed to change topic mid-sentence for no reason
- **The challenge:** Some generated samples jumped abruptly to a new subject: "…share your birthday with us?Ravids () is a local type of wildfire in Greece". It looked like a glitch in the model.
- **How I solved it:** Those were points where the model generated `<|endoftext|>`, the token I put before every document in Phase 4, meaning "this text ended, a new one starts". The tokenizer's `decode()` drops special tokens by default, so the boundary was invisible. I decode with `skip_special_tokens=False` for samples, and the jumps now show as `<|endoftext|>`.
- **What I learned:** The model was doing the right thing; my display was hiding it. When output looks strange, check what the tooling between the model and my eyes removes. The same token will matter in Phase 9: a chat model must learn to *stop* by generating an end token.
