# Challenges & Learnings

Every problem we hit while building the LLM, how we solved it, and what it taught us.
Newest entries go at the bottom of each phase. Numbers come from `NOTES.md` / `runs/`.

Format: **Challenge** → **Solution** → **Learning**

---

## Phase 0 — Setup

### 1. Python 3.13 too new for some data tools
- **Challenge:** `fasttext-wheel` would not build on Python 3.13, and `wikiextractor` breaks on 3.11+.
- **Solution:** Installed `uv`, used it to install Python 3.10 and create a second env (`.venv310`) just for those tools. Scripts call `.venv310\Scripts\python.exe` when they need it.
- **Learning:** ML tooling often lags the newest Python. Keep the main env modern and give old tools their own small env instead of downgrading everything.

---

## Phase 1 — Tiny Shakespeare GPT

### 2. Bigram started at loss 4.72 instead of the expected ln(65) = 4.17
- **Challenge:** A random model should be "equally unsure" about all 65 characters → loss ≈ 4.17. Ours started higher.
- **Solution:** `nn.Embedding` initialises weights with std = 1.0, so the model starts *confidently wrong*. With std = 0.02 the initial loss was 4.17.
- **Learning:** Always check the loss at step 0 against ln(vocab_size). It's a free sanity test of initialisation.

### 3. Kaggle run finished, but the output files were gone
- **Challenge:** The full 10.8M-param run (best val 1.4871) ran in a Kaggle *draft* session. When the session ended, `/kaggle/working` was wiped, and the checkpoint and logs were lost.
- **Solution:** Recorded the numbers from the notebook screenshot (marked as such in NOTES.md). For future runs, use **Save Version → Save & Run All**, which keeps the outputs.
- **Learning:** Cloud notebooks are temporary machines. Decide where results will live *before* starting a long run.

### 4. The model overfit after step 3,500
- **Challenge:** Train loss kept falling (0.99), but validation loss rose from 1.487 to 1.514. The final weights were worse than the step-3,500 weights.
- **Solution:** `gpt.py` now saves a checkpoint whenever val loss improves and reloads the best one at the end (early-stopping style).
- **Learning:** "Last" ≠ "best". Watch the train/val gap; a widening gap means memorising, not learning.

### 5. Test runs polluted the experiment log
- **Challenge:** Quick smoke tests of `gpt.py` appended rows to `runs/phase1_log.csv` alongside real experiments.
- **Solution:** Backed up and restored the CSV, deleted test checkpoints, and migrated the CSV to a fuller header (variant, best_val, best_step).
- **Learning:** Logs are only trustworthy if every row is a real experiment. Keep tests out of the real log.

---

## Phase 2 — Data collection

### 6. Wikimedia returned HTTP 403 Forbidden
- **Challenge:** Checking a dump file's size with Python's default user agent was blocked.
- **Solution:** Sent a descriptive `User-Agent` header.
- **Learning:** Many data hosts block anonymous scripts. Identify your client politely.

### 7. Risk of extracting a half-downloaded file
- **Challenge:** Extraction could start on a Wikipedia part that was still downloading, silently producing a truncated dataset.
- **Solution:** `fully_downloaded()` compares the local size with the server's `Content-Length` and skips incomplete parts.
- **Learning:** Pipelines that run alongside downloads need an explicit "is this file complete?" check. Write to `.tmp` and rename only when done.

### 8. "Broken characters" that weren't broken
- **Challenge:** Wikipedia text printed `�` in the terminal, which looked like corrupted data.
- **Solution:** Counted U+FFFD in the actual files: 1 article in 20,386. The Windows terminal (cp1252) just couldn't display the characters. Later fixed printing with `PYTHONIOENCODING=utf-8`.
- **Learning:** Check the data, not the terminal. Display problems and data problems look the same on screen.

### 9. Gutenberg download speed estimate was wrong
- **Challenge:** The first hour ran at ~7 books/min, which predicted ~19 hours for 8,000 books.
- **Solution:** Let it run; it sped up a lot and finished far sooner (7,963 downloaded, 32 failed).
- **Learning:** Early throughput is a poor predictor. Re-estimate from later progress before making decisions on it.

### 10. Limited disk space (~105 GB) for a multi-billion-token corpus
- **Challenge:** Raw dumps, WET files and every cleaning stage's output all compete for disk.
- **Solution:** Stored everything as `.jsonl.gz`, extracted only 9 Wikipedia parts, deleted raw WET files after extraction (`--delete-raw`), and later deleted the 12 GB normalize-stage copy.
- **Learning:** Plan disk like a budget. Compress everything and delete intermediates you can regenerate.

### 11. Only 44% of Common Crawl is English
- **Challenge:** One WET file gave ~14M English tokens, far short of the 0.8B target.
- **Solution:** Sampled 150 random WET files from the crawl's 100,000 (~2.2B English tokens before cleaning).
- **Learning:** Estimate yield from a small sample, then scale. Random sampling avoids bias from the order of the crawl.

### 12. Hand labels used one word for two meanings
- **Challenge:** "short" was used for both "few characters" and "long page with little real text". Three labels had to be corrected after review (#15, #26, #28).
- **Solution:** Relabelled them as `ok`, recounted, and noted that label definitions must be fixed before labelling.
- **Learning:** Real labelling teams write a guideline and test it on a few examples first. Ambiguous labels make evaluation meaningless.

---

## Phase 3 — Cleaning

### 13. `html.unescape` would corrupt normal text
- **Challenge:** Python's `html.unescape` also decodes entities without a semicolon, so "&copyright" would become "©right".
- **Solution:** A regex that only decodes entities ending in `;` (`&amp;`, `&#8212;`).
- **Learning:** Read what a library function *really* does on edge cases before running it on billions of characters.

### 14. The language-ID model download was gone (HTTP 403)
- **Challenge:** Meta's `lid.176.bin` link (used by the guide and most tutorials) now returns 403.
- **Solution:** Used Meta's newer official model on Hugging Face (`facebook/fasttext-language-identification`, 218 languages, 1.18 GB). Avoided unofficial re-uploads.
- **Learning:** Tutorials rot. Prefer official sources even if they're bigger.

### 15. English books labelled as Cantonese
- **Challenge:** On a sample, only 76% of Gutenberg (all English) came out English. Title pages and ALL-CAPS headings were labelled Cantonese/Korean with high confidence.
- **Solution:** Lowercase and collapse whitespace before predicting. This model was trained on lowercased text. Fixed 1,364 of 1,455 misfires.
- **Learning:** Test every model on data where you already know the answer. Without Gutenberg as a check, this bug would have silently skewed the web data.

### 16. Mixed-language pages judged only by their start
- **Challenge:** Reading the borderline samples showed pages that switch language part-way. The model only saw the first 2,000 characters.
- **Solution:** Score three 1,000-char windows (start, middle, end) and average the English probability.
- **Learning:** Human inspection of borderline cases finds design flaws that summary numbers hide.

### 17. A low "language score" often means "not prose"
- **Challenge:** The lowest-scoring Gutenberg "books" were copyright-renewal lists, indexes and synonym lists. A menu scored Korean 0.75.
- **Solution:** Kept threshold 0.65, which keeps scholarly books with Latin/French quotes and drops list-type books.
- **Learning:** Confidence scores are only meaningful on the kind of input a model was trained on.

### 18. Running the 1.2 GB model in parallel
- **Challenge:** Each worker process loads its own copy of the model, and the full run took ~2.5 h instead of the estimated 1 h.
- **Solution:** Limited to 4 workers, loaded the model lazily once per worker, and checked a 20,000-doc sample first (predicted 40.0% kept vs 40.7% actual).
- **Learning:** A small sample run is cheap insurance before a multi-hour job, and it predicts the result well.

### 19. The "lines end in punctuation" rule dropped all the good pages
- **Challenge:** The guide's Gopher rule (drop if < 30% of lines end in `.!?"`) kept only 2 of 50 hand-labelled pages and dropped **all 9 "good" ones**. In Common Crawl text every menu item is its own line, so good articles are buried in hundreds of unpunctuated lines.
- **Solution:** Added a line-level cleaning stage. It deletes menu-like lines (no end punctuation, < 3 words, cookie/JavaScript text, "Read more…" teasers, boilerplate repeated across sites) and then applies the page rules. Result: good pages 9/9 kept, ok 15/20.
- **Learning:** Fix web pages line by line, not page by page. Always test filters against hand labels; a rule from a paper can fail completely on your data.

### 20. Repeated boilerplate across sites
- **Challenge:** Many sentences appear on thousands of unrelated sites.
- **Solution:** Counted lines on 86,810 pages (each line once per page). The 2,950 lines found on ≥ 10 pages are removed. Top: a bot-check screen, "please wait while your request is being verified…", on 3.2% of pages.
- **Learning:** Some "pages" in a crawl aren't content at all (bot checks, parked domains). Frequency across documents exposes them.

### 21. Document counts vs character counts tell different stories
- **Challenge:** The quality rules dropped 11.8% of Wikipedia articles, which sounded alarming.
- **Solution:** Checked characters: only 0.3% (the dropped articles were stubs under 50 words).
- **Learning:** Always report both the share of documents and the share of text removed.

### 22. Repetition rules punished curated text
- **Challenge:** On samples, repetition rules flagged 4.3% of Wikipedia and 1.4% of Gutenberg: short articles repeating their own long title, plays (speaker names), children's books.
- **Solution:** Applied repetition filters to Common Crawl only. They dropped 13.3% of web pages.
- **Learning:** Filters are per-source decisions. Repetition is a style in books and a spam signal on the web.

### 23. Windows-specific friction
- **Challenge:** Printing Unicode crashed with `UnicodeEncodeError` (cp1252 console). Multiprocessing on Windows re-imports modules in each worker, so settings set in `__main__` don't reach the workers.
- **Solution:** `PYTHONIOENCODING=utf-8` for runs. Passed settings through `functools.partial` instead of globals, and loaded models lazily per worker.
- **Learning:** Know your platform's quirks. Code that works on Linux tutorials may need small changes on Windows.

### 24. "First copy wins" needs one process and a fixed order
- **Challenge:** Exact dedup keeps a set of every text hash seen so far. The parallel runner gives each worker its own memory (so duplicates in different files would be missed) and processes files in a random order.
- **Solution:** Added a sequential mode (`processes=1`) to the stage runner. Dedup runs Wikipedia → Gutenberg → Common Crawl, so when a web page copies a Wikipedia article, the web copy is dropped.
- **Learning:** Stages that remember things across documents can't simply be parallelised. Order also decides *which* copy survives.

### 25. Library API changed under the guide's code
- **Challenge:** The guide's MinHash code assumes an older `datasketch`. Version 2.0 refuses to rebuild a MinHash from saved numbers unless you name its hashing `scheme`.
- **Solution:** Read the error, inspected the object (`scheme = 'affine32'`), and passed it explicitly via a small `lean()` helper. Checked the result on toy texts: true Jaccard 0.52 vs MinHash estimate 0.52.
- **Learning:** Pin library versions for reproducibility, and test a component on a toy case where you know the answer before running it on a million documents.
