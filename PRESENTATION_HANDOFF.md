# ParaBPE: handoff for the final presentation

Written 2026-11-30 for whoever builds and gives the final presentation (a person or a fresh Claude session). It is
self-contained: the story, every number with its source, the figures, the live demo, likely questions and what not to
claim. Every number below comes from `report/numbers.tex` (generated from `results/` by `report/numbers.py`) unless it
says otherwise.

## 1. Status: everything is done
- **Code:** five BPE engines, all byte-identical to the serial baseline at every thread count. 101 tests (100 pass,
  the equivalence matrix skips without the datasets). CI (GCC, AddressSanitizer, ThreadSanitizer) green on `a2620e8`.
- **Submission zip:** `/Users/tabrezlj/Deck/parabpe-submission.zip` (4.3 MB, 235 files). Built from `a2620e8` without
  `CLAUDE.md`/`STATE.md`, tested from a clean unpack (builds with 0 warnings, tests pass, README sample run works).
- **Report:** `report/report.pdf` (9 pages). **README:** `README.md` and `README.pdf`.
- **Repo:** https://github.com/Tabrez10XDev/parabpe (public), branch `master`.
- **Open (optional):** see section 9.

## 2. The one-sentence claim
BPE's merge phase looks inherently sequential, but much of it isn't: ParaBPE merges several pairs per parallel round,
**proves** each round equals the next steps of sequential BPE, and so speeds up merging while every output stays
**byte-for-byte identical** to the serial trainer.

## 3. Headline numbers
Machine: Apple M3 Pro, 5 performance (P) + 6 efficiency (E) cores, mains power, median of 5 runs. Corpus: WikiText-103
(540 MB) unless noted. Baseline for every speedup: **IncrSerial** (serial pre-tokenizer, 1 thread).

| What | Number | Source |
|---|---|---|
| Merge phase, `incr-batch`, 5 threads | **1.63×** (100k vocab: 1.31×) | `batch.csv` |
| Merge phase, one merge per step (`incr-par`), 5 threads | 1.15× (100k: 1.07×) | `batch.csv` |
| Merge phase, `incr-batch`, 11 threads (E-cores join) | 1.38× (100k: 1.11×) | `batch.csv` |
| Merge phase, 11 threads, `--merge-threads auto` | **1.70×** vs 1.47× without (100k: 1.40× vs 1.25×) | `merge_threads.csv`* |
| Whole run, `incr-batch`, 11 threads | **3.91×** (5.65 s → ~1.45 s); 3.40× at 5 threads | `batch.csv` |
| Phase 1 (chunk + pre-tokenize) | 3.98× at 5 threads, 5.06× at 11; TinyStories 1 GB: 6.44× at 11 | `batch.csv` |
| Sequential steps, every round batched | **31,743 merges in 2,561 rounds = 12.4× fewer**; up to 59 merges in one round | `span.csv` |
| Same at 100k vocab | 99,743 merges in 21,295 rounds (4.7×) | `span.csv` |
| Default (fast) mode round count | 19,888 rounds (small rounds merge one pair; they can't go parallel) | `batch.csv` |
| Owner load, busiest ÷ mean (contiguous → hashed) | 2.30 → 1.08 at 5 threads; 4.02 → 1.18 at 11 | `owner_load.csv` |
| Hashed owners alone, IncrPar merge phase | 1.16× → 1.25× (barely helps; batching is what pays) | `owners.csv` |
| Amdahl serial fraction of the total (threads 1–5) | IncrSerial 0.169, `incr-batch` 0.120 | `batch.csv` |
| Phase 1 weak scaling (~50 MB per thread) | efficiency 0.92 at 5 threads, 0.57 at 11 | `weak.csv` |
| Trace, 5 threads: busy time in the merge phase | master 304 ms, each worker ~124 ms; a selection takes 3.6 µs | `trace_*.md` |
| Naive trainer vs IncrSerial (10 MB, vocab 4k) | naive is 255× slower | `naive.csv` |
| Exactness across all benchmark runs | 2,736 rows, one `merges.txt` hash per corpus and vocabulary | all CSVs |
| Hugging Face `tokenizers`, 100 MB WikiText, 11 threads | 4.08 s (1 thread: 13.51 s) vs ParaBPE 0.46 s | `profile_wikitext.md`** |
| Scale: WikiText ×6 (3.2 GB) whole run at 11 threads | 4.76× (more bytes, same words, so phase 1 grows) | `scale.csv` |

\* `merge_threads.csv` has its own IncrSerial baseline (645.6 ms vs 585 ms in `batch.csv`), so its 1.70× is not
directly comparable to the 1.63× row. Say "the 11-thread run merges as fast as the 5-thread run" (378.8 ms vs
378.1 ms), which is baseline-free.
\** Single runs from a profiling script, and HF breaks ties differently; quote as ballpark only.

## 4. Suggested slide outline (12–15 minutes + a 3-minute demo)
Figures are in `results/plots/` (PNG, 150 dpi); the report uses the five marked ★.

1. **Title.** ParaBPE: provably exact parallel BPE training. One line: "parallel, faster, and byte-for-byte identical."
2. **The problem.** BPE training = count words (parallel-friendly) + a chain of merges (each depends on the last). Show
   the two phases. Exactness requirement: identical `merges.txt` at every thread count (token ids come from merge order).
3. **Baseline done right.** IncrSerial (inverted index + lazy heap) is the baseline, not the naive trainer, which is
   255× slower. Speedups against a slow baseline would be meaningless.
4. **Phase 1 scales.** 3.98× at 5 threads, 5.06× at 11. Bucketed reduction, `schedule(dynamic,1)` work units.
   Figure ★ `speedup_wikitext.full_v32000.png` (left panel), ★ `weak_scaling.png`.
5. **The merge chain is the Amdahl term.** IncrSerial's merge phase stays at 1.0×; one merge per step (`incr-par`)
   gets 1.15×. Amdahl serial fraction 0.169. Figure: `speedup_wikitext.full_v32000.png` (middle panel), `amdahl.png`.
6. **The idea: batched rounds.** Take the longest best-first run of pairs that share no token; cut it where a tie
   could reorder it: k = max(min(K, j+1), g, 1). Example: words `eax`×2 and `df`×2 → only 1 merge is safe.
7. **The theorem.** From any state, the next k merges of sequential BPE are exactly this round, in order. Three
   lemmas: old pairs never rise; disjoint merges don't interact; a new pair always has an old witness. (Proof:
   `docs/notes/batched_merging.md`, report §5.)
8. **Span.** 31,743 merges in 2,561 rounds: 12.4× fewer sequential steps (4.7× at 100k). Figure ★ `span.png`.
9. **Making rounds fast.** Hashed owners fix load balance (2.30 → 1.08) but alone barely help (★ `owners_wikitext.
   full_v32000.png`); parallel rounds + skipping rounds too small to go parallel give **1.63×** at 5 threads.
10. **Heterogeneous cores.** At 11 threads the merge phase drops to 1.38×: every round waits for an E-core.
    `--merge-threads auto` merges on the 5 P-cores while phase 1 keeps all 11: the 11-thread run then merges as fast
    as the 5-thread one (378.8 vs 378.1 ms). Figure ★ `merge_threads.png`.
11. **Whole pipeline.** 3.91× at 11 threads (5.65 s → ~1.45 s). The remaining limit: the serial master (trace: master
    busy 304 ms vs 124 ms per worker).
12. **How we know it's exact.** 11 golden files from an independent Python reference; equivalence matrix (every engine
    × threads 1, 2, 3, 4, 8, 16); runtime oracle `--verify-batches`; independent simulator `tools/batchsim`;
    mutation tests (16 of 17 caught, the survivor equivalent); 2,736 benchmark runs with one hash per corpus;
    Hugging Face loads our files with the same token ids; ASan + TSan in CI.
13. **Demo** (section 5).
14. **Limits and next steps.** Tie-heavy corpora (TinyStories) gain nothing in the merge phase but lose nothing on
    P-cores; one laptop, no thread pinning; the serial master is the next Amdahl term (parallel selection is next).
15. **Related work.** BatchBPE batches merges but serially and changes the merge order; HF `tokenizers` and
    YouTokenToMe parallelise within one merge (like our `incr-par`). We found no prior trainer with several merges
    per parallel round *and* a proof of byte-identical output (search as of Nov 2026; `docs/notes/related_work.md`).

## 5. Live demo: ParaBPE Studio
Start: `cd /Users/tabrezlj/Deck/parabpe && python3 -I studio/serve.py`, open http://127.0.0.1:8765/ (it was running
at the time of writing). Full guide: `docs/notes/studio.md`.

**Already trained (in `runs/studio/`, WikiText full, vocab 32k):** race set `207548d9a00c` (IncrSerial, 1 thread) and
`0347722460ed` (incr-batch, 11 threads, `--merge-threads auto`, the newest run, so Replay and The work show it);
`0d98ffd8ec5d` (every round batched: the 2,561-round span run).

**Before presenting:** plug in the Mac (it was on battery at the time of writing), close other apps, open the page,
press Play once in each card, then Restart. Optional fresh race: Race card → "Train race set" (~8 s).

**Order (3 minutes):**
1. **The race:** Play. Lane A serial, lane B 11 threads with merges on the P-cores. At the flag: ~4× faster, and the
   badge shows both wrote the same `merges.txt`.
2. **Replay:** one row per thread; blue = pre-tokenizing in parallel, then yellow (master selects a batch) and green
   (threads rewrite words). Exactness badge turns green.
3. **The work:** squares = 1 MB work units filling in; press "Next round" a few times: several threads rewrite
   different real words in the same round; the underlined token is new.
4. **Benchmarks card:** 3.98× / 5.06× phase 1; 1.15× vs 1.63× merge phase.
5. **Hugging Face card:** Encode a sentence; same token ids as the reference.

**Fallback stills** (if anything breaks): `http://127.0.0.1:8765/#end`, `#at=0.3`, `#race&end`; or the report PDF
figures. Every number the demo shows was checked against the report on 2026-11-18.

## 6. Likely questions, with answers
- **Why only 1.63×?** The merge chain has a serial core (selection and heap updates on the master: 304 ms of master
  time vs 124 ms per worker at 5 threads). Batching cuts the steps 12.4× but each round still needs a serial selection.
- **Why does 11 threads merge slower than 5?** macOS can't pin threads; E-cores are ~0.4 of a P-core, and a round
  waits for its slowest owner. `--merge-threads auto` fixes it.
- **How do you know the output is identical, not just similar?** sha256 of `merges.txt` on every run and in every test;
  a proof; a runtime oracle; a simulator that shares no code; mutation tests that show the checks catch bugs.
- **Why not compare with Hugging Face directly?** It breaks ties by pair id, so its merge list differs slightly. As a
  ballpark it takes 4.08 s on 100 MB at 11 threads vs our 0.46 s, but our claim is exactness, not beating HF.
- **What is the theoretical ceiling here?** A compute-bound loop on this machine reaches ~6.3× at 11 threads (≈ 7.4
  P-core equivalents); pre-tokenizing is memory-bound and reaches 5.06×.
- **Does it work on Linux?** Yes: CI builds and tests on Ubuntu (GCC, ASan, TSan). Benchmarks are from the Mac only.
- **TinyStories?** Its merge phase is ~50 ms with mostly single-merge rounds (ties), so batching gains nothing; at
  5 threads it is at parity with IncrSerial (51.4 ms vs 51.4 ms), not slower.

## 7. Don't say
- Don't put **2,561 rounds** (every-round-batched mode) next to **1.63×** (default mode, 19,888 rounds). Quote each with
  its mode.
- Don't claim phase-1 work ran on specific P or E cores: threads migrate within a 17 ms work unit, so the core samples
  are weak there (phase-3 samples are fine).
- Don't say "first batched BPE" or "first parallel BPE": BatchBPE batches, HF parallelises. Say "first with several
  merges per parallel round and a proof of byte-identical output, as far as we found."
- Don't quote the 1.70× (`auto`) next to the 1.63× as if from one run (different baseline; see section 3).

## 8. Where things are
| Need | Path |
|---|---|
| Build, run, options | `README.md` / `README.pdf` |
| Full write-up (figures, proof, results) | `report/report.pdf`, source `report/report.tex` |
| Every number (LaTeX macros) | `report/numbers.tex` (regenerate: `.venv/bin/python -I report/numbers.py`) |
| Figures | `results/plots/*.png`; table view `results/plots/summary.md` |
| Proof and batch rule | `docs/notes/batched_merging.md` |
| Studio guide and demo script | `docs/notes/studio.md` |
| Architecture, method | `docs/PLAN.md` |
| Environment, decisions, lessons, task log | `docs/HANDOFF.md`; status table `docs/TASKS.md` |

## 9. Open items (none block the presentation)
- **Run-order test** (optional, ~3 min on mains power): `.venv/bin/python -I bench/run_bench.py
  bench/configs/merge_threads_order.yaml --require-ac`. With `auto`, TinyStories' whole run measured 5.82× vs 6.04×
  without; the gap is in phase 1, which the setting doesn't touch, and every `auto` run followed its all-threads run.
  The report attributes it to run order (heat) and says it is untested. If presenting it, say exactly that.
- **SPEC review (N2):** the spec was drafted with the AI assistant; the team review never happened.
- **Big-machine runs (N5):** optional, not done; all results are from one laptop.
- If anything above changes, regenerate the zip: `git archive --format=zip --prefix=parabpe/ -o
  ../parabpe-submission.zip HEAD && zip -d ../parabpe-submission.zip parabpe/CLAUDE.md parabpe/STATE.md`.
