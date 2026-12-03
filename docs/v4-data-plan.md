# v4 data plan: building a high-signal corpus for learning when to think

Written 2026-12-03. Window: 3-10 Dec 2026.

This is the dedicated plan for the v4 data. The overall project plan is `docs/v4-plan.md`. The facts about the v2/v3 data, with file and line references, are in `docs/data-method.md`. Rules from `CLAUDE.md` apply throughout.

Contents:
1. Goal and what "good data" means here
2. Definitions
3. Design targets (numbers we commit to)
4. Sources
5. Procedural generators
6. The build pipeline, stage by stage
7. Answer-key audit (Gemini as checker)
8. Self-labelling protocol (the core measurement)
9. Quality gates and selection
10. Splits and evaluation sets
11. Contamination and leakage
12. Compute, cost and schedule
13. Deliverables and acceptance criteria
14. Risks and what we do about them
15. What goes in the paper

---

## 1. Goal and what "good data" means here

The paper claims that the input question should decide which kind of thinking a model uses:
- jev: a one-step decision read from the option-letter logits;
- direct: an instant answer;
- cot: brief reasoning.

We measure that decision on the model itself rather than deciding it by hand.

For that claim, a good item is not just a correct question with a correct answer. It is one where the choice of mode matters, and where we can measure which mode wins reliably.

The v3 data falls short on this:
- 63-64% of items are near-ties, where the top two modes are within 0.05 utility. They mostly teach nothing about switching.
- One genre (comparisons) is 99.7% jev at 8B. A router can learn the genre and look clever.
- With only K = 4 samples per mode, the contested items, which carry the signal, have the noisiest labels.

v4 fixes this by design. We collect widely, measure every item on four model sizes, and keep a training set chosen for switching signal, with the mix of modes and skills controlled.

## 2. Definitions

These are used throughout and must match the code.

- **Item:** one question with a gold answer, in the existing `Item` schema (`kwtfs/data/schema.py`). v4 adds four fields: `skill`, `lang`, `answer_type`, `source_split`.
- **Mode availability:** jev needs options (at most 6, letters A-F). Open-answer items can use only direct and cot.
- **p_m(model):** the probability that mode m answers correctly for that model.
  - For direct and cot, it is the share of K sampled completions that are correct.
  - For jev, it is the softmax probability of the gold letter over the option letters. This is the "soft" score; the v3 code used argmax 0/1, see `docs/data-method.md` gap 4. The argmax is kept as `jev_correct`.
- **t_m:** mean generated tokens for mode m. jev counts as 1 token. **s_m** is mean wall-clock seconds on the labelling hardware.
- **U_m = p_m − λ·t_m.** λ = 0.0005 per token is the v2/v3 setting. v4 stores p, t and s, so any λ can be applied later. Labels are produced for λ in {0, 0.00025, 0.0005, 0.001, 0.002}.
- **Label:** argmax_m U_m. Exact ties go to the cheaper mode (jev < direct < cot).
- **Margin:** U_best − U_second.
- **Ambiguous:** margin < 0.05.
- **Stable:** labels from two disjoint halves of the samples agree. With adaptive sampling (8.4), the stability test uses all samples.
- **Signal item:** an item that, for at least one model on the ladder, is non-ambiguous and stable.
- **Ladder:** Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B, all instruct checkpoints with thinking off for profiling, as in v2/v3.
- **Flip item:** a signal item whose label differs between at least two ladder sizes. These are the most valuable: they show the best mode depends on the model, not just the question.

## 3. Design targets

These are the commitments the build is checked against.

| target | value |
|---|---|
| candidate pool (after schema check and dedup, before labelling) | 30,000-40,000 items |
| final v4 training pool (SFT + RL) | 15,000-20,000 items |
| label mix in the training pool, measured at the size being trained | about 1/3 fast-clear (jev or direct clearly best), 1/3 cot-clear, 1/3 contested or flip |
| pure ties (all modes equal at every size) in training | at most 15% |
| no single source | above 20% of the training pool |
| no single genre or skill with one mode | above 90%, unless kept as an explicit fast-mode anchor (capped at 5% of the pool) |
| label stability on non-ambiguous items, per size | at least 90% (v3: 88.9%) |
| cross-fitted headroom over the per-genre lookup, per size | at least 0.05 (v3: 0.058) |
| answer-key error rate after audit, estimated per source | below 1% for public sources; 0% by construction for procedural |
| near-duplicates across splits | 0 (MinHash and semantic) |
| open-answer share (direct vs cot only, no jev) | 20-30% |

## 4. Sources

Scope (user decision): fundamental reasoning, no African-language subset. Every source uses its train split only for training. Public test splits are evaluation-only.

Licences and Hub IDs below are what we expect. Each one is verified on the Hub (card, licence tag, terms) in stage B1 before anything is downloaded. Anything we may not redistribute ships as IDs and scripts only.

### 4.1 Kept from v3 (unchanged loaders)

These stay for continuity, so v2/v3 numbers remain comparable.

| source | role in v4 |
|---|---|
| bev-decision | jev anchor: real decision questions over 18 domains |
| GSM8K | cot-clear at small sizes; contested at 8B |
| AQuA-RAT | cot vs direct with options; noisy, so audited hard |
| ARC (Easy, Challenge) | Easy is a jev anchor; Challenge is contested |
| OpenBookQA | jev vs cot |
| CommonsenseQA | jev anchor; about 10% ambiguous items flagged in v2, so audited hard |
| procedural v3 (compare, arith, rubric) | exact gold with difficulty knobs |

### 4.2 New public sources (candidates, to verify)

The expected mode is a hypothesis. Measurement decides, and a source that turns out to be all ties is capped or dropped in section 9.

| family | candidate | answer type | expected mode pressure | why it adds signal |
|---|---|---|---|---|
| short arithmetic word problems | SVAMP, ASDiv, MAWPS | open number | direct vs cot boundary | small enough that direct sometimes works, more often at larger sizes; a natural flip source |
| competition math, numeric subset | MATH (train; keep integer or simple-fraction answers, levels 1-3) | open number | cot-clear | cot keeps winning even at 8B; keeps the cot end honest |
| implicit multi-hop yes/no | StrategyQA | yes/no options | jev vs cot | looks like a quick decision but often needs hidden steps: a "trap" family |
| reading yes/no | BoolQ (passage-limited to fit the prompt budget) | yes/no options | jev / direct | a decision that needs lookup, not reasoning |
| physical and social commonsense | PIQA, SIQA, WinoGrande | options | jev-clear | fast anchors that are not trivial |
| deductive logic | FOLIO, ProofWriter-style (depth 1-3), LogiQA (licence check) | options | cot vs jev by depth | depth is a knob: shallow is jev, deep is cot |
| science, harder | SciQ | options | jev / direct | broadens knowledge beyond ARC |
| quantitative comparison and estimation | NumGLUE subsets (licence check) | mixed | direct vs cot | numeric sense without long chains |

Evaluation-only (never trained on, used in dedup):
- MMLU-Pro (a subset of reasoning-heavy and recall-heavy categories);
- BBH (multiple-choice tasks only, for example logical deduction, date understanding, tracking shuffled objects);
- GPQA Diamond (gated; scored locally, never redistributed);
- the test splits of every source above.

### 4.3 What is out

- Sources with no train split, unclear licences that forbid research use, or loaders that fetch from outside URLs.
- Long-context reading (prompts over the token budget).
- Code generation, which needs execution to grade.
- Translated sets.

## 5. Procedural generators

Generators give exact gold and a difficulty knob we control, so we can place items on the switching boundary on purpose. Each one is a function `gen(rng, difficulty) -> Item` with unit tests.

Every generator must keep:
- yes/no balance;
- gold-letter position balance;
- near-miss distractors (the errors a quick guess makes);
- a numeric answer when open.

| generator | example | knobs | expected boundary |
|---|---|---|---|
| compare (v3, extended) | "Is 48,213 more than 48,231?" | digits 2-9; gap 1 to large; distractor framing ("at least", "not more than") | jev at small digits and large gaps; cot at tiny gaps with many digits |
| arith (v3, extended) | multi-step shop or inventory | digits 1-5; steps 1-5; options shown or not | direct at 1 step; cot at 3 or more |
| rubric (v3) | nested scoring rules | depth 1-4 | jev at depth 1; cot at depth 3 or more |
| dates (new) | "What weekday is 17 days after Tuesday?" / "How many days from 3 March to 14 April?" | offset size; month boundaries; leap years | direct for small offsets; cot across months |
| counting (new) | "How many times does 'r' appear in 'strawberry'?" / count items in a short list | string length; target frequency | a known failure of fast modes; flips with size |
| sort and rank (new) | "Which is third largest: 41, 17, 88, 23, 56?" | list length; rank asked; near values | jev for max/min; cot for middle ranks |
| units (new) | "How many minutes are in 2.5 hours?" | conversion depth (1-3 hops); numbers | direct at 1 hop; cot at 3 |
| logic grid (new) | 3-4 people, 3 attributes, 3-5 clues; "Who owns the cat?" | people; clue count; indirect clues | jev with a direct clue; cot when it takes chaining |
| object tracking (new) | "A has the ball, swaps with B, B swaps with C... who has the ball?" | swaps 1-7 | jev at 1-2 swaps; cot at 5 or more |

Each generator produces items at every knob level. Selection (section 9) keeps the mix that carries signal after measurement.

## 6. The build pipeline, stage by stage

Code lives in kwtfs-public on branch `v4-corpus`. Every stage writes a file plus a JSON report, mirrored to GCS under `v4/corpus/`.

| stage | what it does | output | check |
|---|---|---|---|
| B1 Register | Verify every source on the Hub: ID, config, train split, row count, licence tag, card terms, answer format. Record decisions. | `docs/data/SOURCES.md` (extended), `sources_v4.json` | every source has a decision and a reason |
| B2 Download | Fetch train splits (and eval-only test splits) into `data/kwtfs/raw/`, with content hashes | raw files + hashes | hashes recorded |
| B3 Normalise | Loader per source into `Item`; fill `skill`, `lang`, `answer_type`, `source_split`; shuffle options with a fixed per-item seed | `pool_raw.jsonl` | the schema check passes on every row kept; reject counts per source |
| B4 Length | Render the longest profiling prompt (cot) with the Qwen3 tokenizer; drop items over 448 tokens. This is the same budget RL uses, so no item is profiled that RL cannot train on. | report | no item above budget |
| B5 Exact and near dedup | MinHash on word 5-grams (Jaccard at least 0.8, same gold) across the whole pool, including eval-only sets and the frozen v3 test, val and OOD. Eval items are passed first, so the training copy is the one dropped. | `pool_dedup.jsonl` | 0 near-duplicates across the train/eval line |
| B6 Semantic dedup | Embed questions with a small open sentence-embedding model; pairs above a cosine threshold (set on a hand-checked sample of 200 pairs) are reviewed by rule (same gold and same numbers means duplicate) | report with examples | the threshold and its precision on the sample are written down |
| B7 Answer-key audit | Section 7 | `audit_decisions_v4.json` | the error estimate per source is below target |
| B8 Profile | Section 8 | `profiles/<size>.jsonl` | every item profiled on every size |
| B9 Label and gate | Section 9 | `labels_v4.jsonl`, `gates_v4.json` | gates pass per size |
| B10 Select and split | Sections 9-10 | `items_v4.jsonl` + `MANIFEST.sha256` | design targets in section 3 met |
| B11 Datasheet | Gebru et al. datasheet for the corpus | `docs/data/DATASHEET_v4.md` | every section filled with generated numbers |

## 7. Answer-key audit (Gemini as checker)

Gemini checks the answer keys and adds descriptive tags. It never sets the mode label, which is self-measured. That separation is part of the method.

Protocol:
1. **Solve.** Gemini (Flash-class, temperature 0) solves every non-procedural item with reasoning, and returns the answer and a confidence. The instructions and format examples sit in a cached context; only the item changes per call.
2. **Check.** If Gemini disagrees with the gold, a second independent call re-solves it with a different prompt wording. If both disagree with gold and agree with each other, the item goes to the review queue.
3. **Triage the queue.**
   - Procedural items are right by construction: any flag is a model error, and it is logged.
   - bev items whose labels record real outcomes stand as they are.
   - Everything else is fixed (when the correct answer is clear and among the options), dropped (no correct option, two correct options, or the question is ambiguous), or kept with a written reason.
   - The old gold is kept in `meta.gold_before_audit`.
4. **Human spot-check.** The user reviews a random sample of 100 decisions. The agreement rate is reported in the paper.
5. **Tags (one cached call per item):** `skill`, the number of reasoning steps a person would need (0, 1, 2-3, 4 or more), whether the wording is ambiguous, and whether outside knowledge is needed. These are for analysis only (section 15), not for labels.

Error estimate per source: flagged-and-confirmed / audited, with a Wilson interval.

Cost: cap $40 overall for v4 Gemini use. Steps:
- pilot on 500 items to get tokens per item;
- extrapolate;
- run only if the estimate fits;
- cache by item hash so nothing is paid for twice.

## 8. Self-labelling protocol (the core measurement)

### 8.1 Prompts and caps

These are the same as v2/v3, so labels stay comparable:
- system "You are a careful assistant.", thinking off;
- the rotating example letter;
- jev is one forward step over the option letters;
- the direct cap is one shared constant for profiling and evaluation (fixes the 32/48 mismatch, gap 5);
- the cot cap is 256 tokens.

### 8.2 Inference engine

vLLM, batched, with automatic prefix caching. All modes of one item share the question prefix, so prefill is paid about once.
- 0.6B, 1.7B and 4B on spot T4 GPUs (fp16).
- 8B on spot v5e/v6e TPU with vLLM-TPU. If vLLM-TPU is not workable in the time, fall back to the existing JAX profiler (`kwtfs/data/profile.py`), which already resumes from GCS.
- jev reads the logits of the single next token restricted to the option letters (vLLM `logprobs` with the letter tokens), so it matches the v3 read-out.

**Equivalence check (mandatory before the full run).** On 300 v3 items, the vLLM profile at 4B and 8B must reproduce the stored v3 profile:
- jev letter agreement at least 99%;
- per-mode accuracy within sampling error;
- token counts within 5%.

If it fails, find the difference before going on.

### 8.3 Sampling

Temperature 0.7, as in v3. The first round is K = 4 samples for direct and cot.

### 8.4 Adaptive top-up

After round one, an item gets K = 12 (8 more samples) for the sampled modes, on that size, if:
- its two half-labels disagree; or
- its margin is below 0.10.

This spends samples where the label is uncertain. Expected share topped up: 30-40% of items.

### 8.5 What is stored per item × size × mode

- every completion;
- correct or not;
- tokens;
- wall-clock seconds;
- for jev, the full letter distribution.

Nothing is aggregated away, so any later label rule can be recomputed without re-running models.

### 8.6 Order and resume

Profile in this order: frozen v3 eval files first, then new eval, then training candidates. Mirror to GCS after every batch, so a preempted spot machine resumes.

## 9. Quality gates and selection

### 9.1 Gates per size, reported per source and skill

- **Stability** on non-ambiguous items: target at least 90%.
- **Cross-fitted headroom:** the oracle picks on half the samples and scores on the other half, minus the best per-genre lookup. Target at least 0.05.
- **Ambiguity share.**
- **Mode mix per skill.**
- **Signal density:** the share of signal items.

### 9.2 Source triage

A source is:
- kept, if its signal density at any size is at least 25%;
- capped as a fast anchor, if it is mostly jev-clear (at most 5% of the pool);
- dropped, if it is mostly pure ties or fails the answer-key audit.

Every decision and its numbers go in `SOURCES.md`.

### 9.3 Selection algorithm (deterministic, seed 0)

1. Start from all audited, deduplicated, profiled items.
2. Score each item: signal = max over sizes of (margin × stable), with a bonus for flip items.
3. Fill the training pool by strata (source × skill × label class at the training size) toward the section 3 mix. Within a stratum, take the highest-signal items first, but keep 15% from the low-signal end so the pool is not only hard cases.
4. Enforce the caps: source at most 20%, anchors at most 5%, pure ties at most 15%.
5. Freeze the pool and write the hashes.

Report the label mix at every size, not only the one being trained. One pool serves all sizes: the mix differs per size, and that difference is itself a result.

## 10. Splits and evaluation sets

- **Frozen v3 sets:** test (799), val (299), OOD (460) and hard OOD (350) stay byte-identical and hashed. Every v4 model is also scored on them, for continuity with the published numbers.
- **v4 test:** stratified by source × skill × label class from the new pool, about 1,500 items.
- **v4 val:** about 600 items, for development and early stopping only.
- **v4 OOD, held-out sources:** at least two whole new sources never seen in training, chosen before profiling (for example StrategyQA and one logic source), plus at least two whole held-out generators (for example object tracking and logic grids). This is a stronger OOD test than held-out digits.
- **Eval-only benchmarks:** subsets of MMLU-Pro, BBH and GPQA Diamond, profiled on the ladder for SwitchBench, never trained on.
- **SFT/RL split:** the rest of the training pool, 5/8 SFT and 3/8 RL as in v3, stratified.
- **Sealing:** all eval files are hashed in `MANIFEST.sha256`, and the evaluator refuses a file whose hash does not match. Test is opened once per reported model.

## 11. Contamination and leakage

- **Train/eval leakage:** prevented by B5 and B6 across the whole pool.
- **Pretraining contamination (gap 7).** For each source, take 200 items. Profile the original and a perturbed version (options shuffled and numbers changed where the gold can be recomputed; otherwise a meaning-preserving paraphrase checked by Gemini) on 1.7B and 8B. A significant accuracy drop on the original vs perturbed (paired test) flags memorisation. Report it per source, and flag or drop sources that fail.
- **Probe leakage:** the cross-fitting rule from v3 stays. No RL item is scored by a probe trained on that item.

## 12. Compute, cost and schedule

### 12.1 Rough estimate (the pilot replaces this with measured numbers)

Generated tokens per item per size:
- cot about 4 × 120;
- direct about 4 × 15;
- jev 1;

so about 540 tokens, plus about 35% for top-ups, about 730 in total.

For 40,000 items that is about 29M generated tokens per size, and about 117M across the ladder. Prefill is mostly shared through the prefix cache.

At assumed batched vLLM throughputs, roughly:

| size | hardware | tokens/s | hours |
|---|---|---|---|
| 0.6B | T4 | 3,000 | 3 |
| 1.7B | T4 | 2,000 | 4 |
| 4B | T4 | 700 | 12 |
| 8B | v6e-1 | 2,000 | 4 |

Spread over several spot machines, the labelling should cost in the tens of dollars, well inside the $500 v4 budget. Gemini audit: single-digit to low tens of dollars, inside the $40 cap.

These are assumptions until stage P1 measures them.

### 12.2 Pilot (P1, before any full run)

Profile 500 items on every size and hardware option. Measure throughput, cost per 1,000 items and the vLLM equivalence check. Write `runs/v4_pilot.json`, and report the full-run estimate to the user.

### 12.3 Cost safety

- Spot only.
- Every machine self-deletes when its queue is empty or on error.
- A budget watchdog runs.
- Outputs go to private buckets only.
- After every batch, list VMs and TPUs in every zone and report what is still running.

### 12.4 Schedule

| day | work |
|---|---|
| Wed 3 Dec | B1 register; generator specs; Phase 0 fixes to the current pipeline |
| Thu 4 Dec | B2-B4 download, normalise and length; generators written and tested |
| Fri 5 Dec | B5-B6 dedup; frozen-set hashing; Gemini pilot; vLLM pilot and equivalence check (P1) |
| Sat 6 Dec | B7 answer-key audit (full); full profiling launched on all four sizes |
| Sun 7 Dec | profiling continues; adaptive top-ups; contamination check |
| Mon 8 Dec | B9 labels and gates per size; source triage |
| Tue 9 Dec | B10 selection and splits; SFT and RL files built; probe fitted per size |
| Wed 10 Dec | B11 datasheet; data freeze; handoff to retraining |

## 13. Deliverables and acceptance criteria

The data is frozen on 10 Dec only if all of these hold:

1. `items_v4.jsonl` and every split file are hashed in `MANIFEST.sha256`.
2. Every item has profiles on all four sizes, with every completion stored.
3. `gates_v4.json` meets the section 3 targets at every size, or each miss is explained.
4. `SOURCES.md` has a decision with numbers for every source.
5. `audit_decisions_v4.json` exists, with the human spot-check result.
6. The contamination report exists per source.
7. `DATASHEET_v4.md` is complete, with every number generated by a script.
8. The pipeline rebuilds from raw downloads with one command, and its tests pass.
9. The SFT and RL files exist for each size to be trained, with cross-fitted probe utilities.

## 14. Risks and what we do about them

| risk | what we do |
|---|---|
| vLLM results differ from the v3 profiler (prompt rendering, sampling, letter tokenisation) | the equivalence check in 8.2 blocks the full run until it passes |
| New sources turn out to be mostly ties | measured in 9.2; capped or dropped; generators fill the boundary on purpose |
| A licence turns out to forbid redistribution | ship IDs and scripts only, as for bev, OBQA and ARC now |
| Spot capacity is short in a zone | the orchestrator tries several zones; profiling resumes from GCS |
| Gemini audit over-flags (it solves wrongly) | two independent calls must agree before an item is queued; procedural flags measure Gemini's own error rate |
| The time runs out | order of priority: frozen v3 eval sets on the ladder, then new sources, then generators. A smaller pool with clean labels beats a bigger noisy one |

## 15. What goes in the paper

The data section reports:
- the pipeline;
- the source register;
- the audit error rates;
- the gates per size;
- the contamination results.

The analysis section uses the ladder labels:
- how the best-mode mix moves from 0.6B to 8B, per skill;
- how often an item flips, split into clear changes and near-tie flips;
- which skills move to faster modes as models grow;
- how far an outside view of "needs reasoning" (Gemini's step-count tag, and a person's) agrees with each size's self-measured label.

We expect that last agreement to be partial and to change with size. That is the evidence that mode labels must be measured on the model, not assigned to the question.
