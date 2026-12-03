# v4 plan: a high-signal switching corpus, labelled across model sizes, and a benchmark

Written 2026-12-03. Target: Deep Learning Indaba 2026 call for papers (special IJCAI volume). Abstract due 20 Dec 2026, full paper due 28 Dec 2026, notification 25 Feb 2027, camera-ready 15 Apr 2027.

The data facts this plan builds on are in `docs/data-method.md` (PR #3, branch `docs/data-method`). Read that first. Rules from `CLAUDE.md` apply throughout.

## 1. The research idea, stated once

The input question should decide which kind of thinking the model uses at test time:
- `jev`: a one-step decision read from the option-letter logits;
- `direct`: an instant answer, no reasoning;
- `cot`: brief reasoning.

We do not decide the right mode for a question by hand. We measure it on the model itself (self-labelling): run the model in every mode, record accuracy and cost, and label the mode with the best utility. Then we train the model to pick that mode from the input alone, using a regret reward that charges it for the utility a bad choice gives up.

v2 (4B) and v3 (8B) showed that this works, and that the regret reward beats outcome-only RL, most of all out of distribution (+34 points on hard OOD at 8B).

What v4 adds:

1. **Data as the contribution.** A corpus built so that every item carries switching signal, cleaned and audited to a standard a reviewer can check.
2. **Labels across a model ladder.** The same questions labelled on Qwen3-0.6B, 1.7B, 4B and 8B. The best mode for a question is a property of the question and the model, not the question alone. v3 already saw 21% of labels change from 4B to 8B.
3. **SwitchBench.** A benchmark that scores any routing policy on accuracy against cost against latency, per model size, with an oracle and simple baselines. It is open, so other people can test their own routers on it.
4. **Retraining on the new corpus,** as far as time and budget allow (see 7 for the fallback).

Track fit for the Indaba call: Datasets and Benchmarks (main), with Natural Language Processing and ML/DL as secondary.

## 2. What is wrong or thin in the current data (from `docs/data-method.md`)

Each item here becomes a task in Phase 0 or Phase 1.

| # | issue | why it matters |
|---|---|---|
| G1 | 63-64% of items are ambiguous: the top two modes are within 0.05, mostly jev-vs-direct ties on easy option questions | most items teach nothing about switching; the signal is concentrated in about a third of the corpus |
| G2 | Only 6 public sources across 3 genres, plus 3 procedural genres; the comparison genre is 99.7% jev at 8B | narrow; easy to argue the router just learns the genre |
| G3 | The jev label uses argmax (0/1); the paper says it uses the gold-letter probability | a claim/code mismatch a reviewer could catch |
| G4 | The direct cap is 32 tokens in profiling and 48 at evaluation | labels and eval measure slightly different modes |
| G5 | The 448-token RL filter, the v2 utilities script and `items_v3.jsonl` assembly are not code | not reproducible |
| G6 | No contamination check against Qwen3 pretraining | reviewers will ask |
| G7 | K = 4 samples per sampled mode; p in steps of 0.25 | noisy labels on exactly the items that matter (the contested ones) |
| G8 | The audit was model-assisted, and the human spot-check is pending | the gold keys are not independently verified |
| G9 | The sealed test is sealed by convention only | no hash, so "opened once" cannot be shown |
| G10 | Cost is counted in tokens only; latency is measured at eval, not at labelling | the "speed" claim rests on one eval-time measurement on one chip |
| G11 | The 21% and 13.8% label-change figures include near-tie flips | the headline overstates real change |
| G12 | The checkpoint-resume bug is not fixed in `kwt/grpo.py`, and three v2 seeds are under-trained | must be fixed before any 4B RL in v4 |

## 3. Phases

Every phase has stages. Every stage has an owner (agent or user), an output, and an exit check. A stage that spends money has an approval gate: the agent asks the user first and states the cost.

### Phase 0: make the current pipeline exact and measurable (3-5 Dec)

No new data yet. CPU only, no spend.

| stage | work | output | exit check |
|---|---|---|---|
| 0.1 | Fix G3: store the jev gold-letter probability as `p_m` for jev (keep the argmax as `jev_correct`). Recompute labels from stored profiles; no re-run needed. Report how many labels change. | `labels.py` option `--jev-score {argmax,prob}`; a table of label changes | tests pass; the paper text and code say the same thing |
| 0.2 | Fix G4: one constant for the direct cap, used by profile and eval (pick 48 and note it, or re-profile direct only) | one shared constant | grep shows one definition |
| 0.3 | Fix G5: turn the 448-token filter, the v2 utilities annotate and the `items_v3` assembly into modules with tests | `kwtfs/data/rl_filter.py`, `kwtfs/data/assemble.py` | rebuilding the v3 RL file gives the same 4,173 ids |
| 0.4 | Fix G9: write a SHA-256 manifest of every split file and commit it; the eval refuses a test file whose hash does not match | `data/MANIFEST.sha256` | eval fails on a tampered file |
| 0.5 | Fix G11: split the 4B→8B and base→SFT label changes into clear changes and near-tie flips | numbers in `docs/data-method.md` | both figures reported with the split |
| 0.6 | Signal audit of the existing 12,998 items: per source and per genre, report the share of non-ambiguous items, the mean utility gap between best and second mode, label stability, and the cross-fitted headroom | `runs/signal_audit.json` + a short note | this decides which sources to keep, cap or drop in Phase 1 |
| 0.7 | Port the checkpoint-resume fix (f3c7d47) to `kwt/grpo.py` (G12) | commit | the resume test from kwtfs-public passes here |

### Phase 1: design and build the v4 corpus (4-10 Dec)

Goal: about 30-40k items before filtering, about 15-20k after, with high switching signal, more domains, and clean gold. Every source uses its train split only (test splits go to evaluation only, never to training).

**1.1 Selection principle: keep items that carry signal.** An item carries switching signal if, for at least one model on the ladder, the modes differ in utility by more than the ambiguity margin. Plan the mix by mode-label share, not by source:

- about one third where a fast mode (jev or direct) is clearly best;
- about one third where cot is clearly best;
- about one third contested (the best mode flips across model sizes, or the margin is small but stable). These teach the decision boundary.

Pure ties (every mode equally right or wrong at every size) are capped at 15% of the training splits. A few must stay, so the model keeps learning that fast is fine when it is.

**1.2 Candidate sources.** Licences, Hugging Face IDs and redistribution terms are verified in stage 1.3 before anything is downloaded. Anything we cannot redistribute ships as IDs and scripts, as now.

| family | candidates (train splits) | mode it should stress | why |
|---|---|---|---|
| keep from v3 | bev-decision, GSM8K, AQuA-RAT, ARC, OpenBookQA, CommonsenseQA, procedural | all | continuity with v2/v3, so results stay comparable |
| arithmetic word problems | SVAMP, ASDiv, MAWPS | cot vs direct | small problems where direct sometimes suffices; good contested items |
| competition math with numeric answers | MATH (numeric-answer subset) | cot | items where cot clearly wins, even at 8B |
| yes/no with hidden steps | StrategyQA, BoolQ | jev vs cot | look like quick decisions but often need multi-hop reasoning; ideal "trap" items |
| commonsense and physical | PIQA, SIQA, WinoGrande, HellaSwag | jev | fast-mode anchors; check they are not all ties |
| logic and deduction | FOLIO, LogiQA, ProofWriter / RuleTaker style | cot vs jev | the answer is an option, but you have to reason to reach it |
| reading and lookup | short-context multiple-choice reading (for example RACE) | direct / jev | broadens the decision genre |
| new procedural generators (ours, exact gold) | date arithmetic, counting letters or items, sorting and ranking, multi-step comparisons, unit conversion, logic grids | all, with a difficulty knob | full control of difficulty, so we can place items exactly on the switching boundary |

Evaluation-only, never trained on: MMLU-Pro, BBH, GPQA (gated; not redistributed), the public test splits of the sources above, and a new hard-OOD v4 set (1.6).

**1.3 Licence and provenance register.** Extend `docs/data/SOURCES.md`: HF ID, config, split, licence tag, redistribution decision, and download date, plus a content hash per source.

**1.4 Normalise.** Every new source becomes the existing `Item` schema. Add fields:
- `skill` (for example arithmetic, multi-hop, lookup, commonsense);
- `lang`;
- `answer_type`;
- `source_split`.

Run the existing schema check.

**1.5 Clean and dedup.**
- Run MinHash dedup across the whole pool, including the eval-only sets, so no training item is a near-copy of an eval item.
- Add a semantic dedup pass on embeddings for paraphrases, to catch the same problem with different wording.
- Do the dedup before splitting, as now.

**1.6 Splits.**
- Keep the v3 test, val, OOD and hard-OOD files frozen and hashed, so v2/v3 numbers stay comparable.
- Add a v4 test cut from the new sources.
- Add a v4 OOD made of whole held-out sources (for example, all of StrategyQA held out) and whole held-out skills. A held-out source is a stronger OOD claim than held-out digits.

**1.7 Contamination check (G6).** For every source, compare base-model accuracy on the original items against the same items with options shuffled and lightly paraphrased. A big drop flags memorisation. Report the result per source, and drop or flag sources that fail.

### Phase 2: gold-answer audit with Gemini as an independent checker (6-11 Dec)

Gemini checks the answer keys and tags items. It does not choose the mode label. The mode label stays self-measured, because the whole point is that the best mode depends on the model being trained. Using an outside model to decide "needs reasoning" would replace that with a guess.

| stage | work | output |
|---|---|---|
| 2.1 | Gemini solves every item with reasoning. Where it disagrees with the gold, a second, independent Gemini call re-checks it. Where both disagree, the item goes to a review queue. | `audit/gemini_flags.jsonl` |
| 2.2 | Triage the queue: procedural items are right by construction; the rest are fixed, dropped or kept with a written reason, in `audit_decisions.json`. The user reviews a random 100 of the decisions (closes G8). | updated `audit_decisions.json`; spot-check record |
| 2.3 | Gemini adds descriptive tags only: skill, the number of reasoning steps a person would need, ambiguity of the question text, and language. | tag columns |
| 2.4 | Write down agreement figures: how often Gemini's view of "needs reasoning" matches each Qwen size's self-label. This is a result in its own right: we expect agreement to be partial and to change with model size, which supports the claim that labels must be model-relative. | `runs/external_vs_self.json` |

Cost control:
- Use a Flash-class model with a fixed seed and temperature 0, cache every response by item hash, and never re-query a cached item.
- Pilot on 500 items first to measure tokens per item, then ask the user to approve the full run with a dollar estimate.
- Log energy and cost per call batch (see 6).

### Phase 3: self-labelling across the model ladder (8-15 Dec)

Profile every v4 item on Qwen3-0.6B, 1.7B, 4B and 8B in every mode, with the same prompts and caps (after the 0.2 fix).

| stage | work |
|---|---|
| 3.1 | **Pilot.** 500 items on each size. Measure items per hour and dollars per 1,000 items on each hardware option (T4 spot GPU for 0.6B/1.7B/4B, v5e or v6e spot TPU for 8B). Write a full cost estimate and get approval. |
| 3.2 | **Adaptive sampling (fixes G7).** Start with K = 4 for direct and cot. Where the label is unstable or the top two utilities are within 0.1, add 8 more samples (K = 12). Store every sample. |
| 3.3 | **Soft jev (fixes G3).** Store the full letter distribution, and score jev by the gold-letter probability. |
| 3.4 | **Cost.** Record tokens and wall-clock time per completion on the labelling hardware. Store both, so λ can be set per token or per second. |
| 3.5 | **Labels and gates.** Compute labels for a grid of λ values, not one. Run the gates (stability, cross-fitted headroom, ambiguity) per size and per source, and drop sources that fail the signal audit. |
| 3.6 | **Signal-based selection.** Using the ladder labels, choose the final training items by the 1.1 mix rules. Freeze them and write the hash manifest. |

Infrastructure:
- Run jobs through the self-deleting orchestrator VM with a budget watchdog (`scripts/orchestrator_vm.sh`). For GPUs, add a T4 variant of the same pattern.
- Mirror every output to GCS as it is produced, so a preempted job resumes where it stopped.
- After every batch, list all VMs and TPUs in every zone and report anything still running.

### Phase 4: SwitchBench (12-18 Dec, overlaps Phase 3)

A benchmark that answers: for this model size, how much accuracy do you keep and how much time and compute do you save by choosing a mode per question?

**Contents (released):**
- item IDs and text where the licence allows;
- for each item × model size × mode: accuracy over K samples, the gold-letter probability, tokens and seconds;
- splits and hash manifest;
- a scorer script.

**Policies scored:**
- always jev, always direct, always cot;
- Qwen3's own thinking mode on and off (as an outside reference);
- a per-genre lookup;
- a probe router on hidden states;
- a random router at matched cost;
- the cross-fitted oracle;
- our trained models (from v3 and from Phase 5).

**Metrics:**
- accuracy;
- mean tokens;
- mean latency;
- accuracy per 1,000 tokens;
- area under the accuracy-cost curve as λ sweeps;
- regret against the oracle;
- routing accuracy on non-ambiguous items;
- the share of the oracle's gain each policy captures.

**Plots:**
- accuracy against cost frontiers, one per size;
- how the best-mode mix changes with size (0.6B → 8B), per source and skill;
- label flow between sizes (which items move to faster modes as models grow).

### Phase 5: retrain on the v4 corpus (13-24 Dec, as budget allows)

Order of priority. Stop where the budget or the calendar runs out.

1. **1.7B and 4B, E2 vs E3b, 5 seeds each.** These are cheap. Five seeds lift the permutation-test floor from .05 to .008.
2. **8B, E2 vs E3b, 3 seeds.** Only if the cost estimate fits.
3. **0.6B:** SFT plus E3b, to show where the method stops working.
4. **E7 (on-policy labels), more seeds at one size,** to settle the v3 single-seed result.

Evaluate each run on the frozen v3 test, OOD and hard OOD (for continuity), the v4 test and the v4 held-out-source OOD, through the SwitchBench scorer.

### Phase 6: paper, release, submission (15-28 Dec)

| date | deliverable |
|---|---|
| 15 Dec | outline and figure list frozen; numbers come from generated JSON only, never typed |
| 19 Dec | abstract final (user writes or approves); submitted by 20 Dec |
| 24 Dec | full draft; datasheet (Gebru et al. format) for the corpus and SwitchBench |
| 27 Dec | internal review by a fresh agent with no context, which tries to break each claim against the code and data |
| 28 Dec | full paper submitted |
| after | release the dataset and LoRA adapters to the personal Hugging Face account, only on the user's say-so |

## 4. How agents run this

- One coordinating session (this one) holds this plan and the decisions.
- Each phase is a separate worker session with a standalone brief. It reports back with files and numbers, not opinions.
- Workers commit to feature branches and open draft PRs. They never push to `main`, the blog or a public repo without the user's OK.
- Every claim in the paper is traced to a file and line, the way `docs/data-method.md` does it.
- A scheduled check-in every few hours reports what ran, what it cost and what is still running.

**Stop and ask the user before:**
- creating any paid resource (VM, TPU or a large Gemini run), with the cost estimate;
- dropping a whole source;
- changing the frozen v3 eval files;
- anything public.

## 5. Budget and cost safety (user decision, 2026-12-03)

- GCP: up to $500 for v4, covering labelling and training. Spot capacity only, cheapest that works. TPUs may stay up while work is queued on them, but are deleted when the queue is empty.
- Inference for labelling uses vLLM: on spot T4 GPUs for 0.6B-4B, and vLLM-TPU on spot v5e/v6e for 8B. Batched, with prefix caching, since all modes of one item share a prompt prefix. Phase 3.1 measures the throughput and cost of each option before the full run.
- Gemini: up to $40. Use context caching for the shared instructions, cache every response by item hash, and send work in batches. Beyond the answer-key audit and tags, Gemini may also help with analysis (failure clustering, error taxonomies, source scouting). It never sets the mode label, which stays self-measured.
- Every VM self-deletes on an empty queue or an error. Spot TPUs are deleted, never left stopped. Weights and logs go to the project's private buckets, never to the public one.

## 6. Energy and carbon

For each job, log accelerator type, hours and region. Report the estimated energy (kWh) and CO2 using published power figures and the region's grid intensity. Report it per phase and per 1,000 labelled items. Fast modes also save energy at inference, and SwitchBench can report that next to latency.

## 7. Fallback if time runs short

The minimum paper that still makes a strong Datasets and Benchmarks submission:
- the cleaned, audited v4 corpus;
- ladder labels on 0.6B-8B;
- SwitchBench with all the baseline policies;
- the existing v3 trained models scored on it.

Retraining on the v4 corpus then becomes "ongoing work" for the camera-ready (15 Apr 2027).

## 8. Decisions (user, 2026-12-03)

1. Budget: up to $500 on GCP (spot, vLLM), up to $40 on Gemini.
2. Timeline:
   - 3-10 Dec: data creation (Phases 0-3), done to a high standard;
   - then retraining;
   - more RL experiments up to 20 Dec;
   - a working abstract that states the frontier claim, then the full paper.
3. No African-language subset. Focus on fundamental reasoning: choose benchmark data that clearly separates the three needs:
   - questions a jev-style one-step decision settles;
   - questions an instant direct answer settles;
   - questions that need cot.
4. Still open: whether to add Qwen3-14B for labels and evaluation only.
