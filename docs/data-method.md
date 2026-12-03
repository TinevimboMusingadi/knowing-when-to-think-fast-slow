# How the data was made: the kwtfs data method, end to end

Written 2026-12-03 from the code and saved outputs. Links point at the exact lines.

- Relative links (`../kwt/...`) point into this repo, which holds the v1/v2 code.
- Links to `kwtfs-public` point at its `v3` branch on GitHub. The v2 data code was copied there almost line for line, so the same logic sits under `kwtfs/` instead of `kwt/`.
- Paths written as `data/...` or `runs/...` with no link are saved outputs. They are gitignored and live in the local checkout and on GCS, not on GitHub.

## The whole pipeline in one list

1. Download the train splits of six public datasets, and generate three kinds of synthetic questions.
2. Turn every row into one common format (an "item").
3. Clean the pool:
   - schema check;
   - sample to quotas;
   - remove near-duplicates;
   - split into sft / rl / val / test / ood.
4. Audit the gold answers with the model's own thinking, and fix or drop the bad ones. Drop prompts that are too long.
5. Profile: run the base model on every item in every mode (jev, direct, cot) and record accuracy and tokens.
6. Label each item with the mode that has the best utility, U = p − λ·tokens. Check the label-quality gates.
7. Probe: train a small classifier on the model's hidden state to predict each mode's utility. Cross-fit it, so no RL item is scored by a probe that saw that item.
8. Build the SFT file (self-generated reasoning traces) and the RL file (prompts plus utilities for the regret reward).
9. Train: SFT, then GRPO. There are three RL arms:
   - E2: outcome-only reward;
   - E3b: adds the regret reward;
   - E7: regret reward with labels re-measured on the SFT model.
10. Evaluate once on the sealed test, OOD and hard-OOD sets, under auto and forced modes. Compare E3b with E2 by a paired bootstrap over questions and a permutation test over seeds.

```
public datasets + generators
        |  sources.py  (one schema)
        v
  pool --> schema check --> quotas --> dedup --> splits --> gold audit --> drop long prompts
        |                                              (12,998 items; +350 hard OOD in v3)
        v
  profile base model in every mode (K=4 samples for direct/cot; one jev forward pass)
        v
  labels: argmax_m  p_m - 0.0005 * tokens_m      + gates (stability, headroom)
        v
  hidden-state probe --> cross-fitted utilities on RL items
        v
  SFT file + RL file (prompts <= 448 tokens) --> SFT --> GRPO (E2 / E3b / E7)
        v
  sealed test / OOD / hard OOD, auto + forced modes --> bootstrap + permutation test
```

## 1. Where the questions come from

### Public datasets

Only the train splits were used, because Qwen3 has probably seen the public test splits. Our own test set was cut out of this pool later ([SOURCES.md:3](data-v2/SOURCES.md)).

| source | what it is | licence | genre | loader |
|---|---|---|---|---|
| bev-decision (`avbiswas/bev-decision`) | choice, yes/no and score questions over 18 domains | unknown, mixed upstream sources | decision | [sources.py:47](../kwt/data/sources.py#L47) |
| GSM8K (`openai/gsm8k`) | grade-school word problems, open answer | MIT | wordproblem | [sources.py:88](../kwt/data/sources.py#L88) |
| AQuA-RAT (`deepmind/aqua_rat`) | algebra word problems, 5 options | Apache-2.0 | wordproblem | [sources.py:103](../kwt/data/sources.py#L103) |
| ARC Easy + Challenge (`allenai/ai2_arc`) | science multiple choice | CC-BY-SA-4.0 | knowledge | [sources.py:146](../kwt/data/sources.py#L146) |
| OpenBookQA (`allenai/openbookqa`) | science multiple choice | unknown | knowledge | [sources.py:154](../kwt/data/sources.py#L154) |
| CommonsenseQA (`tau/commonsense_qa`) | common-sense multiple choice | MIT | knowledge | [sources.py:160](../kwt/data/sources.py#L160) |

The public repo ships IDs and scripts, not text, for three sources: the two with unknown licences, and ARC, whose page asks that it not be redistributed outside AI2 ([SOURCES.md:7-12](data-v2/SOURCES.md)). MathQA was dropped because its loader downloads from an outside URL ([SOURCES.md:15](data-v2/SOURCES.md)).

Small details that matter:
- bev:
  - one question is picked per state, deterministically ([sources.py:55](../kwt/data/sources.py#L55));
  - states longer than 1,200 characters are skipped ([sources.py:25](../kwt/data/sources.py#L25), [sources.py:52](../kwt/data/sources.py#L52));
  - yes/no, choice and score questions all become lettered options.
- `build` loads bev with no per-domain limit ([build.py:54](../kwt/data/build.py#L54)). The `limit_per_domain=300` in `sources.LOADERS` only applies to the standalone `sources` command ([sources.py:278](../kwt/data/sources.py#L278)).
- GSM8K: the gold answer is the number after `####`, and the number of steps is counted from the `<<...>>` calculator notes ([sources.py:92-93](../kwt/data/sources.py#L92)).
- Options are shuffled with a fixed seed per item, so the right answer is spread evenly over A, B, C... ([sources.py:32-37](../kwt/data/sources.py#L32)).
  - Score scales (0 to 5) keep their natural order.
  - Lists with duplicate options are left unshuffled ([sources.py:116](../kwt/data/sources.py#L116), [sources.py:140](../kwt/data/sources.py#L140)); the schema check then rejects them.

### Procedural generators (our own, exact answers)

`procedural()` makes three genres with a difficulty knob inside each ([sources.py:190-274](../kwt/data/sources.py#L190)):

| genre | example | difficulty knob |
|---|---|---|
| compare | "Are 5975 units more than 5974 units?" | digits (2-6) and gap (tiny, small, large) |
| arith | "A shop has 812 pens. It sells 9 a day for 4 days..." | digits (1-5) and steps (1-4); options shown for half |
| rubric | "Using score = min(5, max(0, (items - 4012) // 3)), score 4020 items." | rule nesting depth (1-3) |

The answers are computed, so they are right by construction. Two balance bugs were found and fixed:

- yes/no gold was skewed toward yes;
- rubric scores piled up at 0 and 5.

Now yes/no alternates and the target score is drawn first ([sources.py:204](../kwt/data/sources.py#L204), [sources.py:245-247](../kwt/data/sources.py#L245); [DATASHEET.md:49](data-v2/DATASHEET.md)). Wrong options for arithmetic are near misses (off by 1, 10, 100...), the kind a quick guess makes ([sources.py:172-180](../kwt/data/sources.py#L172)).

### One schema for everything

Every row from every source becomes the same `Item`, with these fields ([schema.py:19-32](../kwt/data/schema.py#L19)):

- id, source, licence, genre, domain;
- question, options, gold, answer type;
- difficulty features, split and meta.

Each item also gets a provenance hash ([schema.py:34-37](../kwt/data/schema.py#L34)). When options are shown, gold is the option text, not a letter.

If `options` is non-empty, jev is possible for that item. If it is empty (GSM8K, and half of arith), only direct and cot are.

## 2. Cleaning and splits

The order is: load, schema check, sample to quotas, dedup, split ([build.py:53-112](../kwt/data/build.py#L53)). Then the gold audit and the long-prompt drop are applied to the built file.

| step | what it does | where | effect |
|---|---|---|---|
| Schema check | gold must appear exactly once among the options; no empty or duplicate options; at most 6 options (A-F are single tokens); numeric gold must parse | [schema.py:50-79](../kwt/data/schema.py#L50), applied at [build.py:57](../kwt/data/build.py#L57) | AQuA lost 2.3%, CommonsenseQA 1.7%, ARC 4 rows, OpenBookQA 3 ([DATASHEET.md:47](data-v2/DATASHEET.md)) |
| Quotas | sample per source, spread over domains so small domains survive | [build.py:21-25](../kwt/data/build.py#L21), [build.py:36-50](../kwt/data/build.py#L36) | about 13k items |
| Near-duplicates | MinHash on word 5-grams; drop if Jaccard ≥ 0.8 and same gold. Run before splitting, so no copy can sit in both train and test | [dedup.py:17-19](../kwt/data/dedup.py#L17), [dedup.py:47-79](../kwt/data/dedup.py#L47), called at [build.py:69](../kwt/data/build.py#L69) | 64 dropped: 47 arith, 7 bev, 5 AQuA, 3 OBQA, 2 compare (`data/kwt-v2/build_report.json`) |
| Long prompts | drop items whose longest profiling prompt (cot or think) is over 512 tokens, measured with the Qwen3-1.7B tokenizer | [build.py:156-182](../kwt/data/build.py#L156) | 74 bev items (44 sft, 27 rl, 2 test, 1 val) |
| Gold audit | fix or drop wrong golds (section 3) | [build.py:185-223](../kwt/data/build.py#L185) | 2 fixed, 4 dropped |

Two details of the dedup call:

- Dedup keeps the first copy it sees. The OOD items are passed in first (`ood + picked`, [build.py:69](../kwt/data/build.py#L69)), so when an in-distribution item duplicates an OOD item, the in-distribution one is dropped.
- Text that is identical but has a different gold is kept on purpose, for procedural variants ([dedup.py:1-7](../kwt/data/dedup.py#L1)).

### Splits

- OOD is held out by construction:
  - the whole bev domain "Game-state decisions" (300 items, [build.py:20](../kwt/data/build.py#L20), [build.py:62-64](../kwt/data/build.py#L62)). These are the first 300 items of that domain in load order, not a random 300.
  - 6-digit arithmetic (160 items, [build.py:115-141](../kwt/data/build.py#L115)), while training only sees 1-5 digits.
- Test and val take 134 and 50 items per genre, picked round-robin over difficulty strata inside each genre ([build.py:26](../kwt/data/build.py#L26), [build.py:75-93](../kwt/data/build.py#L75)).
  - A stratum is (genre, domain, digits, steps, gap, depth, qtype) ([build.py:30-33](../kwt/data/build.py#L30)).
  - AQuA has no difficulty feature, so it forms a single stratum and contributes only 14 of the 134 test word problems ([DATASHEET.md:39](data-v2/DATASHEET.md)).
- The rest is split 5/8 SFT and 3/8 RL, with no overlap ([build.py:27](../kwt/data/build.py#L27), [build.py:94-98](../kwt/data/build.py#L94)).
- The seed is 0 ([build.py:53](../kwt/data/build.py#L53)).

| split | planned | final (after long-prompt drop and audit) |
|---|---|---|
| sft | 7,195 | 7,151 |
| rl | 4,317 | 4,289 |
| val | 300 | 299 |
| test | 804 | 799 |
| ood | 460 | 460 |
| total | 13,076 | 12,998 |
| ood_hard (v3 only) | | 350 |

The RL runs used 4,173 of the 4,289 rl items: the rows whose prompt fits in 448 tokens.

- Both GRPO configs set `max_prompt_length: 448`, because the 4B training step ran out of memory at 768 ([grpo_4b.yaml:83](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/configs/grpo_4b.yaml#L83), [grpo_8b.yaml:86](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/configs/grpo_8b.yaml#L86)).
- v3 reused the same 4,173 ids, so the 4B and 8B models trained on identical prompts ([v3_cpu_stage.sh:11-13](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_cpu_stage.sh#L11), [v3_cpu_stage.sh:24-30](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_cpu_stage.sh#L24)).
- The filter that cut the file to 448 tokens is not in either repo. Its tokenizer and exact prompt rendering are not recorded (see open gaps).

### Hard OOD (v3)

A new split, made fresh for v3 so v2's splits stayed identical ([kwtfs-public build.py:144-203](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/data/build.py#L144)). It has three parts:

- 7-8 digit multi-step arithmetic (150);
- depth-4 scoring rules with two stacked thresholds (100);
- 8-9 digit comparisons that differ by only 1-3 (100).

None of it appears in any v2 split. A test checks the 350 items, the split name and the minimum of 7 digits ([test_v3.py:114-125](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/tests/test_v3.py#L114)). The paper says it "was built after training and seen by no model".

## 3. The gold audit

Before trusting the answer keys, Qwen3-4B answered 2,161 items with its native thinking on: a 768-token budget, then a forced answer ([profile.py:6-11](../kwt/data/profile.py#L6)). That covered every val, test and OOD item, plus the first 100 training items from each human-labelled source ([profile.py:119-127](../kwt/data/profile.py#L119)).

Items where the model confidently disagreed with gold went into a review queue: 276 items ([labels.py:161-174](../kwt/data/labels.py#L161)). "Confidently" means confidence ≥ 0.9, or any open-ended disagreement. Then:
- procedural items are right by construction, so those flags were model mistakes;
- bev labels that record an outcome (click-through, wine rating, purchases...) can't be settled from the text, so they stand;
- every flagged non-bev item (87) was re-solved by hand.

Result ([audit_decisions.json](data-v2/audit_decisions.json)):

- 2 golds fixed:
  - an AQuA ore question: 263.66 → 266.67;
  - a GSM8K highlighter question: 115 → 95.
- 4 items dropped:
  - an AQuA item with no correct option;
  - an ARC item with a wrong key;
  - two ambiguous CommonsenseQA items.

The old gold is kept in `meta.gold_before_audit`. Stored profile answers for the fixed items were re-graded so the labels match ([build.py:203-216](../kwt/data/build.py#L203)).

Estimated error rates were low, about 0-1.7% wrong. CommonsenseQA was the exception, at about 10% ambiguous ([DATASHEET.md:75-81](data-v2/DATASHEET.md)). The audit was model-assisted: the reviewer field reads "Claude (model-assisted audit, 2026-10-11); human spot-check pending" ([audit_decisions.json:2](data-v2/audit_decisions.json)).

## 4. Self-labelling: the capability profile

The key idea: we do not decide the "right" mode for a question. It is measured on the model itself, before any training.

### What gets measured

For every item, the base model is run in every mode it can use ([profile.py:6-9](../kwt/data/profile.py#L6), [profile.py:78-79](../kwt/data/profile.py#L78)):

| mode | how it is run | samples | tokens counted |
|---|---|---|---|
| jev | one forward step; softmax over the option letters only; correct if the top letter is gold | 1 forward pass (no sampling) | 1 |
| direct | "give only the final answer", 32-token cap | K = 4 at temperature 0.7 | real generated tokens |
| cot | "think step by step in a few short lines", 256-token cap | K = 4 at temperature 0.7 | real generated tokens |

Code:

- prompts: [profile.py:55-75](../kwt/data/profile.py#L55);
- caps: [profile.py:32](../kwt/data/profile.py#L32);
- jev read-out: [profile.py:151-179](../kwt/data/profile.py#L151) and [profile.py:217-227](../kwt/data/profile.py#L217);
- sampled modes: [profile.py:199-215](../kwt/data/profile.py#L199).

The jev record also stores the full letter distribution and `p_gold`. Its `correct` field, though, which feeds the label, is the single value "top letter == gold" ([profile.py:225-226](../kwt/data/profile.py#L225)).

The profiling prompts use a plain system prompt ("You are a careful assistant.") with thinking off, not the mode-tag format the trained model sees. The example answer letter in the prompt rotates per item, so it can't pull answers toward one letter ([profile.py:62](../kwt/data/profile.py#L62)).

Grading is exact, with no partial credit ([profile.py:98-116](../kwt/data/profile.py#L98)):

- a leading letter names its option;
- otherwise the text must match the gold after lowercasing and collapsing whitespace;
- numbers compare by the last number in the answer.

Profiling runs the splits in the order val, test, ood, ood_hard, audit, rl, sft. Results are appended to a GCS-mirrored file, so a preempted spot VM resumes where it stopped ([kwtfs-public profile.py:40](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/data/profile.py#L40), [kwtfs-public profile.py:308-316](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/data/profile.py#L308)).

The 4B profile (v2) and the 8B profile (v3) both covered all 12,998 items. The 8B profile also covered the 350 hard-OOD items, 13,348 in total (`data/kwtfs/labels_8b.json`, n = 13,348).

### Turning it into a label

For each item and mode m ([labels.py:42-54](../kwt/data/labels.py#L42)):

- p_m = share of the K samples that were correct (for jev, 1 or 0);
- t_m = mean generated tokens (a count of tokens, not time);
- U_m = p_m − λ·t_m, with λ = 0.0005 ([labels.py:27](../kwt/data/labels.py#L27)).

λ = 0.0005 means 100 reasoning tokens cost 5 accuracy points. The label is the mode with the highest U ([labels.py:57-64](../kwt/data/labels.py#L57)). The full p, t and U are stored, so λ can be changed later without re-running the model.

Ties are handled in three places:

- Exact ties go to the cheaper mode. The label sorts with Python's stable sort ([labels.py:58](../kwt/data/labels.py#L58)), and modes are entered in the order jev, direct, cot ([labels.py:29](../kwt/data/labels.py#L29), [labels.py:44](../kwt/data/labels.py#L44)). So jev beats direct, and direct beats cot.
- Near ties: if the top two utilities are within 0.05, the item is marked ambiguous ([labels.py:28](../kwt/data/labels.py#L28), [labels.py:60-61](../kwt/data/labels.py#L60)). It keeps its label but is left out of routing-accuracy scores. 63% of items were ambiguous at 4B, mostly jev-vs-direct ties on easy option items.
- For SFT routing examples, the target is the cheapest mode within 0.05 of the best. If that mode has no usable completion (for example no faithful CoT trace), the item gets no routing example rather than a worse one ([kwtfs-public sft_data.py:63-72](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/data/sft_data.py#L63)).

A small example:

- cot gets 4/4 right at 90 tokens: U = 1 − 0.045 = 0.955.
- jev gets it right at 1 token: U = 1 − 0.0005 ≈ 0.9995, so jev wins.
- If jev is wrong, U ≈ 0, and cot wins.

### The quality gates

The gates are printed by `labels.py --report`, not enforced ([labels.py:117-157](../kwt/data/labels.py#L117)):

- Stability: split each item's 4 samples into even and odd halves, label from each half, and check that the two labels agree. Target ≥ 85% of non-ambiguous items ([labels.py:129-137](../kwt/data/labels.py#L129)).
- Cross-fitted headroom: a perfect per-item router looks better than it is if it picks and scores on the same noisy samples (the winner's curse). So the cross-fitted oracle picks the mode on two samples and scores it on the other two ([labels.py:117-126](../kwt/data/labels.py#L117)). Headroom is that oracle's utility minus the best "one mode per genre" lookup. Target ≥ 0.05.
- Within-genre variance: at least two modes with 15% share in each genre. The easy, jev-dominated genres (decision, knowledge, compare) fail this, which is expected: for them the genre alone mostly decides.

| gate | 4B (v2) | 8B (v3) |
|---|---|---|
| stability | 89.1% | 88.9% |
| headroom (cross-fitted) | 0.064 | 0.058 |
| ambiguous items | 63% | 64% |

Sources: [DATASHEET.md:146-150](data-v2/DATASHEET.md) and `data/kwtfs/labels_8b.json`.

## 5. The hidden-state probe and the regret reward

### The probe

The probe is one logistic regression per mode on the model's last hidden state at the end of the auto prompt, before any token is written ([mode_value.py:37-57](../kwt/mode_value.py#L37), [mode_value.py:83-114](../kwt/mode_value.py#L83)). It is trained on SFT + RL items and checked on val ([mode_value.py:193-197](../kwt/mode_value.py#L193)).

- Each item's K outcomes enter as weighted 0/1 rows, so the probe learns p_m as a probability.
- The L2 strength is chosen by 3-fold cross-validation on log loss.
- A ridge model on log-tokens predicts t_m.
- Together these give a predicted U_m for each mode.
- The fitted scaler and probes are saved as `mode_value.pkl`. The hidden states come from `prep.py` and are saved as `hidden.npz` ([prep.py](../kwt/data/prep.py)).

| probe on val | jev AUROC | direct AUROC | cot AUROC |
|---|---|---|---|
| 4B | 0.90 | 0.94 | 0.91 |
| 8B | 0.90 | 0.92 | 0.91 |

So the model's own state already "knows" fairly well which modes will work. As a router on its own, though, the 4B probe only tied the per-genre lookup on val (0.818 vs 0.819, against an oracle of 0.870). When modes are close, small errors flip the pick, so the probe is used as a shaping signal, not a decision rule.

Sources: [DATASHEET.md:157-163](data-v2/DATASHEET.md) and `runs/mode_value_8b/report.json` (kwtfs-public).

### Cross-fitting

If the probe were trained on an RL item and then used to score that same item, the item's own labels would leak into its reward.

- In v3, `annotate` splits the training items into 5 folds (seed 0). Each RL item gets utilities from a probe trained on the other 4 folds ([kwtfs-public mode_value.py:160-181](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/mode_value.py#L160)). These go into the RL file's `utilities` column ([v3_cpu_stage.sh:31-32](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_cpu_stage.sh#L31)).
- In v2 the same idea was done more simply: RL utilities came from a probe trained on the SFT split only ([DATASHEET.md:163](data-v2/DATASHEET.md), [paper-v2-draft.md:64](paper-v2-draft.md)). That probe agreed with the measured best mode on 78% of non-ambiguous RL items. The script that wrote those v2 utilities is not in any repo (see open gaps).

### The regret reward

During RL, when the prompt says "auto", the reward adds −β·(U_best − U_chosen) for the mode the model picked ([rewards_v2.py:101-122](../kwt/rewards_v2.py#L101); v3 [rewards.py:109](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/rewards.py#L109)).

- Picking a mode as good as the best costs nothing, so near-ties are never punished.
- β starts at 0.5 and fades to 0 over the first 60% of training, after which only real outcomes decide ([rewards_v2.py:30-35](../kwt/rewards_v2.py#L30)).
- 30% of RL prompts force a mode instead of auto, so the model keeps obeying forced modes ([tasks_v2.py:21](../kwt/tasks_v2.py#L21), [tasks_v2.py:29-34](../kwt/tasks_v2.py#L29)).

| arm | reward | utilities used |
|---|---|---|
| E2 | outcome only (regret, faithful, genre off) | none |
| E3b | outcome + regret | probe utilities (`utilities` column) |
| E7 | outcome + regret | `label_onpolicy`: measured on the SFT model |

The run flags are in `runs/queue_v3*.txt` (kwtfs-public, gitignored).

## 6. Relabelling at 8B (v3)

Qwen3-8B was profiled on the same 12,998 questions, with the same prompts, caps, K = 4 and grading, plus the 350 hard-OOD items. The CPU steps that follow are one script ([v3_cpu_stage.sh:20-35](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_cpu_stage.sh#L20)):

1. Write the gates (`labels_8b.json`) and the labels (`labelled_8b.jsonl`).
2. Fit the 8B probe.
3. Keep the rows whose ids are in the 4,173-row RL file.
4. Add cross-fitted probe utilities.
5. Build the 8B SFT file.

Because the questions are identical, the 4B and 8B labels can be compared item by item ([kwtfs-blog build_v3.py:67-86](https://github.com/TinevimboMusingadi/kwtfs-blog/blob/main/tools/build_v3.py#L67), output in `kwtfs-blog/data/v3/numbers.json`):

- 21.0% of the 12,998 questions change their best mode between 4B and 8B.
- 800 move from cot to jev, and 616 move the other way.
- Accuracy rises in every mode, more in the fast ones:

  | mode | 4B | 8B |
  |---|---|---|
  | jev | 0.656 | 0.684 |
  | direct | 0.549 | 0.583 |
  | cot | 0.805 | 0.817 |

- The 8B model labels 99.7% of comparisons jev (94% at 4B).

One caveat: the 21% counts every change of the argmax, including ambiguous items whose top two modes are within 0.05. With 63-64% of items ambiguous, part of the 21% is near-tie flips rather than clear changes. The two kinds have not been counted separately.

### E7: on-policy labels

The base-model labels can drift once SFT changes the model.

1. For E7, the profiler was re-run with the 8B SFT LoRA loaded ([kwtfs-public profile.py:300](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/data/profile.py#L300), [grpo.py:206-218](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/train/grpo.py#L206)). It ran on the 4,588 rl + val items (`runs/v3-reprof-8b/profile.jsonl`).
2. The new labels were merged into the 4,173-row RL file as `label_onpolicy` ([kwtfs-public labels.py:189-200](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/data/labels.py#L189)). The result is `data/kwtfs/v3rl_e7/rl.jsonl`.
3. E7 trained with `--utilities label_onpolicy` ([tasks.py:42-60](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/tasks.py#L42)). A row without an on-policy label gets no regret term rather than falling back to the base label ([test_v3.py:60-66](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/tests/test_v3.py#L60)).

On those 4,173 rows, the base and SFT labels agree on 86.2%, so 13.8% change (`kwtfs-blog/data/v3/numbers.json`). Accuracy rises in every mode after SFT:

| mode | base 8B | SFT 8B |
|---|---|---|
| jev | 0.690 | 0.730 |
| direct | 0.581 | 0.594 |
| cot | 0.815 | 0.829 |

E7 has one seed only.

Note: the re-profile uses the plain profiling prompts, not the mode-tag prompt. "On-policy" therefore means the SFT weights measured in each mode, not the SFT policy's own tagged behaviour.

## 7. Evaluation

### Keeping the test sets apart

- Dedup runs before splitting, so no near-copy crosses a split.
- OOD and hard OOD are whole kinds of question that training never sees: a bev domain, 6-digit and then 7-9 digit numbers, and depth-4 rules.
- The test set (799) and OOD (460) were opened once for the final results ([paper-v2-draft.md:3](paper-v2-draft.md)). Development used val.
- "Sealed" is a working rule, not something the code enforces. There is no hash or access check on the test file.
- One caveat: test items were in the gold audit and were profiled for labels. That checks their answer keys and records how the base model does, but no test item is used for SFT, RL or probe training.

### How a model is scored

Each model is run under four controls: auto (the model picks the mode) and forced jev, direct and cot ([kwtfs-public evaluate.py:1-16](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/eval/evaluate.py#L1); v2 [evaluate_v2.py:1-11](../kwt/evaluate_v2.py#L1)).

1. The model writes its genre and mode tags greedily, in up to 16 tokens.
2. The runtime then runs that mode for real:
   - jev is one forward step;
   - direct gets 48 tokens;
   - cot gets 256 tokens, and a `<mode:jev>` hand-off inside cot becomes a jev step.
3. Every completion is saved, so it can be re-scored offline.

The cot cap matches profiling (256). The direct cap does not: 48 at evaluation against 32 in profiling, even though the docstring says the caps match.

Parsing is strict ([kwtfs-public format.py:86-105](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/format.py#L86)):

- The completion must start with a mode tag.
- A jev answer is one in-range letter.
- Otherwise there must be exactly one `<answer>` at the end.
- A direct answer over 120 characters is invalid, so reasoning can't hide in direct.
- Under a forced control, the first mode must be the forced one, or the answer counts as disobeyed.

Correctness compares numbers as numbers and text case-insensitively, and a bare letter names its option ([format.py:115-138](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/format.py#L115)). Tokens are the tag tokens plus the generated ones; jev counts as tag + 1.

Reported per split and per genre ([evaluate.py:131-174](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/eval/evaluate.py#L131)):

- accuracy, tokens, utility;
- mode mix, obedience and faithfulness;
- regret against the stored label;
- routing accuracy on non-ambiguous items.

### Latency

`evaluate.py --latency 160` times 160 test items (every k-th test row) one at a time (batch 1), under auto and forced cot ([evaluate.py:177-204](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/eval/evaluate.py#L177)).

- An untimed warm-up pass first compiles every shape.
- Each item is timed with `time.perf_counter` around one full run.
- Mean, median, p90 and per-mode means are reported.

`--fast` also times the single-cache fast path ([fastpath.py:153-178](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/eval/fastpath.py#L153)): one prefill, then every mode continues in the same KV cache. It also checks that the fast path agrees with the batched runner. For E3b seed 0 it gave the same mode on 100% of items and the same answer letter on 99.4%.

The hardware (one v6e chip) is stated in the write-ups, not recorded by the latency code.

### Statistics

In [v3_results.py](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_results.py):
- Every completion is re-scored from the saved files. The split name must match exactly, so "ood" doesn't pick up "ood_hard" ([v3_results.py:31-51](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_results.py#L31)).
- Seeds are GRPO rollout seeds. The models are named `<arm>_s<seed>`; the re-run E3b seeds are `s1r` and `s2r`. The seed SD is the sample SD ([v3_results.py:100-107](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_results.py#L100)).
- Paired bootstrap over questions ([v3_results.py:114-119](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_results.py#L114), [report.py:49-55](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/kwtfs/eval/report.py#L49)):
  1. Keep the questions present in every E3b and E2 model.
  2. Average each question's correctness over a group's seeds.
  3. Take E3b minus E2 per question.
  4. Resample questions 4,000 times (seed 0) and read off the 2.5% and 97.5% points.
- Exact permutation test over seeds ([v3_results.py:68-77](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/scripts/v3_results.py#L68)): put the 6 seed accuracies together, try every way of splitting them into two groups of 3, and count how often the gap is as big as the real one. With 3 vs 3 there are only 20 splits, so the smallest possible p is 1/20 = .05.

v3 results (`runs/v3_results.json`), auto-mode accuracy, mean of 3 seeds:

| split | n | E3b | E2 | E3b − E2 [95% CI] | permutation p |
|---|---|---|---|---|---|
| test | 799 | .904 | .860 | +4.4 [3.1, 5.8] | .05 |
| OOD | 460 | .751 | .656 | +9.6 [6.9, 12.5] | .05 |
| hard OOD | 350 | .924 | .584 | +34.0 [28.8, 39.1] | .05 |

For v2 (4B, 5 seeds each), the same tests give:

- 88.6% ± 0.3 for E3b against 85.7% ± 3.2 for E2, p = .008 ([results-v2-seeds.md:17](results-v2-seeds.md), [paper-v2-draft.md:16](paper-v2-draft.md));
- the v2 bootstrap is [report_v2.py:48](../kwt/report_v2.py#L48);
- the script that computed the v2 permutation p is not in this repo, and only its output is recorded.

## Known limits

- Labels belong to one model, one set of prompts and one set of caps. They drift after SFT, which is why E7 exists.
- bev-decision mixes upstream sources with unknown licences, and some of it is itself model-made.
- Public train splits may overlap Qwen3's pretraining data. A contamination check (original vs option-shuffled accuracy) was planned but not done ([DATASHEET.md:181](data-v2/DATASHEET.md)).
- The human spot-check of the audit decisions is still pending.
- Three v2 seeds (rl-e2-s2, rl-e2-s3, rl-e3b-s3) were hit by the checkpoint-resume bug and under-trained. A correction is waiting on the user's OK (see `CLAUDE.md`).

## Open gaps and discrepancies

1. The utilities E3b trained on at 4B came from a one-off script.
   - The script is not in any repo, and v2 `mode_value.py` has no annotate step ([mode_value.py](../kwt/mode_value.py)).
   - The public `annotate` cross-fits over sft + rl in 5 folds, while v2 used a probe trained on the SFT split only. So re-running the public code is not the same procedure.
   - What can be rebuilt: the features, the probe and its settings, and the formula p̂ − 0.0005·t̂. Fitting `fit` on the SFT rows only and predicting the RL rows should come close.
   - What cannot be rebuilt exactly: the script's own details (rounding, the exact training rows after drops, the sklearn version and fold randomness).
   - The README points to the exact values as `rl_utility_{jev,direct,cot}` columns of a Hugging Face dataset `kwtfs-mode-labels` ([README.md:159-165](https://github.com/TinevimboMusingadi/kwtfs-public/blob/v3/README.md#L159)). That release is still waiting on the user.
   - The v3 (8B) E3b utilities come from `annotate`, so they can be rebuilt from the saved profile and `hidden.npz`.
2. No code performs the ≤448-token RL filter. Its tokenizer and prompt rendering are not recorded.
3. No code writes `items_v3.jsonl`. It is presumably `items.jsonl` (after the drop and audit) plus `items_ood_hard.jsonl`.
4. The paper and the v3 post say the jev accuracy in the label is "the exact gold-letter probability". The code uses argmax correctness, 1 or 0 ([profile.py:225-226](../kwt/data/profile.py#L225), [labels.py:49-53](../kwt/data/labels.py#L49)). The stored `p_gold` is not used for labels. One of the two should be changed to match.
5. The direct cap is 32 tokens in profiling and 48 at evaluation, although the evaluate docstring says the caps match.
6. The 21% (4B → 8B) and 13.8% (base → SFT) label changes include near-tie items. A split into clear and ambiguous changes has not been computed.
7. There is no contamination check against Qwen3 pretraining.
8. The test split is sealed by convention only.
9. It is not recorded whether the 8B profile also ran the thinking audit or used `--skip-audit`.
