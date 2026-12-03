# Context for agents working in this folder

Project: **Knowing When to Think Fast or Slow** (kwtfs). We train a language model to choose, per question, how much to think:
- `jev`: a one-step decision read from the option-letter logits, with no text generated;
- `direct`: a short answer;
- `cot`: brief reasoning.

The model writes a mode tag first (`<genre:g><mode:jev|direct|cot>`), and the runtime executes that mode natively. Training is SFT followed by Tunix GRPO with LoRA on GCP spot TPUs.

Last updated 2026-12-03. Verify any claim here against git and GCS before acting on it.

## Three repositories, one folder

| path | GitHub repo | branch | what it holds |
|---|---|---|---|
| `.` (this repo) | `TinevimboMusingadi/knowing-when-to-think-fast-slow` | `kwt-text-modes` | v1 and v2 research code (`kwt/`, `scripts/`, `docs/`), Qwen3-4B |
| `publish/kwtfs-public` | `TinevimboMusingadi/kwtfs-public` | `v3` (open PR into `main`) | clean public code (`kwtfs/`), the v3 8B pipeline, orchestrator, result JSONs in `runs/` |
| `publish/kwtfs-blog` | `TinevimboMusingadi/kwtfs-blog` | `main` (GitHub Pages) | the blog posts and the white paper |

`publish/` is gitignored here. Each subfolder is its own git repo, so commit and push in each one separately.

## Where things stand

- **v1/v2 (Qwen3-4B) are done and published.**
  - Post: https://tinevimbomusingadi.github.io/kwtfs-blog/ (built from `src/post.html`). It opens with an abstract the user wrote, which was fact-checked.
  - Record: `docs/2026-10-12-v2-record-and-future-steps.md`, `docs/blog-v2.md`, `docs/paper-v2-draft.md`.
  - Result: with the regret reward, 88.6% ± 0.3 over 5 seeds, against 85.7% ± 3.2 for outcome-only RL (p = .008).
- **v3 (Qwen3-8B) is done and published.**
  - Post: https://tinevimbomusingadi.github.io/kwtfs-blog/v3/ (built from `src/v3.html`).
  - Paper: https://tinevimbomusingadi.github.io/kwtfs-blog/paper/knowing-when-to-think-8b.pdf (source in `paper/`).
  - Final numbers are in `publish/kwtfs-public/runs/v3_results.json`. Three seeds per arm, E3b (regret reward) against E2 (outcome-only), as paired differences:

    | split | E3b | E2 | difference [95% CI] |
    |---|---|---|---|
    | test | .904 | .860 | +4.4 [3.1, 5.8] |
    | OOD | .751 | .656 | +9.6 [6.9, 12.5] |
    | hard OOD | .924 | .584 | +34.0 [28.8, 39.1] |

    The exact permutation p is .05 on every split, the floor for 3 vs 3 seeds. E7 (on-policy labels) has 1 seed only. The fast path makes auto mode 40% faster than always-reasoning (0.70 s vs 1.16 s on one v6e chip).
  - Spend was about $62 of the $170 cap. No kwtfs VMs are running. (`dossier-studio-vm` and `mode-switch-l4-gpu` belong to other projects; leave them alone.)

## Known bug: checkpoint resume (important)

Tunix restores a checkpoint inside `PeftTrainer.__init__`, which `create_rl_engine` calls. The old `grpo.py` then loaded `--init-lora`, overwriting the restored weights. So any RL run resumed after a spot preemption silently restarted from the SFT weights.

- **Fixed** in kwtfs-public `kwtfs/train/grpo.py` (commit f3c7d47): it skips `--init-lora` when `engine.actor_trainer._train_steps > 0`.
- **Not fixed** in this repo's `kwt/grpo.py`. Port the same change before running any v2 RL here.
- **v3:** the affected seeds (e3b s1 and s2) were re-run clean as `s1r` and `s2r`. The broken evals are kept in `publish/kwtfs-public/runs/v3-eval-8b-b-broken/` (do not use).
- **v2:** the published seeds rl-e2-s2, rl-e2-s3 and rl-e3b-s3 resumed at step 75 and were under-trained. The first post carries an update note, and the v3 post says "a correction for that post is in progress".

## Waiting on the user (do not start without an explicit OK)

1. **v2 correction ("yes v2").** Port the fix to `kwt/grpo.py`, re-run the 3 affected v2 seeds (about $5 of spot TPU time), regenerate the v2 seed numbers, and update the first post and its note.
2. **Merging the kwtfs-public PR** from `v3` into `main`. This is the user's call.
3. **Hugging Face release of the LoRA adapters.** The user runs `hf auth login` themselves; never handle tokens.
4. **Two uncommitted changes in kwtfs-blog that the agent did not make:**
   - `tools/render.py` drops the footer's "maker" line;
   - `drafts/v3-scaling-8b.md` is the early markdown draft of the v3 post (it is stale and still has `[pending]` marks).
   Ask the user before committing either one.

## Rules the user has set

- **Never mention S-CoT** anywhere.
- **No posting to Medium or social media.** Pushing to the blog or public repos needs the user's OK each time.
- **Cost safety.** Hard cap of $170 total on GCP credits. Every TPU VM must self-delete; nothing may sit idle and bill; stop as soon as training ends or errors; save logs and weights to GCS. After killing a loop, check with `ps` and list the TPU VMs in every zone, because killed supervisors have left retry loops alive before.
- **Credentials.** Never type credentials or tokens. Keep the user's email private.
- **Writing style.** The user dislikes bold and highlighting in the prose of the posts. Keep the posts' text plain and numbers generated, never typed.

## How to rebuild things

- **Blog numbers and figures.** In `publish/kwtfs-blog`:
  - v2: `python tools/build_data.py`, then render.
  - v3: `python tools/build_v3.py --src ../kwtfs-public`, then `python tools/render_v3.py`.
  - Placeholders look like `{{n:path|fmt}}` (filled from `data/**/numbers.json`) and `{{cite:key}}` (filled from `tools/refs.json`).
  - On Windows, set `PYTHONUTF8=1`.
  - While the `render.py` change above is uncommitted, render with `git stash push tools/render.py -q && python tools/render.py; git stash pop -q`.
- **Paper.** `python paper/build.py` (needs pdflatex). It writes `numbers.tex` (macros `\N...`, letters only) and `refs.tex`, then compiles.
- **v3 tables.** In kwtfs-public:
  ```
  python scripts/v3_results.py --runs runs/v3-eval-8b-a runs/v3-eval-8b-b runs/v3-eval-8b-c --items data/kwtfs/labelled_8b.jsonl --out runs/v3_results.json
  ```
- **TPU jobs.**
  - Use `publish/kwtfs-public/scripts/orchestrator_vm.sh`: a self-deleting e2-small with a watchdog for budget, idle time, failures and deadline, driving `orchestrate.sh` over a `runs/queue_*.txt`.
  - `spend.py` needs `KWTFS_BUCKET` set, and it undercounts.
  - Hardware: on-demand v6e is not permitted on this project, so use spot only. Use v6e-4 with `--mesh 4x1` for 8B RL, and v5e-4 or v6e-1 for eval and SFT.
