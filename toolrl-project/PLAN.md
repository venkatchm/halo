# Halo competition build plan: "Small model, big tool use"

Qwen3-4B-Instruct-2507, post-trained with Halo to call tools as well as much larger models do.
Track `ft-hf`, plus partner tracks `modal`, `openrouter`, `lovable` (maybe `white-circle`).
Written 1 Dec 2026 (IST), against the Halo `competition` branch at commit `bfb90aa` (Halo 1.3.0).
**The user was accepted on 1 Dec.** Compared on the same day with the official [Participant Guide](https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d) (and its sub-pages: How to submit, Post-training, Credits, Compute, Best-use, FAQ, Modal, OpenRouter, Lovable, HuggingFace, WhiteCircle, Discord, Prizes, Teams). See §12 for what changed after that read.

---

## 0. Key dates (IST, converted from the README's CET/UTC)

| When (IST) | What |
|---|---|
| Tue 1 Dec | Competition opens. User accepted. CPU pipeline built (this folder) |
| **Tue 2 Dec, ~1:30 PM** | EOD 1 Dec PT: HuggingFace credits email, and the acceptance-email claim links for Lovable / OpenRouter / Firecrawl / White Circle / OpenAI, are supposed to have arrived |
| **Thu 3 Dec** | NVIDIA / Brev credits: guide says "waiting until Thursday" |
| **Tue 8 Dec, 04:30** | GitHub App starts copying public forks (00:00 CET). The **public fork must already exist**, with the App installed on both repos (the setup script creates the fork; don't skip it) |
| **Fri 11 Dec, 04:29** | Cutoff (10 Dec 23:59 CET / 22:59 UTC). Final code in the public fork, matching the latest private-repo push; HF model and datasets public; writeup live on a **HuggingFace Space or Lovable** (no sign-in); X post live. Push nothing after this, to GitHub or HuggingFace |
| 11–17 Dec | Judges rerun and score. They may email or ping on Discord with questions. Keep watching both |
| 18 Dec | Winners announced in Discord #announcements. Winners then have 14 days for ID and tax forms |

---

## 1. Architecture

```
public HF datasets ──► toolrl.build (CPU) ──► dedup ──► decontaminate vs BFCL ──► hash split
                                                                         │
                       ┌─────────────────────────────────────────────────┼───────────────────────┐
                       ▼                                                 ▼                       ▼
            sft_train / sft_val                              grpo_train / grpo_val        heldout_fresh
            (OpenAI msgs + tools)                         (prompt + tools + gold answer)   (own eval)
                       │                                                 │
   Stage 1: halo launch sft  (LoRA r64, 2 epochs, 1×H100)                │
                       │                                                 │
          halo run merge-peft-adapters ──► merged SFT ckpt ──────────────┤
                                                                         ▼
   Stage 2: online GRPO = vLLM server (GPU1) + trainer (GPU0) via scripts/online_toolcall.py,
            reward `source: tool_call` (toolrl.reward, registered through toolrl.halo_adapter)
                                                                         │
   Eval: vLLM serve {base, SFT, GRPO} ──► eval/bfcl_eval.py (fast, same checker as the reward)
                                     └──► official bfcl-eval (headline number), 3 seeds
   Demo: Lovable page ──► Modal vLLM web endpoints (base vs tuned) + score chart
```

Layout in the private fork (`<you>/halo-private`, branch `work`):
- `projects/toolrl/`: this folder minus `data/` and `.venv/` (code is Apache-2.0, separate from Halo)
- `scripts/training/grpo/online_toolcall.py`: a copy of `scripts/online_toolcall.py`, launched as method `grpo/online-toolcall`
- `competition/submission.yaml`, `competition/SUBMISSION.md`
- Datasets and checkpoints go on the HF Hub, never in git (the App skips files over 10 MB).

---

## 2. Halo facts this plan relies on (checked in the repo, not guessed)

- **SFT data**: `conversation_field` names a list of OpenAI messages. Assistant turns can carry `tool_calls`, and
  `tools_field` names a column of tool schemas passed to `apply_chat_template(tools=...)`. A call's `arguments`
  can be JSON text (`agent-docs/data/dataset-formats.md` §SFT and §Tool-call arguments).
- **Online GRPO data**: `prompt` (message list) + `answer` (stored as a string). `tools_field` is honoured on the
  online arm too: `process_for_rlvr` in `scripts/training/grpo/online.py` passes `template_column_kwargs(args)`,
  and `tools_field` is in `CommonScriptArguments`, which `OnlineGRPOScriptArguments` inherits. A prompt over
  `max_prompt_length` is dropped, not truncated.
- **Rewards on the online arm**: only `accuracy`, `format`, `judge`, `reward_model` and `whitecircle`
  (`RLVR_REWARD_SOURCES`, `halo/rewards/graders/verifiable.py`). There is **no YAML hook for a custom Python
  reward**. Graders are called as `grader(prompts=..., completions=..., **dataset_cols)` and return a score in
  [0,1] (or None) per completion (`TermRewardFunction`, `halo/rewards/trl_reward_functions.py`).
- **Our adapter**: `RLVR_GRADERS` and `RLVR_REWARD_SOURCES` are module-level dicts that `halo/configs/grpo_online.py`
  and `online.py` import by reference. `toolrl.halo_adapter.register()` adds a `ToolCallTerm` (`source: tool_call`,
  options `name`, `weight`, `exponent`, `mode: partial|exact`) to both dicts. The wrapper
  `scripts/online_toolcall.py` registers it on every torchrun rank, then runs the stock `main()`. This follows the
  documented wrapper pattern for custom environments (`agent-docs/.../environments/custom.md`, "Register it").
  Halo's own code is not edited. **Tested on CPU against the real Halo reward modules**: the YAML-shaped term
  parses, bad options are rejected, and `build_trl_reward_functions(...)` returns working functions
  (`tests/test_halo_adapter.py`).
- **Alternative, if the dict patch is ever rejected**: the environment arm (async GRPO). Subclass
  `EnvironmentBase`/`NativeToolUseEnvironment` with `_grade_episode` → `EpisodeGrade(score)`. It is heavier
  (Ray, a tool registry per environment, and `tools_field` is refused there), so it stays plan B.
- **The vLLM server must own its own GPU.** LoRA on the online arm is folded into the base weights on every sync,
  so start GRPO from a **merged** SFT checkpoint. Server flags are in `human-docs/huggingface-jobs.md`, image
  `halo:vllm-0.32.0-1.3.0`.
- **Manifest**: add no new keys. Fill `finetune.{checkpoint, recipe, command, dataset, dataset_code,
  generated_with, eval_command, eval_data, post}`, give `result` at least 3 repeats, and set
  `extra: {model: "Qwen/Qwen3-4B-Instruct-2507"}` (every value quoted). The final commit needs `final_review: true`
  and a public `writeup`. Pin `whitehalo==1.3.0` and stay on the competition branch; pre-releases are not supported.
- **How judges run a post-training eval** (Participant Guide, Post-training): they clone our submission
  (the private diff) and run `finetune.eval_command` on the base model and on our checkpoint, 3 seeds,
  same sampling. Numbers must match what we reported, within noise. Then they write **fresh items** of the
  same kind, check contamination against both the eval and the fresh items, review 100 random training rows,
  and run a **short fixed general set** (instruction following, general knowledge, math, and tool use): a
  clear drop costs points and a **large drop disqualifies**. Top 5 in the track are retrained from our
  recipe and seed. The sandbox has internet for **downloads only** (no uploads, except to partner services).
  Everything must work on the **public Halo image** (a patched image is OK only if the patch applies without
  a rebuild, with clear instructions). The 30-minute hard cap is for "everything except retraining and
  evaluating the model."
- **Open questions, now answered by the guide:**
  - *Can the eval script live in our branch?* **Yes.** They run our submission's `eval_command`, not a
    command that has to exist on the base Halo commit. (`run.command` in the manifest is the short
    measurement that *does* have to work on the base commit; for an `ft-*` entry, keep that to a tiny
    official-script smoke, or ask in #support if it can simply point at the eval.)
  - *Is a wrapper script (`scripts/training/grpo/online_toolcall.py`) allowed?* **Very likely yes** for
    training: top-5 retrains "from your recipe", and custom scripts in the fork are how Halo itself tells
    you to register a custom environment. Still worth a one-line confirm in #halo or #support.
  - *Does the rerun image include vLLM?* **Still not explicit.** Online GRPO needs `whitehalo setup --with-vllm`
    / the `halo:vllm-0.32.0-1.3.0` image, which is separate from the trainer image. For *eval*, write
    `eval_command` so it can start vLLM if the image has it, and document the image. Ask in #halo.
- **Repo hygiene the guide adds:** no file over 10 MB; changed files under 100 MB together, history included;
  **no symlinks, no git submodules, no vendored repo with its own `.git`**. The App logs up to the **50**
  most recently pushed private branches (the repo README still said 20). The public fork's final code **must
  match** the latest private-repo push. If the public fork is empty they judge the private repo but award
  **no writeup points**. Do not change the private repo's visibility until results are out.

---

## 3. Datasets (verified on the HF API on 1 Dec 2026)

| Source | HF id | Size | Licence | Gated | Use | Notes |
|---|---|---|---|---|---|---|
| ToolACE | `Team-ACE/ToolACE` | 11.3k | Apache-2.0 | no | SFT + GRPO | Multi-turn, pythonic calls `[f(a=1)]` (parsed with `ast`). BFCL-like style, so decontaminated hard. Has upstream typos ("Upstring") |
| Hermes FC v1 | `NousResearch/hermes-function-calling-v1` (`func-calling-singleturn.json`) | 1.9k | Apache-2.0 | no | SFT + GRPO | Often parallel calls. Text-only replies dropped (they're usually refusals of answerable requests) |
| xLAM irrelevance | `MadeAgents/xlam-irrelevance-7.5k` | 7.5k | CC-BY-4.0 (attribution) | no | SFT + GRPO (abstain) | Queries where no tool fits, gold = no call. (`Salesforce/xlam-irrelevance-7.5k` does not exist publicly) |
| Glaive FC v2 | `glaiveai/glaive-function-calling-v2` | 113k | Apache-2.0 | no | SFT only (capped at 15k → 6.3k after dedup) | Multi-turn chat with tool results. Lots of duplicate queries |
| xLAM-60k / APIGen | `Salesforce/xlam-function-calling-60k` | 60k | CC-BY-4.0 | **yes (auto-approve form)** | optional, opt-in | Needs HF_TOKEN plus accepting the form. The card says "research purposes only". Since ft tracks must publish the training data, include it only if the user is fine redistributing it with attribution. **Off by default** |
| APIGen-MT-5k | `Salesforce/APIGen-MT-5k` | 5k | **CC-BY-NC-4.0** | no | **not used** | Non-commercial, avoid |
| When2Call | `nvidia/When2Call` | – | CC-BY-4.0 | no | stretch | Extra abstention / ask-for-clarification data |
| BFCL (eval only) | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | ~4.4k items (v3) | Apache-2.0 | no | eval + decontam index | `possible_answer/` holds the gold answers |

Model: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0); the fine-tune inherits that licence.

**What the CPU build produced** (`bash run.sh data`; `data/processed/stats.json`):
32,678 normalised → 23,937 after exact dedup (8,741 duplicates, mostly Glaive) → **22,945 after BFCL decontamination**.

| split | rows | single | parallel | abstain | unverified (Glaive) |
|---|---|---|---|---|---|
| sft_train | 14,993 | 3,857 | 3,230 | 3,748 | 4,158 |
| sft_val | 418 | 103 | 92 | 104 | 119 |
| grpo_train | 3,118 | 1,268 | 1,071 | 779 | – |
| grpo_val | 312 | 130 | 104 | 78 | – |
| heldout_fresh | 264 | 115 | 83 | 66 | – |

Rendered with the real Qwen3 template: SFT p99 is about 1.8k tokens (max 2.4k), GRPO prompts p99 about 1.4k
(max 1.6k). Configs use `max_length: 4096`, `max_prompt_length: 1536` and `max_completion_length: 512`.

### Dedup and decontamination (`toolrl/decontam.py`)
The index covers every BFCL v3 question file we downloaded: 4,441 items, including live, multi-turn, java and js.
- **exact**: the normalised first user query equals a BFCL question
- **ngram**: any shared 13-word n-gram, or at least 50% of the row's 8-grams found in BFCL
- **sig**: a tool whose (normalised name, parameter-name set) equals a BFCL function signature
- **name** (same function name, different params) is reported but not dropped

Dropped: ToolACE 14, Hermes 2, xLAM-irrelevance 317, Glaive 659. Mostly signature matches: BFCL reuses common
API shapes like `get_weather(location, unit)`, and so do these datasets. That's conservative on purpose, because
judges check for duplicates.
**Splits are a pure function of the normalised-query hash**, so SFT, GRPO, val and fresh can never share a query
(self-check: `cross_split_query_leaks: 0`). The no-call share is capped at 25% per split.
TODO once accepted: also index the BFCL **v4** data shipped inside the `bfcl-eval` package (the loader already
globs `BFCL_v*_*.json`) and re-run the build.

---

## 4. Reward design (`toolrl/reward.py`, pure Python)

- **Parse** the Qwen/Hermes `<tool_call>{"name":…,"arguments":{…}}</tool_call>` blocks. `<think>` is stripped.
  Unbalanced tags, invalid JSON, a missing name or non-object arguments count as a **format failure → 0**.
  Arguments given as JSON text are accepted.
- **Gold** (`answer` column) is `{"calls":[{"name", "arguments": {arg: [acceptable values]}}], "defaults": {...}}`,
  the BFCL `possible_answer` convention. `""` means the argument may be omitted. An extra argument passes only if
  it restates the schema default. `calls: []` means the right answer is **no call**.
- **Values** are compared BFCL-style: strings ignore case, spaces and `,./-_*^`; int and float are equal when the
  numbers match; `"5"` equals 5; lists are compared in order; dicts recursively; bools must match exactly.
- **Score** (partial mode): parallel calls are matched without regard to order (brute force for 6 or fewer,
  greedy above). A matched call scores 1.0 when exact, otherwise 0.3 for the right name + 0.6 × the fraction of
  correct arguments. The row score is the sum over matched calls ÷ max(#pred, #gold). Extra or missing calls are
  penalised, which blocks the "spray many calls" hack. No-call rows score 1 for no call, 0 for any call.
  **Exact mode** is 1/0.
- GRPO config: `tool_call` (partial, weight 1.0), plus `tool_call_exact` (weight 0) logged as the BFCL-style
  accuracy for each step.
- Verified: 18 reward unit tests, including a 300-case random fuzz that keeps every score in [0,1]. Gold
  completions score **1.0 on every BFCL v3 single-turn category** (`run.sh selftest`) and on all 3,118 GRPO rows.
  The "never call" baseline scores 0.25 on GRPO, which is the abstain share, so the reward can't be gamed by
  refusing.

---

## 5. Training recipes (`configs/`)

**Stage 1, SFT** (`sft-qwen3-4b-toolcall-lora.yaml`), adapted from `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`.
Same LoRA (r64/α128, all projections), LR 1e-4 cosine, packing 4k. Changes: `conversation_field: prompt`,
`tools_field: tools`, 2 epochs, seed 42, step saves. The parent recipe peaks at 25 GiB, so one H100 is enough.
About 15k rows × ~600 tokens ≈ 9M tokens per epoch.

**Stage 2, online GRPO** (`grpo-qwen3-4b-toolcall.yaml`), adapted from the 4B smoke recipe and the RLVR template.
Starts from the merged SFT checkpoint. G=8 generations, 16 prompts per step, 300 steps (~4.8k prompts, about
1.5 passes over grpo_train), β=0, ε=0.2, `scale_rewards: group`, temperature 1.0, LoRA r64 at LR 2e-5 (one
trainer GPU), max_completion 512. Run `grpo-qwen3-4b-toolcall-smoke.yaml` (3 steps, base model) first to validate
the wiring. Optional knobs to try if groups are often all-correct or all-wrong: `drop_degenerate_groups` (Halo
documents that it needs `multi_objective_aggregation: sum_then_normalize`) and `loss_type: dapo`.

**What to watch** (Halo logs): `rewards/tool_call/mean` and `rewards/tool_call_exact/mean` going up, completion
length staying stable, and entropy not collapsing. Check that `grpo_val` exact-match improves without the
abstain rate falling (over-calling) or rising (refusing).

---

## 6. Eval protocol

1. **Headline**: the official `bfcl-eval` (Apache-2.0; PyPI `bfcl-eval` 2026.3.23). Run
   `bfcl generate --model <id> --backend vllm --local-model-path <ckpt> --test-category simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple,live_parallel,live_parallel_multiple,live_irrelevance`,
   then `bfcl evaluate`. Base vs SFT vs GRPO, same sampling, **3 seeds** (the manifest needs at least 3 repeats).
   Open question: the exact model handler name bfcl uses for Qwen3-4B-Instruct-2507 (FC vs prompt mode).
   Check its supported-models list.
2. **Fast inner loop**: `eval/bfcl_eval.py`, run against any OpenAI-compatible endpoint (vLLM / OpenRouter). It
   uses BFCL v3 single-turn categories and the same checker as the reward, and reports exact accuracy, partial
   score and format rate per category, plus the macro average.
3. **Fresh items**: `heldout_fresh.jsonl` (264 rows that never touched training) scored with the same script, for
   the judges' "fresh items" check.
4. **Big-model reference points** (OpenRouter / best-use): `scripts/openrouter_baselines.sh` on a **short** BFCL subset only (the OpenRouter allowance is $15). Prefer Token Factory or Mistral for anything larger. Check model ids first.
5. Report every category, slowdowns included. Name the sampling settings in `result.conditions`.
6. **General-capability check (new, can disqualify):** before and after SFT and GRPO, run a short
   general suite (instruction following, simple maths, general knowledge, plus our tool-use set). If
   general scores drop a lot, mix a small slice of a general chat set (for example the official
   UltraChat recipe data) into Stage 1, or lower the LoRA LR / epochs, and re-eval. Keep LoRA (don't
   full-finetune) so the base stays mostly intact.
7. **Scoring rubric** (Post-training page): 35 points for the measured result on our eval and on their
   fresh items, 20 usefulness, 20 data and evals, 25 writeup. Rankings are overall quality, not a
   public leaderboard. Writeup must be a clean, no-"AI slop" page on a **HuggingFace Space or Lovable**.
8. OpenRouter baselines must stay tiny: the allowance is only **$15**, which "goes quickly on frontier
   models." Use a short BFCL subset (or Nebius Token Factory / Mistral credits) for big-model reference
   points, not a full 3-seed sweep.

---

## 7. Compute estimates and credit budgets

Per-participant credits from the guide (claim early; use the **same email as the Luma signup** on every form; set workspace budgets so a card is not charged when credits run out):

| Partner | Amount | For us |
|---|---|---|
| Modal | **$200** (H100 about $3.95/h → ~50 H100-hours; B200 about $6.25/h) | Main training. Tight against the table below. Debug on 1 GPU first. Card on file required even with credits. Redeem via modal.com/credits after the claim form; credits go to the named workspace |
| HuggingFace | 150 compute credits (RTX 6000 PRO $2.75/h, H200 $5/h) | Jobs as a second compute pool; Spaces for a Gradio demo; hosting models/datasets (required anyway). Credits email by EOD 1 Dec PT. Jobs default timeout is 30 minutes: set `--timeout` |
| NVIDIA / Brev | $100 | On-demand VMs. Guide: waiting until **Thursday** |
| OpenRouter | **$15** | Small judge / baseline batches only |
| Lovable | 100 generation credits | Writeup + demo |
| White Circle | $500 | Optional policy reward / anti-hacking term (best-use of White Circle). One API call per completion, so test usage first |
| Nebius Token Factory | $150 | Optional synthetic data if we want more than the public sets |
| Baseten | $200 | Optional sandboxes / data APIs |
| Meta | $100 | Optional labelling / generation |
| OpenAI | $100 | Codex (agents allowed) |
| Mistral | $100 + 2 months Pro | API / Mistral Vibe |
| Firecrawl | 10,000 credits | Optional; not in the core plan |
| AWS | none for participants | They only provide the judges' rerun GPUs |

Claim flow: Modal / Baseten / Meta / Mistral each have a "complete the page, then submit the form" step, with credits issued in batches every few hours. Lovable, Firecrawl, White Circle, OpenRouter and OpenAI: click the link in the acceptance email (check spam; due by EOD 1 Dec PT). HuggingFace: automatic email by the same deadline. NVIDIA: Thursday. Problems: `#support-credits` or `#support-<partner>`. If credits run out: `#support` (no promise).

Cost at a glance (Modal list in the guide: H100 ~$3.95/h, slightly below the public $4.29/h page):

| Job | GPUs | Est. time | Est. cost |
|---|---|---|---|
| SFT LoRA, 2 epochs (~18M tokens) + merge | 1×H100 | 1–1.5 h | ~$5–7 |
| GRPO smoke (3 steps) | 2×H100 | 20 min | ~$3 |
| GRPO 300 steps (128 completions/step, ≤512 tokens) | 2×H100 (vLLM + trainer) | 3–5 h | ~$26–43 |
| BFCL eval, ~3.5k prompts × 3 seeds × 4 models | 1×H100 | ~2 h | ~$9 |
| Demo endpoints (scale-to-zero) | 1×L40S/H100 on demand | – | a few $ |
| **Total, including one failed GRPO retry** | | | **≈ $100–150** of Modal, i.e. most of the $200 allowance |

That fits the $200 Modal credit **only if we stay disciplined**: 1-GPU smokes first, shut down idle GPUs,
set a Modal workspace budget, and move leftover eval or a retry onto HuggingFace Jobs (150 credits) or,
from Thursday, Brev ($100). Do **not** default to B200 or 8×H100. These are still estimates; measure on
the smoke runs and update. If we are close to the cap, shorten GRPO (fewer steps) rather than skip the
SFT-only fallback.

---

## 8. Schedule (IST), with an SFT-only fallback by 6 Dec

| Day | Work | Exit criterion |
|---|---|---|
| **Wed 2 Dec** (do first thing) | Join Discord (invite was in the acceptance email; backup in the guide: https://discord.gg/DTzpkjn6a). Star [whitecircle/halo](https://github.com/whitecircle/halo). Run `bash setup.sh` and install the GitHub App on **both** repos (public fork included). Copy `projects/toolrl`, commit `base_commit`, push the private `work` branch. Claim every credit you can today (same Luma email; Modal needs a card and a workspace name). Confirm the GitHub username on Luma, or tell `#support`. Full data build (CPU is fine). Push datasets to the HF Hub **private**. Baseline BFCL of the base model. Ask in `#halo` / `#support` about the wrapper script and vLLM on the rerun image | Setup done, credits claimed or in the queue, baseline numbers and data on the Hub |
| **Thu 3 Dec** | SFT 50-step smoke, then full SFT, merge, eval SFT. GRPO 3-step smoke on the base model | SFT ≥ base on BFCL; GRPO wiring runs |
| **Fri 4 Dec** | GRPO run 1 (300 steps) from merged SFT, then eval. Push code every few hours (the App records first-seen times) | Reward curve rising; val exact ↑ |
| **Sat 5 Dec** | Iterate on one variable at a time: LR, G, data mix, reward shaping. Optional ablation: GRPO from base without SFT | Best checkpoint picked |
| **Sun 6 Dec** | **FALLBACK FREEZE**: complete SFT-only submission (model card, dataset card, manifest with SFT numbers, `SUBMISSION.md`, writeup draft) on a `submit-sft` branch. Create the **public fork** now | A valid submission exists even if RL fails |
| **Mon 7 Dec** | Final GRPO run with the best settings. 3-seed eval of base/SFT/GRPO, fresh set, OpenRouter references. Build the demo in Lovable against the Modal endpoints | Final numbers and charts |
| **Tue 8 Dec (public-fork copying starts 04:30)** | Writeup (Lovable page): method, results, reproduction, "Platforms used". Record a 60–90 s demo video | Writeup v1 |
| **Wed 9 Dec** | Make HF model + datasets **public** with competition cards. Publish the writeup, post on X (link to writeup), fill the manifest (`final_review: true`), trajectories (trufflehog → tar → HF). Push to the public fork | Everything public |
| **Thu 10 Dec** | Buffer only. Re-read the manifest (types, track id `ft-hf`, partner ids). Last push **well before Fri 11 Dec 04:29 IST**, then hands off GitHub and HF | Done |

---

## 9. Demo plan (Lovable + Modal)

- **Backend**: two Modal web endpoints (vLLM OpenAI-compatible, scale-to-zero): `base` and `tuned` (merged GRPO).
  Sample tools such as weather, currency, calendar, flights and calculator, plus "irrelevant" prompts.
- **Front end (Lovable)**: a prompt box and a tool palette. Both models answer in parallel, with the tool calls
  shown as cards: function, arguments, ✓/✗ against the expected call for preset examples from `heldout_fresh`.
  A second tab has the bar chart of BFCL categories (base vs SFT vs GRPO vs the OpenRouter big models) and the
  GRPO reward curve.
- **Writeup** hosted on Lovable (public, no login) — this is one of the two allowed writeup hosts (HuggingFace Space or Lovable). It carries the Lovable best-use story and is the `writeup` URL. Optional extra: a Gradio Space on HuggingFace running the model (pause it when idle so GPU Spaces don't eat the 150 credits). Connect the Lovable app to GitHub and link that repo from the submission README, as the Lovable page asks.
- Fallback if the endpoints are cold or down during judging: a clearly labelled "recorded run" mode replaying
  saved outputs. That's for the demo only; benchmark numbers always come from live reruns.

---

## 10. Submission checklist

- [ ] `competition/submission.yaml`: `track: ft-hf`; `partner_tracks: [modal, openrouter, lovable]` (+ `white-circle` only if used, e.g. a `whitecircle` safety term or policy check); `title`; `description`; `base_commit` (40 hex, written by setup.sh)
- [ ] `run`: one command that reproduces the result, plus `config`, `gpus`, `hardware: H100`, `minutes`
- [ ] `result`: metric "BFCL AST accuracy (macro over N categories)", unit "%", baseline/value, `repeats: 3`, `seed: 42`, conditions (temperature, max tokens, categories), and every category in `points`
- [ ] `finetune`: `checkpoint` (HF repo, public at the end), `recipe` (path to the GRPO yaml), `command`, `dataset` (HF), `dataset_code: projects/toolrl/toolrl/build.py`, `generated_with: []` (we generate nothing; list `"openrouter: <model>"` if synthetic data is added), `eval_command` (one command, works without tokens or installs), `eval_data`, `post` (X URL)
- [ ] `partner`: what ran on Modal / OpenRouter / Lovable and how much; demo `url`; `video`
- [ ] `builds_on`: Halo recipes, ToolACE, Hermes FC, xLAM-irrelevance, Glaive v2, BFCL, Qwen3
- [ ] `writeup` on a **HuggingFace Space or Lovable**, no sign-in: what and why, method, results, reproduction, third-party materials (with versions), `Team lead: @handle`, **Platforms used** table (what ran where, how much, why). A platform not disclosed there cannot count for its best-use prize
- [ ] `agents` and `trajectories` (secrets scrubbed); `limitations`; `extra: {model: "Qwen/Qwen3-4B-Instruct-2507"}`
- [ ] `competition/SUBMISSION.md`: one page naming the branch of the public fork
- [ ] HF model card and dataset cards say "for the White Circle Halo Competition", with licences and attribution (CC-BY for xLAM-irrelevance)
- [ ] X post with the writeup link → `finetune.post`
- [ ] Public fork matches the latest private-repo commit; App installed on both repos
- [ ] Starred the Halo repo; no secrets in git history; no symlinks / submodules / files over 10 MB
- [ ] Trajectories attached if we used coding agents (needed for the AWS "best overall" track): secrets scrubbed with trufflehog, then tar / HF
- [ ] `final_review: true` in the **last** commit on the named branch, pushed before **Fri 11 Dec 04:29 IST**
- [ ] No commits after the cutoff on GitHub or HuggingFace

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Credits arrive late or the $200 Modal budget is blown | Claim today. 1-GPU smokes, workspace budget, HF Jobs / Brev as backup, shorten GRPO if needed |
| The `tool_call` reward isn't a Halo built-in | Adapter tested against the real Halo modules. Plan B: environment arm. Confirm in #halo / #support that a wrapper method in `scripts/training/` is fine for the top-5 retrain |
| Rerun image may lack vLLM | `eval_command` lives in our branch (guide confirms they run our submission). Document the vLLM image. Confirm in #halo. Have a transformers-generate fallback if needed |
| General-capability drop on their fixed check, up to disqualification | LoRA not full FT; monitor a short general suite after SFT and GRPO; mix general chat data if scores fall |
| OpenRouter $15 too small for big-model charts | Tiny BFCL subset, or Nebius / Mistral credits |
| GRPO fails or doesn't help in time | SFT-only submission frozen on 6 Dec; GRPO is an upgrade on top |
| Reward hacking / format collapse | Gold-based exact checks, penalties for extra calls, abstain rows, length cap; watch logged completions |
| Contamination accusations | Decontam report published with the dataset; hash splits; BFCL v4 index before final; fresh held-out set |
| Licence issues | Only Apache/CC-BY sources by default; NC data excluded; xLAM-60k opt-in |
| BFCL v3 (HF mirror) vs v4 (bfcl-eval) mismatch | Headline from bfcl-eval; quick eval only for iteration |
| Modal GRPO needs vLLM and trainer side by side (trainer image may lack vLLM) | Verify on day 1. Fallback: the documented HF Jobs network-group recipe, or two Modal containers |
| Arrow/Halo render quirks with `tool_calls` | Uniform message keys (Arrow infers a clean struct, checked with `datasets`); real Qwen template renders all rows; Halo SFT 50-step smoke before the full run |

---

## 12. Changes after the participant guide (1 Dec 2026, IST)

The plan was already pointed the right way: `ft-hf` with Qwen3-4B-Instruct-2507 is explicitly allowed
("any small model from HuggingFace that is not covered by partner tracks (as an example, Qwen)"); they
recommend staying under 30B, which we do; Modal / OpenRouter / Lovable are real best-use add-ons of the
same project, not separate entries (White Circle is optional, $500, for a policy reward); public code,
datasets and model, a required X post, `final_review: true`, decontamination, and the 11 Dec 04:29 IST
cutoff all still stand. Must use Halo 1.3.0 / `whitehalo==1.3.0`. Third-party data must be credited with
versions and used under its licence (our Apache-2.0 / CC-BY default mix is fine; xLAM-60k stays opt-in).

What this pass changed in the plan:

- Recorded acceptance, first-step actions (star the repo, Discord, run `setup.sh` now, claim credits with the Luma email), and the credit-claim calendar (EOD 1 Dec PT emails; NVIDIA on Thursday).
- Replaced "credits will cover ~$100–150" with the real budgets, especially **Modal $200** and **OpenRouter $15**, plus HuggingFace Jobs as a second compute pool.
- Wrote up the official judging pipeline and the **35 / 20 / 20 / 25** rubric, including the general-capability check that can disqualify, the 100-row data review, fresh items, and the top-5 retrain.
- Required the writeup to live on a HuggingFace Space or Lovable (we already planned Lovable).
- Answered two of the three organiser questions (eval script in our branch: yes; wrapper: very likely yes) and left vLLM-on-the-rerun-image as the one to ask in #halo.
- Repo rules: public fork must exist and must match the private repo; App logs 50 branches; no symlinks or submodules.
- Prize framing in the guide is $400k total ($250k cash) and $5M of credits, with $5k / $3k / $1k per track plus overall $30k / $15k / $10k, which is larger than the competition-branch README ($200k / $1.5M). We follow the guide.

No Halo YAML keys had to change. Config comments were not rewritten; `modal_jobs/modal_app.py` already pins `whitehalo==1.3.0`.
