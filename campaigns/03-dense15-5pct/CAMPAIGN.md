# Campaign 3: a dense 7B-class model at 15 tok/s inside +5 % perplexity

**Status: planning (2026-11-18). Nothing in this campaign has been measured.** Every number below is *estimated*
or quoted from campaigns 1 and 2 with its label. The terms were set by the owner on 2026-11-18. Campaign 2 is still
open and is finished first (R68).

*Correction 2026-11-21: campaign 2 is closed (owner, 2026-11-21; goal met on OLMoE, see campaign 2 CAMPAIGN.md
Result). The sentence "Campaign 2 is still open and is finished first (R68)" was true until then.*

## Amendment 1 (owner, 2026-11-21): goal 12 tok/s on three dense models

Owner, 2026-11-21: "Change the goal to 12 tok/s, run three different dense 7B models on the same chipset, and the goal
is met when all three pass. The subject models need to be reselected." This replaces the goal and model rows of the
terms table below; every other term (file not changed, +5 % budget at `-b 512` and `-ub 1`, F16 x 1.20 ceiling,
quality gate, metric, claim rule, start state, calibration tables) is unchanged.

| item | before (2026-11-18) | from 2026-11-21 |
|---|---|---|
| goal | 15 tok/s, median of 10 plain runs | **12 tok/s**, median of 10 plain runs, **on each of three models** |
| models | at least two, different families | **exactly three** dense 7B-class models (definition below), **different families**; the campaign goal is met only when **all three** pass the claim rule |
| subjects | Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct; reserves Llama-3.1-8B, Yi-1.5-6B | **reselected** (memo-06); the earlier set is a candidate pool, not a decision |
| chipset | Snapdragon 888 (Z Flip 3) | same; all three models on the same phone |

Lead's notes:
- The goal was lowered by the owner after estimates were known (memo-03: strict dense best about 12 tok/s,
  *estimated*). It is recorded as an owner decision, not as a result; no estimate is re-scored as a pass.
- The folder keeps its name `03-dense15-5pct` (files are not renamed); the goal is the one in this amendment.
- A model that does not reach 12 is reported as a result; it is replaced only by the owner (COMMON_RULES).
- *Note 2026-11-22: subjects chosen (memo-06 section 6): Yi-1.5-6B-Chat, Mistral-7B-Instruct-v0.3, DeepSeek-LLM-7B-chat; reserves Llama-2-7b-chat, Qwen2.5-7B-Instruct. ChatGLM3-6B excluded by the owner.*
- *Correction 2026-11-22: subject 2 is Llama-2-7b-chat, not Mistral (lead withdrew a post-hoc tie reading; memo-06 section 6). Subjects: Yi-1.5-6B-Chat, Llama-2-7b-chat, DeepSeek-LLM-7B-chat; reserves Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct.*
- Selection of the three is done before any of them is measured on the device, by a rule written first
  (memo-06 section 1), and frozen together with each served file.

## The question

> Can the same Snapdragon 888 phone run a **dense** 7B-class model, whose file is not changed, at 15 tok/s by
> runtime changes alone, with perplexity at most +5 % over the served file's stock perplexity?

## Terms (owner, 2026-11-18)

| item | value | note |
|---|---|---|
| device | Samsung Galaxy Z Flip 3, Snapdragon 888, 8 GB | same phone as campaigns 1 and 2 |
| goal | **15 tok/s**, median of 10 plain runs | owner first named 20 tok/s, then lowered it to 15 after the lead's arithmetic (§ Arithmetic) |
| model | dense 7B-class, stock weights; definition below | at least two models (generality rule) |
| file | not changed; the runtime may use it in any way, for example a dense model run like a MoE (activation sparsity, neuron or column skipping, layer or head skipping, clustering experts at runtime) | owner: "the model is not touched, how it is used is free" |
| served quantisation | free, chosen once per model and frozen before that model's first device round | owner: "free inside the budget" |
| budget | PPL ≤ stock served PPL × 1.05, one budget for everything that changes numerics, at both `-b 512` and `-ub 1` | as campaign 2 |
| hard ceiling | PPL ≤ F16 PPL × 1.20, for the served file at stock and for every configuration | as campaign 2; it is what bounds a low-bit served file |
| quality gate | wikitext-2 test, ctx 512, batch 512, all chunks | as campaigns 1 and 2 |
| metric | llamadart `decodeTokensPerSec`, official prompt, 32 tokens, greedy, kit protocol (r16 gate) | unchanged. A method that drafts or commits several tokens per step counts committed tokens, keeps greedy output identical, and is scored on a fixed prompt set as well as the official prompt |
| claim rule | median of 10 plain runs ≥ 15.0 tok/s (*note 2026-11-21: read 12.0, per model, per Amendment 1*), positions fixed before the run, never a best run; power saving off, deep-sleeping list state recorded, charger out | campaign 2's go rule (memo-31 §4) applies before a claim round |
| start | campaigns 1 and 2's final state: runtime series, kit, protocol, lessons | as campaign 2's "start from Vollie 1" rule |

*Owner decision 2026-11-19 (calibration-derived tables: thresholds and hot-first orders).* Owner: "Treat them as data read at runtime, but manage them as derived artifacts attached to the weights, not as code." Lead's reading:

- Each table is a sidecar file next to the served model, not compiled into the runtime.
- It is generated by a committed script from the served file and a fixed calibration text (wikitext-2 train), both named in the table's header.
- The table records the served file's sha256 and its own sha256.
- The runtime refuses a table whose model sha does not match.
- Every pre-registration lists the table's sha256 next to the model's.
- A new table is a new artifact and needs its own PPL check at `-b 512` and `-ub 1`.

*Owner decision 2026-11-22 (trained guess heads).* Owner: "3번은 허용합니다. 모델마다 헤드를 학습해서 진행하세요." (Lever M of
memo-09: a small next-token guess head, trained on a host, used only to propose tokens for exact lookahead.) Lead's reading:

- A head is a sidecar artifact like the tables above: one per served model, trained by a committed, model-generic
  script from the served model and a fixed, named training text; it records the served file's sha256 and its own; the
  runtime refuses a head whose model sha does not match, and decodes normally without one.
- The head only proposes; the model verifies. Greedy output must stay identical, checked on the fixed prompt set and
  the official prompt. It changes no numerics of the served model, so it spends no PPL budget; the identity check is
  greedy-token identity, not perplexity.
- Every pre-registration lists the head's sha256 next to the model's. Training data and its licence are named in the
  head's header. A model swap needs a new head (memo-09; owner told 2026-11-22).
- The served model file itself stays unchanged.

### "Dense 7B-class" (lead's definition, accepted by the owner)

- A decoder-only transformer whose published architecture has no expert routing: every token uses every FFN weight
  at stock.
- 6.0 to 8.5 billion parameters in total, embeddings included, as published.
- Stock (instruct) weights from the publisher; no fine-tune, no pruned or distilled derivative.
- Runs on llama.cpp at the campaign's base commit, or at a later base that the lead proposes and the owner accepts.
- At least two models from different families; each stays a full subject (COMMON_RULES).

*Added 2026-11-19: Owner, 2026-11-19: "Only unquantized QAT checkpoints count as stock weights." Lead's reading: a publisher's unquantized QAT checkpoint (for example Google's Gemma QAT release in BF16/F16) is stock weights for campaign 3; pre-quantized QAT files (such as a publisher's Q4_0 GGUF) are not. The served file is quantized by us from the unquantized QAT checkpoint and frozen as usual; stock PPL and F16 PPL are measured on that checkpoint. Whether Gemma 4 E4B counts as "dense 7B-class" is still open with the owner.*

*Added 2026-11-19: Gemma 4 E4B is not a subject (owner, 2026-11-19). Reason, in the owner's words: "it is hard to see it as 'dense 7B-class'. In compute and intelligence it is about a 4.5B dense model; in storage and memory, about an 8B model." It sits outside the 6.0 to 8.5 billion definition above on the quantity that matters for speed, so the question left open in the previous note is closed.*

## Arithmetic (*estimated*; campaign 2 `feasibility.md` §1)

- Decode reads every weight once per token. A 7.5 B model at Q4_0 is about 4.0 GB per token; at about 2.5 bits per
  weight, about 2.3 GB.
- 15 tok/s needs about 60 GB/s at Q4_0. Measured dense read rate on the phone: about 19 GB/s (campaign 1, *device*,
  most likely with power saving on). Nominal LPDDR5 peak: about 51 GB/s (recalled, not checked).
- Bytes per token for 15 tok/s: about 1.3 GB at 19 GB/s, about 2.3 GB at 35 GB/s.
- Compute: an int8 dot-product ceiling for three big cores puts a 7B dense model near 10 tok/s at Q4 (campaign 2
  feasibility; it was priced with power saving on).
- Draft-model speculation lost on this CPU (R20: compute-bound at any batch above one); n-gram, EAGLE-3 and MTP
  drafting lost on the host (campaign 1).
- So 15 tok/s needs roughly a **2 to 3 times** cut in bytes and compute per token. The cut has to come from a
  low-bit served file inside the hard ceiling, from runtime sparsity inside the +5 % budget, or from both. Whether
  that is possible is the first research question.

## Open (to be settled before the first pre-registration)

1. Candidate models (web check required; `candidates.md`).
2. The phone's dense read rate and int8 ceiling **with power saving off** (a short device probe).
3. Which runtime sparsity methods fit the budget at both `-b 512` and `-ub 1` (host screens).
4. The prompt set for multi-token methods, if any are tried.
5. R-numbers continue from campaign 2's last entry.

*Added 2026-11-19: RWKV-7 G1 is not a subject (owner, 2026-11-19): "There is no need to include RWKV-7 G1; the subject models and their reserves are enough."*

*Owner decisions 2026-11-22 (after memo-10):* "BOS 설정은 허용하지 않습니다. HoeioUser/vollie3에 올리는 걸 허용합니다. 다만,
실제 돌파구가 나올 때까지 R73을 허용하지 않겠습니다. 진전이 확실한 것들에만 테스트를 허용합니다." Lead's reading:

- **DeepSeek is served unmodified:** `deepseek7b-q4_0.gguf` (sha256 `f403ddc2…5118`), not the one-field BOS copy
  (`f195d24f…a9ec`). The freeze, budget and every later number use that file as it is. Host values measured on the BOS
  copy stay as history and are not reused for the budget. A runtime that inserts BOS on its own is not used either,
  unless the owner allows it.
- **Public hosting:** the three frozen files may go to a new public repo `HoeioUser/vollie3`, one folder per model with
  the publisher's licence. Upload only after the freeze checks pass and when a round needs the files on the phone.
- **Device rounds are held:** R73 (the first real decode) does not run until there is a real breakthrough. A device test
  is proposed only for a lever whose progress is certain on host evidence, with that evidence named in its
  pre-registration. Host research, host checks and the freeze continue.

*Owner decision 2026-11-22 (later):* "GPU 측정은 예외로 허용합니다. x3 프로브 준비하세요." The x3 GPU probe (design:
`reports/memo-09-work/tom-host.md` §1.5) may run on the phone as an exception to the device hold. It is the round after
R73's number: **R74** (R73 stays reserved for the held first real decode). Scope is the GPU lane only; no model is loaded.

*Owner decision 2026-11-23:* "측정 시도 허락합니다" (in answer to the lead's report of memo-12: the GPU join cost, with
device cells listed in `reports/memo-12-work/bonnie-joins.md` §5 and `ebony-joins.md` §7.1). The X4 join probe may run
on the phone as a second exception to the device hold: **R75**, kit r35. Scope is the GPU lane's launch and join cost
(and its residency at a larger GPU share); no model is loaded. R73 stays reserved for the held first real decode.

*Owner decision 2026-11-23 (later):* "(a)안 그대로 적용하세요. host 실행 허락합니다." (in answer to the lead's report of
`reports/memo-12-work/bonnie-joins-r9.md` §1). Campaign 2's option (a) (owner, 2026-11-15, R61) carries over to
campaign 3: the budgets stay the absolute values in `results.csv` from the S3 freeze (host build without KleidiAI);
stock is measured a second time on a host build with KleidiAI (the phone's Q4_0 path), and both references are
printed side by side; a numerics setting must be at or below same-build stock × 1.05 at both batch settings and at or
below the existing absolute budget. A stock shift between the two builds is a recorded fact, not a budget event. The
lead may run the KleidiAI-build stock runs on the owner's laptop (label *host*); the run plan is r9 §3.

*Owner decisions 2026-11-24* (answers to the open questions in STATUS.md's 2026-11-24 block; recorded by Annie from the owner's words relayed by the lead):
- Body load path: choice A (plain) is adopted (`reports/memo-12-work/bonnie-joins-r17.md`). Owner: "A를 채택합니다."
- Yi `<|im_start|>`: treated as one token (`ebony-joins-r14.md`). Owner: "im_start도 토큰 1개로 다룹니다."
- Scoring: on the official prompt, option B (`bonnie-joins-r26.md`, `ebony-joins-r13.md`). Owner: "공식 프롬프트로 채점합니다."
- Prefix reuse in the claim protocol: allowed (`ebony-joins-r17.md`). Owner: "재사용을 허용합니다"
- Campaign 2 gets no dated note on OLMoE's stray `<s>` prompt (`ebony-joins-r15.md`). Owner: "정정 메모를 붙이지 않습니다."
- DeepSeek prompt start: candidate a (`ebony-joins-r14.md`; 156 tokens). Owner: "a로 합니다." This closes the last open question of the 2026-11-24 block; E-T23 (DeepSeek dump) is unblocked.

*Owner decision 2026-11-26* (answer to the lead's keep / stop / realign question; recorded by Annie from the owner's words relayed by the lead): "a로 가죠." Option (a) of `reports/memo-12-work/clyde-r76-plan.md` §5 is adopted: build and run R76 (kit r37: cool pass C, gap sweep G, optional heat pass H; kit r36's x4s code, no new kernel, no model) to decide whether design G is worth building as a below-goal result. The owner was told that no R76 outcome can reach 12 tok/s on all three models; the lead had recommended (b) or (c). The goal and the budget are unchanged. Same day: the owner returned to the pre-2026-11-23 research method (cost), the keep-alive is disabled and researchers are not re-tasked automatically.

*Owner decision 2026-11-26, after R76* (answer to `reports/R76-result.md` §6): "1로 가죠." Option (1): R76's rule is taken as
written. Design G is not built and GPU-lane work ends (lane as probed, G, F, L5). The campaign-3 verdict stands: 12 tok/s on each
of the three subjects is not reachable by any priced lever (best priced: F per token 11.86 / 11.66 / 11.24, unbuilt; G with a warm
launch about 10.8 / 10.7 / 10.3; measured K0 6.81 / 5.88 / 5.84; all *estimated* except K0's *device* inputs). The goal and the
budget are unchanged; the campaign is not closed by this decision.

*Owner decision 2026-11-27: arm A′ (declared before any test of a copy-using lever; the lead's proposal, owner: "좋습니다 그렇게 하죠").*
Context: memo-13 (`reports/memo-13-work/bonnie-ud-check.md` §2) found that two priced levers need derived in-memory copies, which
choice A as adopted (2026-11-24: the app's rule as it is, plain mapped rows, no copies) does not allow. To keep the comparison fair,
choice A is **not** widened. Instead:
- **Choice A is unchanged** and stays the headline: the campaign's goal is judged on A. Levers without a copy (for example the
  up-first `gate`-row skip, Y1b in place) are A levers.
- **Arm A′** = choice A plus at most these derived copies, built at load by the runtime from the served file (no user action, the file
  on disk unchanged), off unless switched on by an environment variable:
  1. the output head in the repack type (about 0.22 / 0.11 / 0.34 GB, Yi / Llama-2 / DeepSeek);
  2. `down` in K1's column-major layout (about 0.81 / 0.81 / 0.76 GB).
  Nothing else; a further copy needs a new dated owner decision before it is tested. The scale-index copy (whole body) is not in A′.
- **Fair comparison:** every A′ speed number is compared with a stock measured in the same memory state (the same copies resident,
  the lever off), on the same phone session, and reported beside choice A's stock and result.
- **Residency gate:** no A′ speed number is reported as a result unless the run shows the body and the copies resident through the
  block (major faults and the probe's residency lines as in R75 x4r); otherwise that block is "not resident", not a speed.
- **Reporting:** A and A′ in separate, labelled columns; an A′ number is never quoted as an A number, and A′ is not a goal claim unless
  the owner decides otherwise, in writing, before a claim round.
- The +5 % budget, the both-settings rule (`-b 512` and `-ub 1`) and every other term are unchanged and apply to A′ as to A.

*Owner decision 2026-12-23, after memo-28* (choices: keep 12, lower the goal, or close): "12오 유지하고 계속합니다. 캠페인 3는 달성 때까지 계속됩니다."
The goal stays 12 tok/s on each of the three subjects, budget +5 %, and the campaign stays open until it is reached. The lead had
put P(12 on all three) at about 0.01 (judgement) and had recommended lowering the goal. No other term changes: device rounds still need a
pre-registration and are run by the owner, and research still runs in rounds the lead opens (owner, 2026-11-26).

*Owner decision 2026-12-24, after R86* (choices: close, one more joint round, or a lower goal with the GPU lane built): "새 아이디어를 찾는 공동 연구를 한 번 더 엽니다. 또 목표를 낮추고 GPU 레인을 실제로 만듭니다."
Lead's reading: (1) one joint round, memo-31, is open; it ends with its memo. (2) The GPU lane is built. (3) The goal is lowered; the owner has not named the number. The lead proposes one after
the lane is priced again with R86's measured joins, and it is written here before any lane decode runs on the phone. Until then the 12 of Amendment 1 is the written goal. Budget +5 % and every other term are unchanged.
Not decided: whether the lane may hold derived in-memory copies beyond arm A′ (`reports/memo-30-work/tom-lane-stage1.md` section 5).

*Owner decision 2026-12-24 (later): arm L, the lane with derived copies.* Asked whether the GPU lane may use in-memory copies and whether its speed also counts for the new goal, the owner answered: "네, 메모리 복사본을 허용하고 목표 달성 판정에도 인정합니다".
Lead's reading:
- **Arm L** = choice A plus the derived copies the lane needs: the GPU's rows re-laid for its kernel (about 1.1 to 1.2 GB at a 0.34 share) and, if the column rule is used, the CPU's rows as strips (about 2.0 to 2.4 GB), both *estimated*.
  The runtime builds them itself from the served file; the file is unchanged and the user does nothing. Off unless switched on by an environment variable.
- **Arm L counts for the lowered goal.** This changes the 2026-11-27 rule ("the goal is judged on A") for arm L only. Choice A and arm A′ are unchanged; every number names its arm.
- **Residency gate (told to the owner with the question):** a run counts as a speed only if the served pages it reads and the copies stay in memory through the run; otherwise it is "not resident".
- The size of the copies is written in each pre-registration. Budget +5 % at both settings is unchanged.
- *Correction 2026-12-24 (lead, from `reports/memo-31-work/bonnie-lane31.md` section 5):* the GPU copy is 1.5 to 2.0 GB at the share the lane needs (about 0.5), not 1.1 to 1.2 GB (*estimated*). The owner decided on the smaller figure and has been told of the larger one.

*Owner decision 2026-12-25, after memo-31* (asked: lower the goal to 7.0 tok/s on each subject? reopen width 2 for a cost measurement?): "목표는 유지합니다. 그 무슨 한이 있더라도요. 병목을 해결할 방법을 연구하세요"
Lead's reading:
- **The goal stays 12 tok/s on each of the three subjects** (Amendment 1), budget +5 % at both settings. The part of the 2026-12-24 decision that lowers the goal is withdrawn; no lowered number was ever written. The proposed 7.0 is not a goal.
- **The GPU lane build stands** (2026-12-24), as the base that a stack toward 12 would run on.
- **Arm L still counts for the goal.** The owner allowed the copies and counted them while the goal was to be lowered; the lead reads that as holding for 12 too and has told the owner so. The residency gate is unchanged.
- **Joint round memo-32 is open** on one question: how to break the bottleneck (bytes read per token against the 45.2 GB/s bus). It ends with its memo (rule of 2026-11-26).
- **Width 2 and other draft-type methods:** the owner did not answer that question directly. They may be priced on paper in memo-32, since they act on this bottleneck. No code, host run or device cell for them without the owner's word (set aside 2026-12-13).

*Owner decision 2026-12-25, after R87 and the C8 kill* (asked: open one more joint round on fewer bytes per token at no quality loss, with draft-type methods included?): "좋습니다."
Lead's reading: **joint round memo-33 is open**, and draft-type methods (width 2 and above, draft layers, lookahead, multi-token passes) are back in scope for research and pricing; the 2026-12-13 set-aside is lifted to that extent.
Host tests, training runs and device cells that the memo proposes go to the owner with their cost first. The goal, the budget and every other term are unchanged.
