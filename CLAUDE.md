# Vollie: instructions for a new session

You are continuing a long research project. **Read this file, then
[campaigns/02-25toks-5pct/STATUS.md](campaigns/02-25toks-5pct/STATUS.md)**; that file says where the work stands
and what to do next. Do not start from the 1,074-line R-log: [knowledge.md](campaigns/02-25toks-5pct/knowledge.md)
is the digest, and the originals are the reference when the two disagree.
*Correction 2026-12-10: campaign 2 closed on 2026-11-21, so since then a new session reads [campaigns/03-dense15-5pct/STATUS.md](campaigns/03-dense15-5pct/STATUS.md) first; campaign 2's STATUS is history.* Do not start from the 1,074-line R-log: [knowledge.md](campaigns/02-25toks-5pct/knowledge.md)

## What this is

Vollie runs a sparse (mixture-of-experts) LLM on a 2021 phone CPU (Samsung Galaxy Z Flip 3, Snapdragon 888,
8 GB) by changing only the runtime: patches to llama.cpp's CPU module, measured on the phone.

- **Campaign 1 (finished, frozen at commit `686f17d`):** 20 tok/s on Granite-4.0-H-Tiny, quality budget +2 %.
  Result: median 20.51 tok/s (*device*, R49). Do not edit its files; the R-log links to them by path.
- **Campaign 2 (current, in progress):** 25 tok/s on a 7B-class model, file not changed, quality budget +5 % over the
  served file's stock perplexity. Goal, terms and open decisions: [campaigns/02-25toks-5pct/CAMPAIGN.md](campaigns/02-25toks-5pct/CAMPAIGN.md).
  Device rounds exist (R52 onward; first host results R50, 2026-11-13); the 25 tok/s goal is not reached. The
  authoritative state is [STATUS.md](campaigns/02-25toks-5pct/STATUS.md).
  *Correction 2026-11-17: this paragraph used to say "planning, nothing measured".*
  *Correction 2026-11-21: campaign 2 is CLOSED (owner, 2026-11-21). The goal is met on OLMoE-1B-7B, not on Granite-4.0-H-Tiny: OLMoE b5 num + touch median 27.21 tok/s (*device*, R70, 1 of 10 runs below 25.0; power saving off, deep-sleeping list on, warm start, internal model copy), Granite num 23.21 tok/s (*device*). The sentence "the 25 tok/s goal is not reached" above was true until R70. See [Result](campaigns/02-25toks-5pct/CAMPAIGN.md).*
- **Campaign 3 (research, started 2026-11-18):** 15 tok/s on a dense 7B-class model (Mistral-7B-Instruct-v0.3,
  Qwen2.5-7B-Instruct), file not changed but used freely, budget +5 %. Terms: [campaigns/03-dense15-5pct/CAMPAIGN.md](campaigns/03-dense15-5pct/CAMPAIGN.md);
  state: [campaigns/03-dense15-5pct/STATUS.md](campaigns/03-dense15-5pct/STATUS.md). First device round R69 (probe)
  is pre-registered; campaign 2 is closed first when the owner returns R68's report.
  *Correction 2026-11-21: campaign 2 is now closed, so R69 is next.*
  *Correction 2026-11-21: Amendment 1 (owner, 2026-11-21) changes the goal to 12 tok/s on each of three dense 7B-class models of different families (all three must pass; see [CAMPAIGN.md](campaigns/03-dense15-5pct/CAMPAIGN.md)). The subjects named above (Mistral, Qwen) are a candidate pool; the three subjects are being reselected (memo-06). The "15 tok/s on a dense 7B-class model" text above was true until then.*
  *Correction 2026-12-10: state of campaign 3. Subjects: Yi-1.5-6B-Chat, Llama-2-7b-chat, DeepSeek-LLM-7B-chat. Last device round R81 (2026-12-08); device rounds are held by the owner. The GPU lane was reopened as the base on 2026-12-08 (whole SoC + width-2 lookahead). Latest research: memo-20 (2026-12-09). Best exact stack X1s cool 11.68 / 10.80 / 10.87 tok/s; only X4 (with F) reaches 12 on all three, from a cool start; at the 2,150 MHz state nothing reaches 12 on all three (all *estimated*). Owner decisions 1 to 7 of memo-20 section 7 are open. The authoritative state is [campaigns/03-dense15-5pct/STATUS.md](campaigns/03-dense15-5pct/STATUS.md).*
  *Correction 2026-12-17: the 2026-12-10 note above is out of date. The draft family is set aside (owner, 2026-12-13); the main line is B16, a column-sparse GPU lane (memo-23 to memo-25; Z5 16.22 / 12.78 / 12.50 tok/s at 2,150, *estimated*). Last device round R83 (2026-12-16): token-1 and clock pass, GPU strip-kernel blocks void (kernel ~180x slower than rows). Next: fix the kernel on the host, then pre-register R84. Read STATUS.md for the current state.*
  *Correction 2026-12-25: the 2026-12-17 note above is out of date. Column skipping is closed on CPU and GPU (R84, R86, R87); draft-type methods are back in scope for research (owner, 2026-12-25). The goal stays 12 (owner). Last device round R88 (flag joins 56.6 us pass). Best measured decode 7.55 / 6.44 / 6.53 tok/s (R86). Next: R89, the CPU + GPU lane in real decode (`prereg/R89-lane-decode-flag-joins.md`). Read STATUS.md for the current state.*

## Reading order (about 30 minutes)

1. [campaigns/02-25toks-5pct/STATUS.md](campaigns/02-25toks-5pct/STATUS.md): state, decisions, next actions.
   *Correction 2026-12-10: since campaign 2's closure (2026-11-21), read [campaigns/03-dense15-5pct/STATUS.md](campaigns/03-dense15-5pct/STATUS.md) first.*
2. [campaigns/COMMON_RULES.md](campaigns/COMMON_RULES.md): the rules that bind every campaign.
3. [campaigns/02-25toks-5pct/CAMPAIGN.md](campaigns/02-25toks-5pct/CAMPAIGN.md), [feasibility.md](campaigns/02-25toks-5pct/feasibility.md),
   [candidates.md](campaigns/02-25toks-5pct/candidates.md), [knowledge.md](campaigns/02-25toks-5pct/knowledge.md).
4. When you need detail: [docs/overview.md](docs/overview.md), [docs/levers.md](docs/levers.md),
   [docs/negative-results.md](docs/negative-results.md), [docs/runtime-knobs.md](docs/runtime-knobs.md),
   [reports/README.md](reports/README.md) (index of R1 to R49), [RULES.md](RULES.md) (campaign 1's full rules).

## Rules you must keep (short form; the full text is in the files above)

- **Two purposes (owner, 2026-11-14).** Campaign 2 is about speed **and** about trust: many models are tested so
  that a finding is known to generalise. Every model of the set stays a full subject; kits, patches and parsers
  are model-generic; each lever is measured on at least two models in the same session and reported per model,
  with what generalised and what did not. A slower model is a result to report, not a reason to drop it; only
  the owner removes a model from the set.
- **A numerics rule that behaves differently in batched prefill and in single-token decode** (for example a skip
  rule that depends on batch size) must stay inside the budget at both `-b 512` and `-ub 1` (owner agreed,
  2026-11-14).
- **Start from Vollie 1 (owner, 2026-11-14).** Campaign 2 is a follow-up of campaign 1. Every kit, lever and
  prediction begins with campaign 1's shipped state (its runtime patch, its app, kit r16's run protocol and gate,
  the R-log's lessons on residency, heat and clock) and is expressed as a change to it; new numbers are compared
  with campaign 1's reports under the same phone state before any conclusion. Copy from the sibling `vollie`
  folder, never modify it. (Session 3 first rebuilt things from a stock base and paid for it: memo-16.)

- **The served model file is frozen.** Speed comes from the runtime. A different file or model is proposed to the
  owner first.
- **Budgets are written before results and never move afterwards.** Campaign 2: PPL ≤ stock served PPL × 1.05,
  one budget for everything that changes numerics; hard ceiling F16 × 1.20.
- **Label every number:** *device* (measured on the phone), *host* (laptop, relative only), *estimated*
  (arithmetic). Never present a host number or an estimate as a phone number, and never invent a measurement.
- **Predict first.** Prediction, pass rule and kill rule go into `campaigns/02-25toks-5pct/prereg/` and are
  committed (and tagged `prereg-R<n>`) before any device run. Misses are scored as written.
- **Every runtime change is bit-identical unless declared a numerics change**, checked with `llama-perplexity`
  per-chunk values at `-ub 1`, `-ub 32` and `-b 512`, and is off unless switched on by an environment variable.
- **Fix it in the runtime, never in the user's phone.**
- If the goal looks out of reach, say so with numbers. Do not bend a rule to make a number pass.
- Results are appended; history is not rewritten. Corrections are dated notes.
- R-numbers continue from campaign 1: the first entry of campaign 2 is **R50**.

## Who does what

- **The owner** runs everything that needs hardware: phone benchmarks (the app's research kit, device JSON back into
  `reports/device/`) and full-set perplexity runs on the owner's laptop (Apple M4). Ask for them with exact
  commands and the pre-registration commit to run against.
- **Kit APKs (owner, 2026-11-16):** upload each kit to the private Hugging Face repo `HoeioUser/vollie-kits` as
  `r<n>/<apk>`, `r<n>/BUILD-r<n>.txt`, `r<n>/SHA256SUMS`, after the pre-registration is pushed; the owner
  downloads it there. The write token is given by the owner per session; never write it into a file.
- **Kit buttons (owner, 2026-12-23):** from the kit after r51, the research page shows only the button(s) the owner must
  press for that round (old rounds' run buttons are removed), and the label carries the round's final R-number.
- **You** do research, plans, pre-registrations, patch and kernel code, scripts, parsers, analysis, and keep the
  repository current. You cannot measure speed yourself.
- The owner writes to you in Korean; reply in Korean. Repository documents are in English.

## The team (subagents)

The work is done by five subagents defined in `.claude/agents/`. The main session acts as the lead and delegates.

| agent | role | model (pinned) |
|---|---|---|
| clyde | lead: plans, pre-registrations, verdicts, talks to the owner | `claude-opus-5-6` |
| bonnie | research: sources, memos, lever pricing, prediction bands | `claude-opus-5-6` |
| ebony | research (Bonnie's peer): recent papers, other runtimes, new ideas; reviews Bonnie's pricing | `claude-opus-5-6` |
| tom | code: patches, kernels, scripts, host checks | `claude-opus-5-6` |
| annie | git and books: commits, ledger, links, number audits | `claude-opus-5-6` |

- Models are pinned by full ID so that a round can be reproduced. Do not use aliases. Record the IDs used in each
  pre-registration (field "Agent models").
- Before the first round, check that each agent really runs on its pinned model (the environment variable
  `CLAUDE_CODE_SUBAGENT_MODEL` overrides the `model` field when set; leave it unset).
- Owner, 2026-11-16: Bonnie runs on `claude-fable-5-2` (research is the hardest pricing work); the lead (clyde and
  the main session) runs on `claude-opus-5-5`.
- Owner, 2026-12-23: the lead (clyde and the main session) now runs on `claude-opus-5-6`. The other pins are unchanged.
- Owner, 2026-12-26: all five agents run on `claude-opus-5-6`, and the researchers talk to each other directly while they work (each agent has the `SendMessage` tool). This replaces the earlier pins; older pre-registrations and memos keep the IDs they were made with.
- Owner, 2026-11-18: Ebony added (`claude-fable-5-2`). Bonnie and Ebony research jointly; each joint round ends
  in a memo with a test list and a try list, which the lead hands to Tom. Annie records every hand-off and result
  in git (commits, memo index, results.csv, STATUS log).
- Owner, 2026-11-23: the researchers never stop ("각 연구자들이 어떠한 상황에서도 연구를 멈추지 않게 해주세요. 끊임없이 연구해야
  합니다"). When Bonnie or Ebony finishes, the lead hands over the next item in the same turn; every research brief ends
  with a ranked "next questions" list and the researcher continues with the top one. Device rules are unchanged.
  *Correction 2026-11-26 (owner): "자동으로 계속하는 것 이전의 연구 방법으로 돌아가세요. 비용이 너무 듭니다." The 2026-11-23 rule is
  withdrawn: no keep-alive task, no automatic re-tasking. Research runs as before 2026-11-23: the lead starts a joint round
  (Bonnie + Ebony, one memo with a test list and a try list) only when a question is open in STATUS, hands the lists to
  Tom, and stops. A finished researcher is not relaunched by default; the "next questions" list is input to the lead's
  plan, not a queue. The hourly keep-alive task is disabled.*

## Working in the repository

- Commit and push directly to `main`; no PR is needed (owner, 2026-11-13; before that: branch and PR). Do not
  rewrite pushed history and do not push tags.
- Commit messages end with the attribution lines the session's system reminder gives you.
- **End every session by updating [STATUS.md](campaigns/02-25toks-5pct/STATUS.md)**: what was done, what was decided,
  what is open, the next actions, and the session log line. That is how the next session continues.
- Do not move or rename files of campaign 1. Add new files.
- `patches/llama.cpp/0001-cpu-runtime.patch` (5,699 lines, base `620d2225c`) is not edited; new work goes into a
  new series (see CAMPAIGN.md).
- Private paths do not go into tracked files. The owner's developer e-mail (woobin3069@gmail.com) may appear in
  tracked files (owner, 2026-11-17).

## Environment notes (observed 2026-11-12; they may differ in your session)

- **Added 2026-11-13:** a session can also run directly on the owner's laptop (Apple M4 Pro, Remote Control). Then
  the cloud limits below do not apply: Hugging Face is reachable, repository tools run, and with the owner's
  permission the lead runs host perplexity itself (label *host*). Check which case you are in first
  (`sysctl -n machdep.cpu.brand_string`); do not assume. Phone runs are always the owner's.

- Reading a public repository needs no attachment; pushing needs the repository attached with push access.
- Pushing **tags** was refused (HTTP 403) from the cloud session, and the GitHub GraphQL API is blocked (use the REST
  API). The owner creates tags. *Correction 2026-11-18: `goal1-final` (at `686f17d`) and `prereg-R51` to `prereg-R66` (except R57 and R59, which have no pre-registration file) now exist, created by the owner on 2026-11-18 on the commits that first added each pre-registration; new `prereg-R<n>` tags are still the owner's to create.*
- Running repository scripts (for example `tools/research_parse.py`) was blocked by the session's safety classifier
  as external code. Reading the data with your own short code worked; ask the owner to run repository tools.
- The cloud workspace reaches only allowlisted hosts. Large model downloads (GGUF, F16) and full wikitext-2
  perplexity runs belong on the owner's laptop. Do not claim to have run them.
- Check with a web search before stating anything about the current state of models or llama.cpp support; the
  candidate list in `candidates.md` is dated.
