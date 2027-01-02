# Campaign 3 status

**State (2026-11-18): planning.** Terms set by the owner (CAMPAIGN.md). Campaign 2 is finished first: the owner sends
R68's reports, the lead scores them and closes campaign 2.

*Note 2026-11-21: Amendment 1 (owner): goal 12 tok/s on each of three dense 7B-class models from different
families, all three must pass; subjects are reselected (memo-06). The state line above is superseded by this note.*

## Next actions

**From 2026-11-21 (Amendment 1), first:** joint round 4, memo-06: Bonnie builds and prices the candidate pool,
Ebony scouts new levers for 12 tok/s and challenges Bonnie's pricing, Tom readies model-generic host screens and runs
them on the pool, Clyde re-plans rounds and kill lines at 12 tok/s, Annie keeps the books. The lead chooses three
subjects plus two reserves by memo-06 section 1 (owner delegated: "proceed without asking"). R69 (model-independent
probe) is still the next device round. The items below are from before the amendment.

**State at end of session 5 (2026-11-21):** memo-06 sections 2 to 6 filled. Provisional subjects (section 6):
Yi-1.5-6B-Chat, ChatGLM3-6B, DeepSeek-LLM-7B-chat; reserves Llama-2-7b-chat, Granite-7b-instruct. No candidate is
priced at 12 tok/s (*estimated*); Clyde's P(all three) 0.05 to 0.15, Ebony's at most 0.02 (judgements).
R69 amendment 1 committed before any R69 data (owner to tag). Next:
1. Owner frees laptop disk (about 0.2 GB free, swap full; about 16 GB per model needed). Then Tom runs H3 and
   Q4_0-vs-F16 on the five, and finishes Ebony T1 (Qwen2.5, `-ub 1`); the lead settles slot 3 and freezes.
2. Owner runs R69 (kit r29).
3. Lead's provisional answers to (a) to (d) are in memo-06 section 5, pending owner confirmation.


*Note 2026-11-21: campaign 2 is closed (owner, 2026-11-21). R69 can run (probe kit r29 is uploaded), and owner questions (a) to (d) below are due now.*

*Note 2026-11-20: kit r30 is campaign 2's one-app R68 re-run (R71); campaign 3's next kit after r29 is r31, not r30.* *Note 2026-11-21: r31 is also campaign 2's (R71 amendment 1); campaign 3's next kit is r32.*

1. R69 (device probe: read rate, compute ceiling, residency, GPU headroom) is pre-registered
   (prereg/R69-probe-read-rate-capacity-gpu-device.md; probe patch patches/llama.cpp-c3/0001-probe.patch, app patch
   patches/app-c3/0001-kit-r29-probe.patch). Next: the owner creates tag `prereg-R69`; the lead uploads probe kit r29
   to `HoeioUser/vollie-kits` as `r29/`; the owner runs it after R68's reports are in and campaign 2 is closed.
2. Tom's host tests H1, H3, H6, H7 are done (memo-02, including section 8). Element column sparsity stays open; the
   phone's read rate (R69) decides.
3. Round 2 (memo-03) is done; memo-04-work holds Bonnie's bands and Ebony's block-sparsity draft.
4. R69 is uploaded to HF `r29/` as `vollie-c3-probe-r29.apk` (sha 02736b56...). The kit after R69 carries D1 to D3 and E5
   from memo-05 section 4. Owner questions (a) to (c) from memo-05 section 3.5 are asked after the R68 report.
5. The kit after R69 has its runtime ready as `patches/llama.cpp-c3/0002-d-rows.patch` (sha256 d9d6cdd5...): D2 kernel
   rows K1/Y1b/short-row skip, D3 lmk/zram/PSI header. Identity (*host*): with the knob unset, per-chunk PPL equals
   stock at `-b 512`, `-ub 32` and `-ub 1` on Mistral. The kit still lacks an r30 app patch, which waits for R69's
   outcome. D1 (design in `patches/app-c3/README.md`) lacks chosen served campaign-3 Q4_0 files: proposal to the
   owner, which file per model, URL and sha256 (the Qwen2.5 lab file is a two-part split).

## Current state and next actions (appended 2026-11-22, end of day; supersedes the blocks above where they differ)

*Added by Annie from git (`787b651..55453a7`); the earlier blocks stay as history.*

**State.** S3 freeze is running on the owner's laptop since 2026-11-22 22:46 (`tools/c3_freeze.sh`, one subject per call, in the order
Yi, Llama-2, DeepSeek; DeepSeek is served unmodified, owner 2026-11-22, no BOS change). **Device rounds are held by the owner:**
R73 does not run until there is a real breakthrough; a device test is proposed only for a lever whose progress is certain on host
evidence, named in its pre-registration. Host research, host checks and the freeze continue. Served files may go to the public HF
repo `HoeioUser/vollie3` after the freeze checks pass and when a round needs them.

**Where the numbers stand (all *estimated* from *device* inputs, or researcher judgement).** R72 K0: 6.81 / 5.88 / 5.84 tok/s
(Yi / Llama-2 / DeepSeek), gaps +60.4 / +82.3 / +83.3 ms to the 79.2 ms printed for 12 tok/s. Every priced route is closed or below 12.
Best priced stacks: memo-10 9.8 / 9.5 / 9.3 tok/s (Ebony's inputs 9.3 / 9.0 / 8.8); memo-09's 11.7 / 10.6 / 10.6 needs a GPU kernel
that does not exist and a trained head whose measured top-1 is below the value assumed (memo-10), so about 9 to 10 is the range.
P(all three at 12): about 0.002 to 0.003 (judgement: memo-09 Ebony 0.003, memo-10 Bonnie 0.002, memo-11 Bonnie 0.005,
memo-11 Ebony 0.002 to 0.003).

**Closed levers (with source).**
- K1m / k1m4 (R72, L1x 0.983); K1 parked on all three subjects as built (R72).
- Lever M (trained guess head) as written: top-1 Yi 0.379, Llama-2 0.497 against the 0.50 line (*host*, memo-09-work/tom-head.md).
  The head is still the best single guess source measured (tokens per pass 1.33 and 1.45, *host*); allowed by owner 2026-11-22.
- Retrieval store of the model's own outputs (memo-11 exotic, *host* data); layer-skip self-speculation (memo-11 exotic, by price).
- LUT kernels and runtime re-encode of the frozen weights (U2, *host*, contended: faithful 2-bit k 0.84 to 0.96, 3-bit 1.21 to 1.34
  against the k <= 0.5 that memo-11 bytes requires; A78 issue count agrees, *estimated*).
- Skipping and low-rank (layer skip, FFN skip, dynamic depth, low rank: at most 3 to 5 % of bytes inside the budget, memo-11 bytes).
- A55 lane and the CPU-alone bus lift (memo-11 exotic; a single processor stays near 0.6 of nominal bandwidth).
- Wider verify trees: width 2 is best on all three, no width reaches 12 (memo-10).

**Open.**
- GPU lane (R72 joint reading: a perfect lane on stock bytes 11.3 / 10.5 / 10.0 tok/s, *estimated*). The unknown only the phone can
  answer is the Adreno Q4_0 gemv rate; the upstream kernel cross-compiles for arm64 at our base (*host*, not run anywhere), the x3
  probe is a design only (memo-09-work/tom-host.md), kill at g < 7 GB/s (R72 result). Held until the owner allows a device round.
- Prefix-exit ring (memo-11 exotic, test E-T3, host): beats the head only if top-1 gains 0.07 or more; cannot reach 12 alone.

**Next actions.**
1. Let the S3 freeze finish (about 12 to 21 h serial, *estimated*, memo-10-work/clyde-freeze.md); record the results when the logs arrive.
2. Host test E-T3 and remaining host tests from memo-11; no device request until a breakthrough.
3. ~~Owner to tag `prereg-R72`~~ *Correction 2026-11-22 (lead): done; `prereg-R72` (364c438) and `prereg-R72-amendment-1` (dc19d32) exist on the remote, created by the owner and checked by the lead.*
4. The R73 plan stays a draft (memo-10-work/clyde-r73-plan.md).

## Current state and next actions (appended 2026-11-23; supersedes the blocks above where they differ)

**S3 freeze done** (*host*, full wikitext-2, `tools/c3_freeze.sh`; re-made Q4_0 byte-identical to the kept file on all three):
Yi 8.3875 (F16 8.1773, served/F16 1.0257), Llama-2 7.7435 (7.4932, 1.0334), DeepSeek 8.7311 (8.4115, 1.0380) at `-b 512`;
`-ub 1` within 0.03 %; all inside budget and ceiling. Rows in results.csv.

**R74 scored** (reports/R74-result.md; JSON `384bc4b5…`): no void. Rules 1 to 4 pass on all three, so the **GPU lane is OPEN**
(host numerics check and lane design only, not a device go). *Device*: all four upstream kernels built and passed identity;
g_cold 17.53 / 18.33 / 18.33 GB/s; CPU+GPU 1.611x (41.3 GB/s); dispatch overhead 452 µs per round trip (3x the centre).
*Estimated*: P_G 7.86 / 7.39 / 7.30 tok/s, centre stack 9.55 / 9.50 / 9.26; at zero dispatch 12.23 / 11.87 / 11.44.
Campaign verdict unchanged (12 on all three out of reach by priced levers); the binding cost is now the join, not g.
Conditions: cool start not met (campaign 2's T-A cap probe ran until 18 s before R74; its JSON is filed as descriptive),
x3b and x3r gates timed out. Owner to confirm the r34 APK sha256.

**Next actions.**
1. Tom: host numerics check of the lane (half-precision `(q - 8) x d` emulated in the CPU backend behind a knob, per-chunk PPL
   at `-b 512` and `-ub 1` on two subjects); the `loadlog` text.
2. Bonnie and Ebony: price a lane design with joins cut or overlapped (async queue, one host wait per token, event polling);
   the line to beat is about 20 µs per join at 64 joins.
3. Device rounds stay held (R73 included); a lane device test needs its own pre-registration and the owner's permission.

## Hand-offs and open items (appended 2026-11-23 by Annie from git `cd5660d..2517042`; supersedes the "Next actions" above where they differ)

*Corrections to the block above: "Owner to confirm the r34 APK sha256" is done (`70adc9b`, owner confirmed `2b0a2929…81de`; the APK void is not triggered). Bonnie and Ebony's join pricing (action 2) is done as work files (`8bbabb7`). Annie's number audit of R74 (2026-11-23): every number reproduces from the raw JSON and the scripts; one K0-basis note appended to R74-result.md.*

**Hand-offs recorded from git today (all 2026-11-23).**
- `cd5660d` (lead): R74 scored, GPU lane OPEN on all three (*device*: g_cold 17.53 / 18.33 / 18.33 GB/s, CPU+GPU 1.611x, dispatch 452 us); P_G 7.86 / 7.39 / 7.30 tok/s and centre stack 9.55 / 9.50 / 9.26 (*estimated*); verdict unchanged. S3 freeze results recorded (*host*, all inside budget).
- `70adc9b` (owner via lead): the r34 APK sha256 matched; dated note in R74-result.md.
- `8bbabb7` (Bonnie, Ebony): memo-12 work files. Bonnie: the 452 us is 43 % host driver, 44 % submit-to-start, 13 % rest; 4 forced joins per layer; no design reaches 12 on Llama-2 or DeepSeek, Yi only at 33 us per join or less (*estimated*). Ebony: launch cost, not wait; level stacking; device cells X4-a to X4-f. Work files, not a verdict.
- `2517042` (owner decision, recorded in CAMPAIGN.md): owner: "I allow the measurement attempt" (translated from Korean); the X4 GPU join probe may run on the phone as a second exception to the device hold: **R75**, kit r35. No model loaded. R73 stays reserved.

**Open hand-offs (running or waiting; nothing below is finished).**
1. Tom (numerics check, patch 0006): half-precision `(q - 8) x d` emulation in the CPU backend behind a knob, per-chunk PPL at `-b 512` and `-ub 1` on two subjects, plus the `loadlog` text. Running; report to `reports/memo-12-work/tom-numerics.md`.
2. Tom, second instance (kit r35: runtime patch 0007 and app patch 0005): builds the X4 probe kit. Running; report to `reports/memo-12-work/tom-r35-build.md`.
3. Lead: pre-registration of R75 after the r35 build (prediction, pass and kill rules, commit, then the owner tags `prereg-R75`).
4. Owner: gives the Hugging Face write token for the `r35/` upload to `HoeioUser/vollie-kits` (not stored in any file). Then runs R75 with a **true 30 minute cool start and no other probe first** (R74's cool start was spoiled by campaign 2's cap probe 18 s before).

Device rounds otherwise stay held; R75 is the owner's exception. Nothing in R75 is measured yet.

## Open owner decisions

Collected here; the owner asked not to be asked until the R68 JSON arrives.

- Gemma 4 E4B as a subject. **Answered 2026-11-19: no.** Owner: "it is hard to see it as 'dense 7B-class'. In compute and intelligence it is about a 4.5B dense model; in storage and memory, about an 8B model." Consequences in the session log.
- RWKV-7 G1 as a subject (memo-02 host screen: 90.5 % exact zeros, *host*, so the question is worth asking). **Answered 2026-11-19: no.** Owner: "There is no need to include RWKV-7 G1; the subject models and their reserves are enough."
- Calibration-derived tables as runtime (the lead's provisional answer: yes). **Answered 2026-11-19.** Owner: "Treat them as data read at runtime, but manage them as derived artifacts attached to the weights, not as code." Lead's reading is recorded in CAMPAIGN.md under the terms table (sidecar file, generated by a committed script, sha256 of model and table, runtime refuses a mismatch, sha256s in every pre-registration, own PPL check at `-b 512` and `-ub 1`, served file unchanged).

**Open, to be asked after the R68 report** (memo-05 §3.5 and the D1 design):
- (a) Is a phone-built, sha-keyed kernel-layout side file (Y1a) a weight-derived artifact, like the calibration tables?
- (b) Is twice the storage per model acceptable for it?
- (c) Does the answer also cover non-stock layouts (a column-major copy, a 1-bit proxy file)?
- (d) The campaign-3 served Q4_0 file per subject model (source, URL, sha256; the lab's Qwen2.5 file is a two-part split).

*Note 2026-11-19: until (a) to (d) were added, this section read "No owner decisions are open now."*

**Answered:**
- Does Google's QAT file of Gemma 4 E4B count as stock weights? **Answered 2026-11-19.** Owner: "Only unquantized QAT checkpoints count as stock weights." Lead's reading: a publisher's unquantized QAT checkpoint (for example Google's Gemma QAT release in BF16/F16) is stock weights for campaign 3; pre-quantized QAT files (such as a publisher's Q4_0 GGUF) are not. The served file is quantized by us from the unquantized QAT checkpoint and frozen as usual; stock PPL and F16 PPL are measured on that checkpoint. Whether Gemma 4 E4B counts as "dense 7B-class" is still open with the owner.

## Session log

| date | session | what |
|---|---|---|
| 2026-11-18 | 4 (continued) | Owner sets campaign 3: dense 7B-class, 15 tok/s (first 20, lowered after the lead's arithmetic), file not changed but used freely (dense as MoE allowed), served quantisation free inside the budget, +5 % budget, F16 × 1.20 ceiling, campaigns 1-2 as the base. Lead's model definition accepted. Planning files created. |
| 2026-11-18 | 4 (continued) | memo-01 verdict: 15 tok/s on a 7.1 B+ dense body is out of reach with every priced method, P < 0.05 (*estimated*). Best priced combination is 5 to 9 tok/s (*estimated*). The Gemma 4 E4B opening is 7.5 to 14 tok/s (*estimated*). The goal stays at 15 and is not raised. Research continues. |
| 2026-11-18 | 4 (continued) | memo-03 — no path reaches 15. Strict dense best about 12 tok/s, E4B 12.7 to 13.8 at its ceilings (*estimated*). The GPU and Hexagon paths are closed in their stock form. CPU+GPU split and multi-stream GEMV are ranked first. Device probe set P1, P2, X1, X2 is planned for the next phone window. The H6 kill line depends on the measured read rate. |
| 2026-11-19 | 4 (continued) | memo-02 host screens (*host*): column input sparsity is open on both models (Mistral 40 %, Qwen2.5 35 % inside the margin at both settings). The exact column kernel costs 2.6x sdot per touched weight on the host, so the phone's read rate decides. Sublayer skip and per-token FFN skip are closed on both. RWKV-7 has 90.5 % exact zeros, so the owner question is worth asking. Q4_0 is within 1.02 to 1.04 of Q8_0. The probe kit design was approved by the lead and is being built. The lead's block-granular sparsity idea (H3b/H6b) is handed to Tom. |
| 2026-11-19 | 4 (continued) | Owner, 2026-11-19: "Only unquantized QAT checkpoints count as stock weights." Lead's reading: a publisher's unquantized QAT checkpoint (for example Google's Gemma QAT release in BF16/F16) is stock weights for campaign 3; pre-quantized QAT files (such as a publisher's Q4_0 GGUF) are not. The served file is quantized by us from the unquantized QAT checkpoint and frozen as usual; stock PPL and F16 PPL are measured on that checkpoint. Whether Gemma 4 E4B counts as "dense 7B-class" is still open with the owner. |
| 2026-11-19 | 4 (continued) | Owner rules Gemma 4 E4B out as a subject: "it is hard to see it as 'dense 7B-class'. In compute and intelligence it is about a 4.5B dense model; in storage and memory, about an 8B model." Lead's consequence: the subjects are Mistral-7B-Instruct-v0.3 and Qwen2.5-7B-Instruct, with reserves Llama-3.1-8B and Yi-1.5-6B. The memo-01 and memo-03 "opening" (E4B) is closed. RWKV-7 G1 is still open. The strict-dense estimates stay at <= about 12 tok/s (*estimated*, memo-03). |
| 2026-11-19 | 4 (continued) | Owner rules RWKV-7 G1 out as a subject: "There is no need to include RWKV-7 G1; the subject models and their reserves are enough." The subject set is fixed: Mistral-7B-Instruct-v0.3 and Qwen2.5-7B-Instruct, with reserves Llama-3.1-8B and Yi-1.5-6B. The only open owner item left is calibration tables as runtime (the lead's provisional yes). |
| 2026-11-19 | 4 (continued) | Owner decides calibration-derived tables (thresholds, hot-first orders) are data read at runtime but managed as derived artifacts attached to the weights, not as code. Lead's reading recorded in CAMPAIGN.md: sidecar file; committed generator script, served file and wikitext-2 train named in the header; model sha256 and own sha256 recorded; runtime refuses a model-sha mismatch; table sha256 listed next to the model's in every pre-registration; a new table needs its own PPL check at `-b 512` and `-ub 1`; served file unchanged. No owner decisions are open now. |
| 2026-11-19 | 4 (continued) | memo-02 section 8 (*host*): block sparsity is closed as a speed lever on both models (down-only frontier 9 to 10 % of blocks, about 2.5 % of the bytes); the block-major skip-list kernel costs 0.93x per touched weight and is bit-identical; element column sparsity stays open. R69 pre-registered (probe kit r29; probe patch sha256 ac5c7057..., app patch a1c51b22...); kit upload follows, owner runs it after R68. |
| 2026-11-19 | 4 (continued) | memo-05 *host* results: K1 at TR 128 is bit-identical, k 1.53 to 1.64, open pending phone D2. Y1b is bit-identical, hot 1.47 to 1.51, cold about 2.1 on down. Y1c is not bit-identical; the PPL delta is ±0.02 %. Closed: K2, H5 as a residency lever, gate rule, K1 at TR 512. Row skip is parked. E1: down-only 60 % fits, 70 % does not. The goal is unchanged. |
| 2026-11-19 | 4 (continued) | Runtime patch 0002-d-rows (sha256 d9d6cdd5...) committed for the kit after R69: D2 kernel rows (K1, Y1b, short-row skip) and D3 lmk/zram/PSI header; D1 design in patches/app-c3/README.md. Knob unset equals stock per-chunk PPL at `-b 512`, `-ub 32`, `-ub 1` on Mistral (*host*). No r30 app patch yet (waits for R69). Owner decision (d), the served file per model, added. |
| 2026-11-21 | 5 | Owner Amendment 1: goal 12 tok/s (was 15), exactly three dense 7B-class models of different families on the same phone, campaign goal met only if all three pass; subjects reselected. Lead wrote memo-06 section 1 (selection rule) before any pricing and started joint round 4 (Bonnie, Ebony, Tom, Clyde, Annie). CAMPAIGN.md stale campaign-2 sentence corrected. |
| 2026-11-21 | 5 (hand-offs) | Joint round 4 hand-offs recorded (all open, nothing measured): Bonnie, candidate pool and pricing, memo-06-work/bonnie-pool.md; Ebony, new levers for 12 tok/s and challenge of Bonnie's pricing, memo-06-work/ebony-levers.md; Tom, model-generic host screens on the pool (*host*), memo-06-work/tom-screens.md; Clyde, re-plan of rounds and kill lines at 12 tok/s and a possible R69-amendment-1.md, memo-06-work/clyde-replan.md. |
| 2026-11-21 | 5 (clyde) | memo-06 §5 re-plan at 12 tok/s (*estimated*; work file memo-06-work/clyde-replan.md): 12 needs bytes/token ≤ r × 75 ms (1.81 GB at r 24) **and** touched weights × k ≤ about 5.4 G Q4_0 weights at R69's central c_b 40.4, so every 6.0 to 8.5 B dense body is compute-bound below 12 at stock Q4_0 cost (about 9.5 tok/s at 7.0 B multiplied); the reaching corner needs a 3.1 to 3.7 bpw file inside F16 × 1.20 and C, column sparsity d about 0.60 with a low-bit exact kernel at k ≤ 1.3 to 1.5, and r ≥ about 20 to 28 or extra compute; lead's prior P(all three) 0.05 to 0.15. Rounds S0 to S6 with kill lines K0, K-type, K-F, K1 and go/claim at 12. prereg/R69-amendment-1.md written before any R69 data (Rules A to C and §6 adapted to three unchosen subjects; nothing measured or predicted changes). Owner questions (a) to (d): lead's provisional answers yes / yes / yes (proxy least certain) / superseded (we quantise from publisher BF16), to be confirmed by the owner. |
| 2026-11-21 | 5 | Joint round 4 done: Bonnie pool (28 eligible, 22 families), Ebony scout and challenge, Tom model-generic tools (olmo2 post-norm bug fixed) and T1 four-row groups on Mistral (*host*, -b 512: about 30 % file order, 33 to 35 % clustered inside +4.5 %), Clyde re-plan and R69 amendment 1. Lead's provisional subjects Yi-1.5-6B, ChatGLM3-6B, DeepSeek-LLM-7B; reserves Llama-2-7B, Granite-7B. Screens blocked by laptop disk. |
| 2026-11-22 | 5 | Joint round 5 (memo-07 work): Tom's final screens (*host*, 40 chunks; frontiers Yi 40 %, ChatGLM3/DeepSeek/Llama-2 20 %, Granite 15 %; Q4_0/F16 1.01 to 1.04). Bonnie re-rank with measured s: Yi, Mistral, (ChatGLM3, eligibility in doubt: stock PPL 33.0 unexplained), Qwen2.5, Llama-2, DeepSeek, Granite. Ebony: only Yi has a priced cell at 12 (needs r >= 31 to 32); no second model at r <= 35; recommends reporting the three-model goal as out of reach by priced levers. Lead asked the owner about ChatGLM3 (verify with publisher code, or drop). |
| 2026-11-22 | 5 | Owner: ChatGLM3 excluded; the three models come first. Subject 1 Yi-1.5-6B fixed; slots 2-3 from Mistral, Qwen2.5, Llama-2, DeepSeek after Tom's k,v-dense 35-45 % cells (lost in a container restart, re-run) and Bonnie's re-price. |
| 2026-11-22 | 5 | Subjects fixed (memo-06 §6): Yi-1.5-6B, Mistral-7B-v0.3, DeepSeek-LLM-7B; reserves Llama-2-7B, Qwen2.5-7B. Criterion-1 gaps among Llama-2, DeepSeek, Mistral read as a tie (lead judgement, after prices), broken by criterion 2. k,v-dense rule: Llama-2 and DeepSeek 40 % inside budget (*host*). Next: S3 freeze of the three served files on the laptop (DeepSeek with BOS), R69 on the phone. |
| 2026-11-22 | 5 | Correction after Ebony's challenge: post-hoc tie reading withdrawn; criterion 1 as written gives subjects Yi-1.5-6B, Llama-2-7B, DeepSeek-LLM-7B; reserves Mistral, Qwen2.5. Before freeze: DeepSeek 40 % k,v-dense re-run with BOS (Tom). |
| 2026-11-22 | 5 (clyde) | R72 plan drafted (reports/memo-08-work/clyde-r72-plan.md; not a prereg, bands from memo-08): device round with no model, kit r32, blocks A anchors, D2s K1 at subject shapes (4096/11008, keep 0.58/0.60/0.65, A78 and X1), T token-shaped layer sweep per subject at 3 and 4 big cores (stock vs k,v-dense K1 rule, ABBA, ggml-graph tie cell), G per-type gemv incl. all-threads-at-once hot ceiling, B barriers, H Q6_K head; draft rules for K1, 4th core, K0 update, K-type. S3 freeze list: Q4_0 candidates with sha256 (DeepSeek BOS file f195d24f..., one metadata byte, lead decision to confirm), F16 re-make + requant sha check, full-set -b 512 and -ub 1 commands. |
| 2026-11-22 | 5 (clyde) | R69 scoring prepared before data: reports/memo-08-work/clyde-r69-scoring.md (parser output → original rules and amendment 1, voids, B12/W12 lines) and clyde_r69_score.py (self-test passes). Found before data: kit r29 runs P2col at keep 0.60 cold only (prereg §1 lists 1.0/0.65/0.60 hot and cold), so Rule A at d 0.65 and for Llama-2/DeepSeek (k,v-dense, d 0.666) is "not scored from R69"; the X2 `-cl-opt-disable` retry is not in the build; P2hot bands are cycles while the probe prints ns (converted with each cell's clock). Known limit of P1 (Bonnie, bonnie-path.md §C): it measures file-backed mapped capacity, while the repacked body is anonymous memory; recorded as a limit, not a change to R69. **Install state (owner, 2026-11-22):** kit r29 installed fresh (r31, versionCode 31, uninstalled because r29's versionCode 29 cannot install over it; app data wiped; OLMoE re-downloaded). R69's text states versionCode 29 and the same package and certificate as r28, and no install state; device conditions (power saving off, charger out, deep-sleeping list recorded, no model loaded) are unaffected. Lead: not a deviation from R69's written conditions; recorded as a session fact and stated in the result. Possible effects to check in the JSON: `free_start` and P1's `free_gb` (the model download reduces free storage for the 4.6 GB scratch step; a step that cannot be written is "not measured") and a cold page cache (P2/X1 run on anonymous arenas, so unaffected). |
| 2026-11-22 | 5 | Joint round 6 (memo-08 work) closed on the host side: Bonnie gap ledger and stacks, Ebony paths, both P(all three at 12) about 0.005 to 0.01 with the residency gate; K1m byte-identical, A78 floor k 1.54 (3-core 1.36) *estimated*; full-set Llama-2 +3.40 %, DeepSeek-BOS +3.55 % (*host*); per-group levels closed as a general lever; merged R72 bands confirmed by both. R69 scoring sheet ready. Waiting: owner's R69 run (model re-download, about 4 h). Next: R72 pre-registration after R69, kit r32 build (Tom). |
| 2026-11-22 | 5 (clyde) | R69 scored (reports/R69-result.md; JSON `db4985af…`, `2a38091`). No void: APK sha256 02736b56… matches (owner installed lab/dist-c3/vollie-c3-probe-r29.apk; checked by shasum), power saving off, charger out, no block killed. Conditions: gates timed out before p2 and x1, clocks low (1 of 26 cells at full clocks), 6 cells cpu_ok < n, used as written (the scoring sheet's pre-data exclusion of `*` cells withdrawn: it would add a void). *Device*: r 28.56, c_b 24.46 (below r: clock-depressed), C 4.2 GB file-backed, S 1.575, X1 gains 0.92 / 0.86, GPU q4 1.88 GB/s. Verdicts: A KILL for the H6 column kernel (reference d 0.60 and Yi), not scored for Llama-2 and DeepSeek (no 0.65 row in r29); B KILL (R20 closed); C in between, all three Q4_0 files fit file-backed C; D rank 1 open, multi-stream closed. 7 of 16 bands inside, clocks MISS. Ledger (*estimated*): best CPU price 6.8 / 5.9 / 5.9 tok/s (Yi / Llama-2 / DeepSeek) at c_b as written, 10.8 / 9.1 / 8.9 at the pre-registered c; no subject at 12. K1 stays open (not in r29). No c3 results.csv exists, so no row was added. |
| 2026-11-22 | 5 (clyde) | R72 pre-registered (prereg/R72-probe-k1-cores-types-anon-device.md; not committed yet): kit r32 (APK 08a37bd5…a50c), blocks a, l1, l4, l23, l5, l6, l7, x2, anon34, anon42; cool start, power saving off, charger out, list recorded; merged bands of bonnie-path §10.4 as confirmed in ebony-paths §12 plus a new `a` anchor row on R69 run 1; rules: L1x 0.90 / 0.97, L4 kill ≥ 1.00 / open ≤ 0.90 per subject, 4th core 0.95 / 1.00 and L3 < 1.10 with Ebony's pre-emption label, K0 per subject with gap in ms, type filter, anonymous capacity vs 3.36 / 4.02 / 4.01 GB; voids as R69 only. Next: Annie commits and pushes, then upload r32/ to HF, owner runs. |
| 2026-11-22 | 5 (annie) | Books catch-up from git (`18c60e3..37129fc`). Ledger file `results.csv` created for campaign 3 (R69 runs 1 and 2, R72 pending); memo index updated (R69 repeat addendum, memo-08-work, R72). Hand-offs, in order: Tom, kit r32 build (`e8f4a9d`; memo-08-work/tom-r32-build.md; APK 08a37bd5...a50c); Clyde, R72 pre-registration (`364c438`); kit r32 uploaded to HF `HoeioUser/vollie-kits` `r32/` after that commit. Earlier: R69 JSON `2a38091`, scoring `8d4f3e9`, owner's cooled repeat run as descriptive addendum `a364bb5` (run 2: r 31.30, c_b 27.22 GB/s, *device*; run 1 stays scored). |
| 2026-11-22 | 5 (annie) | R72 attempt 1 (kit r32, `5cef0a6`, `device/r72-attempt1-c3probe-r32-2026-11-22T1749.json`): finished in 5 s, no block ran. Cause: kit bug, the `Isolate.run` closure captured unsendable app state (*host* repro in tom-r33-build.md). No data: not scored, not a void (R72 §voids are unchanged), reported as a failed kit run. |
| 2026-11-22 | 5 (annie) | Fix: Tom's kit r33 (app patch 0003; 12 of 13 native libraries byte-identical to r32, only `libapp.so` differs) and `prereg/R72-amendment-1.md` (`dc19d32`) before the r33 upload; APK `vollie-c3-probe-r33.apk` sha256 1917aa4c...db7c uploaded to HF `r33/` on 2026-11-22. R72 run received (`37129fc`, `device/r72-c3probe-r33-2026-11-22T1759.json`, sha256 cbc332dd...; app 1.33.0+33; all ten blocks ran, power saving off, charger out, deep-sleeping list on per commit message). Scoring pending: the lead writes reports/R72-result.md. Open: owner to tag `prereg-R72` (tags are the owner's). |
| 2026-11-22 | 5 (clyde) | R72 scored (reports/R72-result.md; JSON `cbc332dd…`, `37129fc`; kit r33, all ten blocks ran, no void; owner to confirm the r33 APK sha). 14 of 26 bands inside. K1m and k1m4 closed (L1x 0.983). The K1 lever is parked on all three subjects as built (4-7: 0.960 / 0.948 / 0.987), and it is slower than ggml stock on every subject. Fourth core adopted (0.863 / 0.694 / 0.667), with a caveat: the cpu-7-pinned thread ran on small cores in most cells, and the A78 cap was 1,555 to 1,785 MHz in L4. K0 (*estimated*): 6.81 / 5.88 / 5.84 tok/s, gaps +60.4 / +82.3 / +83.3 ms, so out of reach with the K1 family and the 4th core. Type filter: Q4_0 stays. anon34 held, anon42 not: only Yi can hold a repacked body. GPU read sum 46.5 GB/s reproduced; the `x2r` build failed with err -6. Joint reading by Bonnie and Ebony: a perfect GPU lane on stock bytes gives 11.3 / 10.5 / 10.0; P(all three) about 0.001 to 0.01. Next: S3 freeze, then R73 real stock decode on Yi and Llama-2 with placement logging; then a GPU probe with the upstream Adreno Q4_0 gemv (kill at g < 7 GB/s). Not committed. |
| 2026-11-22 | 5 (clyde) | Next steps after R72 prepared (not committed): reports/memo-10-work/clyde-freeze.md and new `tools/c3_freeze.sh` (S3 freeze per subject on the laptop: pinned download into `lab/c3/dl/<m>`, F16 re-made, re-quantised Q4_0 must equal the kept file byte for byte, DeepSeek BOS field, full wikitext-2 PPL F16 `-b 512`, served `-b 512` and `-ub 1`; F16 `-ub 1` optional because the ceiling cannot bind; about 12 to 21 h serial, about 28 GB peak, *estimated*). Trap found: `general.name` comes from the download directory, so the 2026-11-22 DeepSeek re-prep (`deepseek7b-r`) gave a different F16 and Q4_0 than the kept file. reports/memo-10-work/clyde-r73-plan.md: R73 = first stock decode on Yi, Llama-2, DeepSeek (kit r34, 4 threads on 4-7, nCtx 512, ABBA guard 0004 off/on, logging K-a to K-j incl. affinity read-back, caps vs hardware max, thermal, core_ctl, devfreq/THP = T6); draft K0 check ±10 % of 6.90 / 6.21 / 6.22; fixed prompt set adopted (`eval.txt` ff1f32e3…); served files to a new public HF repo `HoeioUser/vollie3` (owner question F3); Rule B reopened with Ebony's joint line in coverage form G = (1 + p) ÷ (c × kB_eff + 1 − c) < 1.05 on any subject, guess source f by max-min (L lives only if device kB_eff ≤ 1.075); M closed as written by T5 (Yi 0.379, Llama-2 0.497 < 0.50). Owner questions F1 (DeepSeek BOS), F2 (F16 `-ub 1` optional), F3 (hosting). |
| 2026-11-22 | 5 (annie) | Books catch-up from git (`787b651..55453a7`): R72 scored (`78a959e`; results.csv row updated from "scoring pending"); memo-09 and Ebony §10 (`0e31a8e`, `568dd5a`); owner decision on trained heads (`ef37c35`); T5/T1/T1b host (`80f993d`); GPU, guard and label host work (`0087ab1`); memo-10 and Ebony review (`ee652e6`, `f20b2dc`); freeze script and R73 plan (`73b1cf9`); owner decisions 2026-11-22 (`7cfb0f9`: DeepSeek unmodified, vollie3 allowed, R73 held); memo-11 bytes (`9c269fa`), exotic (`c8a4c98`); U2 LUT closed (`55453a7`). Memo index extended; new state block above. |
| 2026-11-23 | 6 (clyde) | S3 freeze results recorded (*host*; all three inside budget). R74 scored (R74-result.md): no void, GPU lane OPEN on all three (g_cold 17.5 / 18.3 / 18.3 GB/s, CPU+GPU 1.611x, *device*); dispatch 452 µs binds; P_G 7.86 / 7.39 / 7.30, stack 9.55 / 9.50 / 9.26 tok/s (*estimated*); 10 of 28 bands inside; verdict unchanged. Next: host numerics check and a join-cost lane design. |
| 2026-11-23 | 6 (annie) | Books from git (`cd5660d..2517042`) and number audit. R74 audit: every number in R74-result §1 to §6 reproduces from the raw JSON (`384bc4b5…`, sha confirmed) and `bonnie_tree.py` (g_cold 17.53 / 18.33, lane 0.621, g_eff 24.8, P_G 7.86 / 7.39 / 7.30, stack 9.55 / 9.50 / 9.26, 10 of 28 bands inside); results.csv S3 freeze rows match `lab/c3/logs/freeze-*.log` (budgets, ceilings, ratios) and the R74 row matches. One note appended to R74-result.md: the K0 gaps +60.4 / +82.3 / +83.3 and "about 1.2 tok/s" use R72's K1 body while P_G uses the ggml body; on the same base the lift is +0.96 / +1.18 / +1.08 tok/s (*estimated*); no verdict changes. Memo index: R74 prereg and result, the two device JSONs, memo-12-work, R75 pending. Hand-offs recorded above (`70adc9b`, `8bbabb7`, `2517042`): Tom numerics check (patch 0006) and Tom kit r35 build (patches 0007 and app 0005) running; lead owes the R75 pre-registration; owner owes the HF token and a true 30 min cool start. |

## Hand-offs and open items (appended 2026-11-23 evening by Annie from git `3461e19..2588f40`; supersedes the block of the same name above where they differ)

*Corrections to the block above: open hand-offs 2 (Tom, kit r35) and 3 (lead, R75 pre-registration) are done. Hand-off 1 (Tom, numerics check, patch 0006) is still running: the files `0006-x3-emu.patch`, `tools/c3_x3emu_check.c`, `bonnie_pack_time.c` and `ebony_hmax.py` are uncommitted in the working tree and are not yet books.*

**State.** R75 is pre-registered and not run. Nothing in R75 is measured.

**Landed (all 2026-11-23).**
- `a4117fc`, `fe621aa` (Bonnie r7, r8): packed side file design, file-backed KleidiAI buffer keyed on the served sha; buffer 3.38 / 3.77 / 3.84 GB and side file 2.22 / 2.43 / 2.57 GB at share 0.37 (*estimated*); Q6_K head +22 % (*estimated*). Bonnie r8 flags that S3 stock PPL was measured on ggml's repack path, while the phone serves the KleidiAI path (head re-quantised to int8).
- `b4b9168` (Tom): kit r35 final rebuild. APK `465d97bb7932fc4c9b7c675e1b3e2b78536466f9dec3442d4b8c59405f558af5` supersedes `e961ecf`'s `089ab530...4c62`.
- `2588f40` (lead): R75 pre-registration, `prereg/R75-x4-gpu-join-probe-device.md`.

**Owner decisions in chat, 2026-11-23.** x4m stays in R75 (owner: "x4m도 넣어도 됩니다"; translated: x4m may go in too). The Hugging Face token the owner pasted was rejected by HF as invalid; no token is written in any file.

**Audit (Annie, 2026-11-23).** Every sha256 in R75 prereg §0 matches `shasum -a 256` of the file in `lab/dist-c3/r35/`, `patches/` and `tools/`, and of libllama.so, libvollie_x4c.so and libggml-cpu-android_armv8.2_2.so unzipped from the APK into a scratch directory outside the repo (APK, BUILD-r35.txt, SHA256SUMS, 0007, app 0005, c3_x4child.c, three libraries: 9 of 9). APK size 16,621,998 B matches. SHA256SUMS lists the APK and BUILD file hashes as stated. No mismatch; the prereg was not edited.

**Next actions.**
1. Owner: create tag `prereg-R75` on `2588f40`.
2. Owner: upload `lab/dist-c3/r35/` (APK, `BUILD-r35.txt`, `SHA256SUMS`) to `HoeioUser/vollie-kits` as `r35/`, either with a new valid write token (given per session, never stored) or by uploading the three files directly.
3. Owner: run R75 per prereg §8 with a true 30 minute cool start and no other probe first; confirm the APK sha256 `465d97bb...f8af5` on the phone side before the run.
4. Open owner question (Bonnie r8): which path defines "stock" PPL, ggml's repack path (S3 as measured) or the phone's KleidiAI path? Bonnie r9 is reading the campaign terms.
5. Tom: numerics report for patch 0006 (`reports/memo-12-work/tom-numerics.md`); Annie commits the patch and tool with it.
| 2026-11-23 | 7 (annie) | Books from git (`3461e19..2588f40`): Bonnie r7, r8, kit r35 final rebuild (`b4b9168`, APK `465d97bb...f8af5`), R75 pre-registration (`2588f40`). Audit: all 9 sha256 in R75 prereg §0 match the files and the libraries unzipped from the APK (scratch dir); no mismatch, prereg not edited. Owner decisions: x4m stays in R75; the pasted HF token was rejected as invalid, so the r35 upload is pending. Open: tag prereg-R75, upload, owner run with 30 min cool start, "stock PPL path" question (repack vs KleidiAI). Memo index updated. |

## Hand-offs and open items (appended 2026-11-23 night by Annie from git `7765cf8..463ee88`; supersedes the block of the same name above where they differ)

**State.** R75 is pre-registered, tagged and not run. Nothing in R75 is measured.

**Landed (all 2026-11-23).**
- Owner created tag `prereg-R75` on `2588f40` (verified on origin). Kit r35 is uploaded to HF `HoeioUser/vollie-kits` `r35/` (HF commit `433fdd2e`); the downloaded APK sha256 was re-checked: `465d97bb...f8af5`. This closes next actions 1 and 2 of the block above.
- `748b6e7` (Bonnie r9): stock PPL path. Campaign 2's R61 option (a) carries over; KleidiAI-path stock is not yet measured for campaign 3 (band -0.3..+1.0 %, *estimated*); 40-chunk host run spec; pack routine 4.1-4.4 GB/s on one thread (*host*), first load 8-18 s (*estimated*).
- `219bb1b` (owner decision 2026-11-23, in CAMPAIGN.md): option (a) on stock PPL carries over, absolute budgets stay those of the S3 freeze, the KleidiAI-build stock is a second side-by-side reference; host KleidiAI stock runs are allowed.
- `463ee88` (Bonnie r10): every campaign-3 PPL figure is on the repack build; the freeze stock and patch 0006 need a KleidiAI reading; the 0006 emulation cannot run on a KleidiAI build as written; KleidiAI vs repack Q4_0 differ only at ties and the int8 head, band revised to +0.03 % (-0.05..+0.15, *estimated*); Granite's R61 +0.5 % unexplained, tail kept.

**Correction (2026-11-23, Annie, from Bonnie r10 §1).** The `build` column of the three S3 freeze rows in `results.csv` says "stock llama.cpp". It means `lab/llama.cpp-c3/build` at `26f78f925`, `GGML_CPU_KLEIDIAI=OFF`, repack on, which is not the phone's KleidiAI path. The cells are not rewritten; the correction is appended to each row's notes cell. The freeze numbers (*host*) are unchanged.

**Open hand-offs.**
1. Tom (second instance): KleidiAI-build 40-chunk stock runs, output `reports/memo-12-work/tom-kai-stock.md` (*host*).
2. Tom: numerics report for patch 0006 (`tom-numerics.md`); the patch and `tools/c3_x3emu_check.c` are uncommitted until it lands.

**Next actions.**
1. Owner: run R75 per prereg §8 after 08:30 KST on 2026-11-24 (not possible earlier), true 30 minute cool start, no other probe first; confirm APK sha256 `465d97bb...f8af5` on the phone side.
2. KleidiAI stock result pending (Tom, above).
3. Tom's 0006 numerics pending.
| 2026-11-23 | 8 (annie) | Books from git (`7765cf8..463ee88`): Bonnie r9, r10; owner decision `219bb1b` (stock PPL option (a) carries over; host KleidiAI stock runs allowed); tag `prereg-R75` verified; kit r35 on HF (`433fdd2e`, sha re-checked). Correction note on the S3 freeze rows' build column (repack build, KleidiAI off), appended in results.csv notes, cells not rewritten. Memo index: Bonnie r9, r10, bonnie_pack_time.c. Open: R75 run after 08:30 KST 11-24, KleidiAI stock, 0006 numerics. |

## Current state and next actions (appended 2026-11-24 by Annie from git `df08456..513b734`; supersedes the blocks above where they differ)

**The team is paused by the owner (2026-11-24): "do what is assigned so far, then rest". The hourly researcher keep-alive task is disabled. No device round runs until the owner runs R75.**

**R75** (X4 GPU join probe, kit r35): prereg commit `2588f40`, tag `prereg-R75` exists, kit r35 is on HF (APK `465d97bb...f8af5`, kit commit `b4b9168`). Awaiting the owner's run per prereg §8 (after 08:30 KST on 2026-11-24, true 30 minute cool start, no other probe first). Nothing measured yet.

**KleidiAI-build stock (*host*, 40 chunks, `lab/llama.cpp-c3/build-kai`, freeze flags + `GGML_CPU_KLEIDIAI=ON`, KleidiAI v1.31.0, `GGML_KLEIDIAI_SME=0`; memo-12-work/tom-kai-stock.md).** Shift against the repack build at chunk 40, `-b 512` / `-ub 1`: Yi +0.495 / +0.453 %, Llama-2 +0.069 / -0.055 %, DeepSeek +0.688 / +0.669 %. Scored against Bonnie r11 (Yi +0.3..+1.0, Llama-2 within +-0.05, DeepSeek 0.0..+1.0 %) and Ebony r7: direction and ranking as predicted (Yi and DeepSeek up, Llama-2 flat); Yi and DeepSeek inside both bands; Llama-2 just outside both +-0.05 % bands at 40 chunks (+0.069 at `-b 512`). Not a budget event (option (a), CAMPAIGN.md 2026-11-23 decision); rows in results.csv. Full-set KleidiAI runs are not made; the lead decides if they are asked.

**T-N1** (patch 0006, `VOLLIE_X3_EMU=2`, lane share 1.0 emulated, *host*, repack build, commit `2788606`; memo-12-work/tom-numerics.md): full set `-b 512` Yi 8.3804 (-0.085 % vs served 8.3875), Llama-2 7.7448 (+0.017 % vs 7.7435), both inside budget; `-ub 1` only on a 40-chunk subset; knob-unset identity holds; unfused mode reproduces the 12 R74 device identity values. Not measured on the KleidiAI path. Rows in results.csv.

**S-T1** (*host*, memo-12-work/tom-st1.md, commit `11f2e1f`): upstream ngram-simple drafts nothing at M<N; at N=M=2 it matches Bonnie's length>=2 lookup within one pass on 17 of 18 prompts; rule T's gain comes from the trained head; 106 of 108 speculative runs give the plain text, 2 Yi near-tie flips at token 30 from batched-verify numerics.

**Research findings (all work files, no verdict; *estimated* unless marked).**
- Body load choices A/B/C: bonnie-joins-r16.md, bonnie-joins-r17.md; choice C design: bonnie-joins-r20.md, r21.
- Honest stack ladder: bonnie-joins-r13.md, r14 (no stack reaches 12 on all three inside R75's K band, DeepSeek binds); coupling term refit on 17 device cells (0.25 to 0.17): bonnie-joins-r32.md.
- Official-prompt findings: bonnie-joins-r23.md to r26; ebony-joins-r11.md to r13.
- Cap and prefill heat: bonnie-joins-r31.md to r33 (P(cap lowered in a dense claim run) about 0.35, likely step 2,150 MHz); ebony-joins-r17.md (cap ladder; differs from Bonnie on depth).

**Open owner questions (each with its memo).**
1. Body load path A / B / C: bonnie-joins-r17.md.
2. DeepSeek prompt start a / b / c: ebony-joins-r14.md. **Answered 2026-11-24: a (156 tokens).**
3. Yi `<|im_start|>` marker: ebony-joins-r14.md.
4. Scoring of the official prompt versus the fixed set, option B: bonnie-joins-r26.md, ebony-joins-r13.md.
5. Prefix reuse in the claim protocol: ebony-joins-r17.md.
6. Whether campaign 2 gets a dated note on OLMoE's stray `<s>` prompt: ebony-joins-r15.md.

**Queued Tom tasks (not started; team paused).** H1 head-repack stock; E-T23 DeepSeek dump (unblocked 2026-11-24 by the owner's answer a to question 2; queued for Tom after kit r36); U4; E-T15; E-T19; host decode profile; KV screen; E-T24.

| 2026-11-24 | 9 (annie) | Books from git (`df08456..513b734`): Bonnie r11 to r33, Ebony r6 to r17, Tom 0006 + T-N1 (`2788606`), S-T1 (`11f2e1f`), KleidiAI-build stock (`513b734`). results.csv: six KleidiAI stock rows and two T-N1 rows (*host*); memo index extended; state block above. Team paused by the owner. Open: R75 run, six owner questions, queued Tom tasks. |

## Update 2026-11-24 (later, Annie): R75 ran; owner decisions

**The team is no longer paused: the owner resumed work with the R75 run (supersedes "team is paused" above).**

**R75 ran** (kit r35, started 2026-11-24 10:35 KST, saved by the owner about 13:14 after a force stop). The run hung in block x4f; blocks x4i, x4a and x4b completed. Device JSON committed: `reports/device/vollie-c3probe-r35-2026-11-24T1035.json` (*device*). The partial result (`reports/R75-result.md`) and the amendment (`prereg/R75-amendment-1.md`) with kit r36 (patch 0008) are in progress by the lead and Tom; no number from this run is scored here.

**Owner decisions 2026-11-24** (full text in CAMPAIGN.md): open questions 1, 3, 4, 5, 6 answered. (1) body load path A (plain); (3) Yi `<|im_start|>` is one token; (4) scoring on the official prompt (option B); (5) prefix reuse allowed in the claim protocol; (6) no dated note on campaign 2's stray `<s>`. **Still open: question 2, DeepSeek prompt start a / b / c (ebony-joins-r14.md).** E-T23 (DeepSeek dump) stays waiting on it.

| 2026-11-24 | 10 (annie) | R75 device JSON committed (hung in x4f; x4i/x4a/x4b complete); owner decisions 2026-11-24 recorded; team resumed. Open: question 2, R75 result and amendment, kit r36. |

**Update 2026-11-24 (Annie): owner answers.** Question 2 answered: DeepSeek prompt start a (156 tokens), owner: "a로 합니다." E-T23 (DeepSeek dump) is unblocked and queued for Tom after kit r36. All six open owner questions are now answered. Also confirmed: the r35 APK sha256 and the 30 min rest at room temperature before the R75 start (see `reports/R75-result.md`, "Owner confirmations 2026-11-24").

| 2026-11-24 | 11 (annie) | Owner answers recorded: DeepSeek prompt start a; r35 sha256 confirmed; 30 min rest confirmed. E-T23 unblocked. |

## Update 2026-11-24 (evening, clyde): R75 complete and scored

**R75 session 2** (kit r36, amendment 1, JSON `reports/device/r75a1-c3probe-r36-2026-11-24T1345.json`, sha256 `e46e3446…d513`) ran clean
13:45 to 13:59: no void, no deadline, no hang. Scored in `reports/R75-result.md` ("Session 2" section, S2.1 to S2.10; not committed yet).
- *Device:* x4f gate set→start 381.7 µs (plain 147.0); Adreno does not submit a released command without a further flush (nf 0/3, 3/3:
  session 1's hang cause confirmed); replay 44.3 µs per launch (sync1 124.5); `svm_c11` flag 0.9 µs, counter 3.75 µs (1.x modes never see
  it); `_mc3` dev_ratio 3.316 / 3.912 / 4.528 at 2 / 3 / 4 columns; gate‖up 0.966 of the 11008 rate; best lead split 0.923 at share 0.55;
  hand-off 13.3 µs (`write`); x4r held (21.02 GB/s, majflt median 0). Caps: GPU 676 after x4m, 491 after x4s; battery 23 → 6 %.
- *Estimated:* K_meas 149.0, K_eff 162.3 µs; model `pair` (at light draw); A and D killed; width-2 route to 12 closed (cg > 1.70), `_mc3`
  dropped; F worth a build (conditional; the probe's persistent gemv runs at 1.83 GB/s, no fast persistent kernel exists); Y14, E, B, B+
  open, not worth. **12 on all three: not priceable.** Honest ladder rung 6 at K_eff, cg 2.0: 10.7 / 10.5 / 10.1 (`linear`) to
  11.4 / 11.2 / 10.7 (`pair`, α 0.17). The stage model predicts a split ratio of 0.663 at K 149 where the phone gave 0.923; on the
  phone's split the lane is worth about +0.5 tok/s (7.40 / 6.68 / 6.66). Brier 0.142 to 0.163 over 39 outcomes. Session drift flag set.
- Cells 92 scored over both sessions: 39 inside, 53 misses.

**Next actions (ranked, from R75-result S2.10):** (1) Bonnie + Ebony: explain the split gap and re-run the ladder with R75's K, cg, split;
(2) Tom host: `_mc3` launch as built against upstream's dispatch; (3) Tom host: persistent row-claiming general kernel (F); (4) lead reports
the verdict to the owner and asks keep / realign / close; (5) R76 x5 kit r37 (Bonnie r18, body residency under choice A) only with owner
permission and its own prereg; (6) a split re-cell only if (1) finds a probe artefact. Open: owner's r36 APK sha256 confirmation. Annie:
commit the result and this block, results.csv rows for R75.

| 2026-11-24 | 12 (clyde) | R75 session 2 scored; combined verdict: complete, no void, 12 not priceable, K_eff 162.3 µs (*estimated*), cg 3.316 (*device*), x4r held. Not committed. |

## Update 2026-11-25 (Annie): after R75, "continue"; split gap explained; design G first

**Owner, 2026-11-25:** after the R75 verdict the owner wrote "계속하죠" (continue). The owner also confirmed the r36 APK sha256 (closes the open item in the 2026-11-24 evening block). No keep / realign / close decision was asked or given beyond "continue".

**Findings** (all work files in `reports/memo-12-work/`, no verdict by the lead; commits `537f99b`, `f952774`, `2dc0857`):
- **Split gap explained** (Bonnie r34, Ebony r18). The x4s best ratio 0.923 is a mean over arms from different phone states: four states in 63 s (Bonnie), a slow stretch of about 15 s (Ebony); Ebony's reading of the cool cell is 0.82, Bonnie predicts 0.83 (0.78 to 0.86) for a cool re-run (*estimated*). The stage model's 0.663 rises to 0.749 with the serial launch (`enq_us` 214 us with all four CPU threads idle) and 0.832 with end slack (Bonnie, *estimated* from *device* lines). The join as built is about 400 us, not 149 (Ebony, *estimated*).
- **Cool coupling as priced.** Cool CPU slowdown beside the GPU kernel: Bonnie 1.38 (1.28 to 1.54), Ebony 1.36 (1.28 to 1.45), against the committed 1.353 / 1.45 (*estimated*). Capped and throttled states are worse (Bonnie 1.57 capped, 2.2 to 2.8 throttled).
- **Design G before F.** G is the launch inside the pool job plus a trailing done-flag kernel, upstream kernel unchanged: +0.8 to +1.0 tok/s over the lane as probed (Bonnie, Ebony; *estimated*). F over G is worth a build only at about 0.9 of the general kernel's rate (Ebony). KleidiAI chunk multiplier 16 is needed to hide the launch (Bonnie); on the host it is bit-identical on Yi (40 chunks, 7.7347 / 7.7319 / 7.7165 at `-b 512` / `-b 512 -ub 32` / `-ub 1`, *host*, Tom). The host stall cost depends on the cell (*host*): cold cell, in-op 200 us stall costs +7.2 us at multiplier 4 and +7.4 us at 16; hot cell, 12 us stall costs +11.5 us at 4 and +3.0 us at 16.
- **P(12 tok/s on all three) about 0.002** (Bonnie; 0.0005 to 0.005, judgement). Ebony: nothing reaches 12 (F at full rate 11.86 / 11.66 / 11.24 cool, *estimated*).
- **The `_mc3` cost is in the kernel, not the probe** (Tom, *host* check against upstream's dispatch). *Device* x4m: 889.9 us at 1 column, 2,951.0 / 3,481.9 / 4,029.7 us at 2 / 3 / 4 columns; the step from 1 to 2 columns is +2,061 us, the later ones about 540 us each. PoCL: mc3 bit-identical to the 1-column kernel at 2, 3, 4 columns (*host*). R75's rule stands (cg 3.316, `_mc3` dropped).
- **E-T23 done** (Tom, *host*, prompt a, 156 tokens): lookup tokens per pass 1.231 / 1.185 / 1.143 (any length / 2 or more / 3 only), base check 0.9942 on 2,765 rows. Rows added to `results.csv`.

**In progress:** Tom is drafting kit r37 (lane G plus an x4s re-cell with triplets and a canary) as an R76 candidate. It needs its own pre-registration, the owner's tag `prereg-R76` and the owner's permission before any device run. Nothing is pre-registered yet.

**Paused:** Bonnie r35 and Ebony r19 stopped on the Fable usage limit. Their partial files (`bonnie-joins-r35.md`, `bonnie_gpuheat_r35.py`, `ebony-joins-r19.md`, `ebony_bus_r19.py`) are untracked and not committed. Both are scheduled to resume at 07:05 KST on 2026-11-26.

| 2026-11-25 | 13 (annie) | Books from git (`87bd9c2..2dc0857`): Bonnie r34, Ebony r18, Tom host checks (`_mc3`, E-T23, T1/T2/G). results.csv: five *host* rows (multiplier 16 identity x3, E-T23 lookup, base check). Memo index extended. Owner: "continue", r36 sha confirmed. Open: kit r37 / R76 prereg and owner permission; Bonnie r35 and Ebony r19 resume 2026-11-26 07:05 KST. |

## Update 2026-11-26 (lead): back to the earlier research method

**Owner, 2026-11-26:** "연구를 이어나가되, 연구를 자동으로 계속하는 것 이전의 연구 방법으로 돌아가세요. 비용이 너무 듭니다." (continue the
research, but return to the method used before automatic continuous research; it costs too much). The 2026-11-23 "researchers never
stop" rule is withdrawn (correction note in CLAUDE.md). The hourly keep-alive task (`trig_01UchZud…`) is disabled, not deleted. From now
on a joint round (Bonnie + Ebony) starts only when the lead opens one for a named question; finished researchers are not relaunched.

Bonnie r35 (`bonnie-joins-r35.md`, `bonnie_gpuheat_r35.py`) and Ebony r19 (`ebony-joins-r19.md`, `ebony_bus_r19.py`) are finished
(both end with sources and a ranked next-questions list) and are committed with this block as work files; no verdict on them yet.
Their next-questions lists are not started.

**Next (no researcher runs until the owner chooses):** (1) the lead reads r35 and r19 and folds them into the R76 plan (kit r37: lane G
plus the x4s re-cell with triplets and a canary); (2) R76 pre-registration, then the owner's tag and permission; (3) Tom finishes kit r37.

| 2026-11-26 | 14 (lead) | Owner: back to the pre-2026-11-23 method (cost). Keep-alive disabled; r35 and r19 committed as work files. |

**Update 2026-11-26 (lead):** r35 and r19 read and folded into `reports/memo-12-work/clyde-r76-plan.md` (draft R76 plan, kit r37: cool
pass, gap sweep, optional heat pass; 0 bytes, no model). Verdict input unchanged: no priced design reaches 12 on all three (best F per
token 11.86 / 11.66 / 11.24, G 10.59 / 10.46 / 10.14, *estimated*), and no R76 outcome can change that. Owner asked: (a) build and run
R76 for a below-goal G result, (b) stop lane work and report campaign 3 as not reachable, (c) realign. Lead recommends (b) or (c).
Nothing is built or pre-registered until the owner answers.

| 2026-11-26 | 15 (lead) | R76 plan drafted from r35/r19; keep / stop / realign question to the owner. |

## Update 2026-11-26 (annie): owner chose option (a), R76

**Owner, 2026-11-26:** "a로 가죠." Build and run R76 (kit r37: cool pass C, gap sweep G, optional heat pass H; kit r36 x4s code, no new kernel, no model) to decide whether design G is worth building as a below-goal result. Recorded in [CAMPAIGN.md](CAMPAIGN.md). The owner was told no R76 outcome can reach 12 tok/s on all three models; the lead recommended (b) or (c). Goal and budget unchanged. Memo index ([reports/README.md](reports/README.md)) now lists Bonnie r35, Ebony r19 (with scripts) and `clyde-r76-plan.md`.

**Open hand-offs:**
1. Tom: build kit r37 (running now); report to `reports/memo-12-work/tom-r37-build.md`.
2. Lead: write the R76 pre-registration after the build (`prereg/`, committed before any device run).
3. Owner: create tag `prereg-R76`; give the HF write token for `r37/` (private repo, token not stored); run with a 30 min cool start.

| 2026-11-26 | 16 (annie) | Owner "a로 가죠": R76 (kit r37) go. Decision recorded in CAMPAIGN.md; memo index extended (r35, r19, R76 plan). Hand-offs: Tom build, lead prereg, owner tag/token/run. |

**Update 2026-11-26 (lead):** kit r37 committed (`a74d575`), R76 pre-registration committed (`9867014`). Kit r37 uploaded to HF
`HoeioUser/vollie-kits` `r37/` (HF commit `75bfa32c`); the downloaded APK's sha256 re-checked against prereg §0. Open: owner tags
`prereg-R76` on `9867014` and runs R76 per prereg §8; the JSON goes to `reports/device/`.

| 2026-11-26 | 17 (lead) | Kit r37 and R76 prereg committed; r37 on HF (`75bfa32c`), sha re-checked. Waiting for the owner's tag and run. |

## Update 2026-11-26 (annie): R76 ran and is scored

R76 (kit r37) ran on 2026-11-26 (19:53, power saving off, deep-sleeping list on); JSON `reports/device/vollie-c3probe-r37-2026-11-26T1953.json` (sha256 `0e62571b...3534`), result in `reports/R76-result.md` (scored by the lead; number audit by Annie appended there). All numbers *device* unless labelled.

- **x4sc void** (cap 2,150 MHz from t 45.5 s): C1 not measured, C11 miss. Gap sweep: step about 165 us between the 0.1 and 0.2 ms rows (G1 to G3 miss, G4 hit). Heat pass: first cap 14.0 s, second 24.0 s, GPU cap 34.0 s (H1 to H5, H8 hit). Brier 0.219 (*estimated*).
- **Outcome by rule: "G not built, lane not killed."** The campaign verdict is unchanged (12 tok/s on all three not reachable, *estimated*).
- **Open:** (a) the owner confirms the downloaded APK's sha256 was `72541fcc...f96c`; (b) the owner chooses (1) take the rule as written, (2) re-run the cool pass with kit r38 (amendment 1), or (3) build G on the descriptive reading (R76-result section 6; the lead recommends (1)); (c) tag `prereg-R76` is not on origin yet (owner).

| 2026-11-26 | 18 (annie) | R76 ran and scored (kit r37): x4sc void, G not built, lane not killed; audit note, results.csv, reports index updated; JSON committed. Waiting for the owner's choice (1)/(2)/(3). |

## Update 2026-11-26 (lead): owner chose R76 option (1); GPU-lane work ends

Owner: "1로 가죠" (recorded in CAMPAIGN.md). G is not built; the lane, G, F and L5 leave the work list. Kit r38 is not built.
No device round and no researcher round is open. Campaign 3 stays open (goal unreachable by priced levers, P about 0.002);
closing it, realigning it, or a new non-lane question is the owner's next decision. Still open: APK sha confirmation for R76 and
the `prereg-R76` tag.

| 2026-11-26 | 19 (lead) | Owner: R76 option (1). GPU-lane work ended; nothing in flight. |

*Owner, 2026-11-26:* the R76 APK sha256 matched (`72541fcc…f96c`); the `prereg-R76` tag will be created later by the owner.
This closes the R76 void check on the APK hash; the tag stays open.

## Update 2026-11-27 (lead): joint round 13 (memo-13 work) done; CPU only, after the lane

Owner directions during the round (2026-11-26): rethink the computation scheme itself; devise new ways to ease the memory bus (partial
relief is fine); Bonnie checks Ebony's prices. Files in `reports/memo-13-work/` (Bonnie `bonnie-cpu-ladder.md`, `bonnie-ud-check.md`;
Ebony `ebony-new-routes.md`; scripts). No verdict by the lead beyond this summary; all prices *estimated*, PPL screens *host*.
- **Base correction (Bonnie):** K0 6.81 / 5.88 / 5.84 and stock 6.90 / 6.21 / 6.22 are the packed (KleidiAI) body; choice A (adopted
  2026-11-24, plain rows) stock is about 5.1 / 4.6 / 4.5 tok/s and has never run on the phone.
- **Cost model:** width-1 decode is bus-bound (bus term 104 / 122 / 114 ms > 79.2); a change of scheme must cut weight touches per
  token to about 0.45 to 0.54 of the body in bytes and arithmetic at once.
- **Closed by Ebony's host screens:** delta across tokens, reuse of the previous token's layer output, per-sequence FFN channel sets,
  low-bit ranker two-stage FFN, activation low rank, 1-byte scale code; SVE / SME / i8mm absent on A78 / X1. More of the CPU port:
  no lever (about 30 GB/s whatever the readers).
- **Survives:** UD = up-first `gate`-row skip (R1) + `down` at half its columns through K1 on a column-major copy (R3); host screen
  +2.6 / +2.1 / +2.0 % PPL (6 chunks, not the gate). Bonnie's re-price: UD −22.8 / −22.7 / −21.0 ms on path A, −19.1 / −19.0 / −17.6
  packed. Top stacks: path A with UD 8.08 / 6.94 / 7.51 tok/s; packed with UD 9.40 / 7.55 / 8.17. Nothing reaches 12.
- **Constraints:** R1 fits choice A as adopted; R3 needs a `down` copy (0.76 to 0.81 GB anonymous) that needs an owner reading of
  choice A; R2 (scale index) only under choice C. UD is a numerics change: must pass +5 % at `-b 512` and `-ub 1`; P 0.55 (judgement).
- **Host tests proposed (not started):** E-T25 (UD full-set PPL, both settings, three subjects), B-T1/B-T2 + E-T27 (Y1b decode
  kernel identity and cost, arbitrary-row bench), E-T28 (K1 on `down` at keep 0.5, real mask, plus byte count), T-D1 closed by Ebony.

Next: owner chooses which host tests Tom runs, and answers whether a head-only copy and/or a `down` copy in K1's layout still count
as choice A. No device round, no researcher round open.

| 2026-11-27 | 20 (lead) | Joint round 13 done (Bonnie ladder + UD check, Ebony new routes); proposals to the owner. |

**Update 2026-11-27 (lead):** owner approved E-T25 first (Tom running: UD as an env-gated numerics patch, full-set PPL on the three
subjects at `-b 512` and `-ub 1`, both builds; report to `memo-13-work/tom-et25.md`). Owner adopted arm A′ (CAMPAIGN.md, end): choice A
unchanged and headline; copy-using levers (head copy, `down` in K1 layout) form a separate, pre-declared arm with same-state stock and a
residency gate.

| 2026-11-27 | 21 (lead) | Arm A′ defined (owner); E-T25 started (Tom). |

**Update 2026-11-27 (lead): E-T25 partial (*host*).** Patch `0010-ud-numerics.patch` (sha256 `330502f0…9908`, `VOLLIE_UD=1`, bit-identical
with the knob unset). UD under the kill line (same-build stock × 1.035) and inside the budget in every cell so far: Yi full set `-b 512`
1.0179 (repack) / 1.0177 (KleidiAI); 40 chunks, three subjects, both builds, `-ub 1` and `-ub 32`: 1.0134 to 1.0250 (worst against
repack stock 1.0286). `-ub 1` and `-ub 32` agree within 0.3 points. Full-set `-ub 1` not run (about 22 h); `-ub 1` evidence is 40 chunks.
Still running: full-set `-b 512` for Llama-2 and DeepSeek (driver `lab/c3/et25.sh`, done about 22:15 KST). Details `memo-13-work/tom-et25.md`.

**Audit note 2026-11-27 (Annie), E-T25 numbers.** The values in the block above (Yi full set 1.0179 / 1.0177; 40-chunk range 1.0134 to
1.0250; worst against repack stock 1.0286) equal `lab/c3/logs/et25/` and the freeze stock logs (*host*). One wording does not: "`-ub 1`
and `-ub 32` agree within 0.3 points" is 0.64 points on DeepSeek KleidiAI (1.0198 against 1.0134), 0.28 and 0.21 on Llama-2 KleidiAI and
DeepSeek repack; Yi and Llama-2 are inside 0.3. `tom-et25.md` summary item 3 says 1.0254 for the highest cell where its own table and
the logs give 1.0250. Details in the audit note at the end of `memo-13-work/tom-et25.md`; nothing rewritten.

**Books 2026-11-27 (Annie), owner decisions index.** Owner decision 2026-11-27: arm A' (declared before any test of a copy-using
lever; choice A unchanged and the headline; A' = choice A plus at most the head copy and `down` in K1's layout, same-state stock,
residency gate, separate columns; full text at the end of CAMPAIGN.md, commit `4184fcb`). Memo index extended with memo-13 work and patch
0010 (sha256 `330502f0...9908`, checked); results.csv has 16 *host* rows for E-T25 (finished cells only; Llama-2 and DeepSeek
full-set `-b 512` to be filled by the lead after about 22:15 KST).

| 2026-11-27 | 22 (annie) | Books: memo-13 work in the memo index, patch 0010 row, E-T25 finished cells in results.csv, audit note (two wording mismatches), arm A' recorded; root and campaigns README refreshed. |

**Update 2026-11-27 22:40 (lead): E-T25 complete (*host*).** Full-set `-b 512`, UD / same-build stock: Yi 1.0179 / 1.0177, Llama-2
1.0235 / 1.0237, DeepSeek 1.0150 / 1.0152 (repack / KleidiAI); every cell inside the kill line (× 1.035) and the budget (repack stock
× 1.05). `-ub 1` evidence stays 40 chunks (1.0196 to 1.0250). UD passes E-T25. Next: the owner chooses the next research direction.

| 2026-11-27 | 23 (lead) | E-T25 complete: UD inside on all three subjects, both builds, full set `-b 512`. |

**Update 2026-11-28 (lead): UD kernel host tests (*host*; prices *estimated*).** Details `memo-13-work/tom-ud-kernels.md`; new patch
`0011-y1b-decode.patch` (sha256 `89bc4874…3b19`, `VOLLIE_Y1B=1` with `--no-repack`; per-chunk PPL identical to the repack build on
Llama-2 at `-b 512`, `-ub 32`, `-ub 1`: class B, not a numerics change).
- **R1 (`gate` row skip, path A): fails** its kill line cold (2.57 to 2.60 per touched weight > 1.3): +2 to −6 ms at C 50, a loss at
  C 40. On strict choice A, UD's speed side is under +0.3 tok/s.
- **R3 (`down` half columns through K1, arm A′): passes** on host: 1.64 to 1.71 cold vs break-even 4.5 to 4.7 (C 50); bytes exactly
  0.5556. A′ UD at host-cold costs −18.7 / −20.3 / −18.8 ms, 7.81 / 6.82 / 6.86 tok/s. Ebony's hot line (1.6) fires by 0.06 to 0.10.
- **Y1b dense:** 1.46 to 1.49 hot; cold 1.50 to 2.46, `down` above B-T2's 1.8 line: both B-T2 kill lines fire cold.
- All decisive numbers are host cold costs, which memo-05 showed can mislead; phone cells (0002 `y1b_rows`, 0003 K1 at 11,008 inputs
  and keep 0.5) would settle them. Next: owner decides.

| 2026-11-28 | 24 (lead) | UD kernels on host: R1 fails cold, R3 (A′) passes; Y1b decode bit-identical (0011). |

**Update 2026-11-28 (lead):** owner approved the R77 device probe ("1로 가죠"). Kit r38 committed (`c82a792`), R77 prereg committed
(`67ec3f6`), kit uploaded to HF `HoeioUser/vollie-kits` `r38/` (HF commit `f35425b4`; downloaded APK sha256 re-checked). Open: owner
tags `prereg-R77`, runs R77 per prereg §6; `prereg-R76` tag also still open.

| 2026-11-28 | 25 (lead) | Kit r38 and R77 prereg committed; r38 on HF, sha re-checked. Waiting for the owner's run. |

## Update 2026-11-28 (lead): R77 ran and is scored

Kit r38, JSON `reports/device/vollie-c3probe-r38-2026-11-28T1617.json` (`9125c67f…7569`). Result `reports/R77-result.md`. Every 4-7
triplet is void by prereg §4.1 (an off-core label on one of four threads in every stock arm, the R72 pattern), so no decision rule fires.
Scored: D1 (K1 `down` k, cpu 4) 2.543, hit; D9 identity, hit. Descriptive: K1 under R3's break-even everywhere; R1 above its kill line
everywhere; Y1b 1.7 to 2.4 × slower than ggml plain at four threads; ggml plain at four threads 0.89 to 1.02 of the repack-type stock
(void cells), a lead that choice A's stock may be near the packed stock. Owner asked: (1) move to R73, choice A stock decode;
(2) re-run R77 under an amendment; (3) stop. Lead recommends (1). Open tags: `prereg-R76`, `prereg-R77`.

| 2026-11-28 | 26 (lead) | R77 scored: 4-7 cells void (off-core rule), no rule fires; descriptive readings; question to the owner. |

## Update 2026-11-28 (lead): owner chose R73 (option 1); kit r39 and served files uploaded

Owner chose option (1) (2026-11-28, "1로 가죠"). Kit r39 (`memo-13-work/tom-r39-build.md`; `5cb177c`) and the prereg
`prereg/R73-choice-a-stock-decode-device.md` (`81ca591`) are pushed. Uploads (write token given by the owner for this session, not stored):
- `HoeioUser/vollie-kits` `r39/` (HF commit `b63fbc45`); APK downloaded back, sha256 `ee677765…9470` equals prereg §0.
- New **public** `HoeioUser/vollie3` (HF commit `1008e6fc`, `private False`), with a card (source commit, conversion, bytes, sha256) and
  the publishers' licence files (Yi Apache-2.0 + NOTICE; Llama-2 community licence + required notice + AUP link; DeepSeek model
  licence + modification notice). HF LFS sha256 of all three ggufs equal prereg §0 (`702cc2eb…a299`, `8eb4952f…d4bf`, `f403ddc2…5118`).

Next: owner creates tag `prereg-R73` on `81ca591` (and the open `prereg-R76`, `prereg-R77`), installs r39, downloads the three files with
the r39 button, runs **c3 decode R73** per prereg §1 and §5, and sends the JSON; the lead scores it with `tools/c3_decode_parse.py`.
Still open for Annie: results.csv rows for Llama-2 and DeepSeek full-set E-T25; README rows for patches 0012, 0013 and app 0008, 0009.

| 2026-11-28 | 27 (lead) | R73 ready: kit r39 on HF (`b63fbc45`, sha checked), served files public on `HoeioUser/vollie3` (`1008e6fc`, LFS sha = prereg); waiting for tag and run. |

## Update 2026-11-29 (lead): kit r40 for R73 (mobile-data download), amendment 1

Owner: the r39 button downloads on Wi-Fi only; asked for mobile data. Tom built kit r40 (`memo-13-work/tom-r40-build.md`, app patch
0010): the kit-model download asks first on mobile data, then downloads; the storage step still refuses to download on a metered network;
all native libraries byte-identical to r39. `prereg/R73-amendment-1.md` (`10bc71d`) pins APK `72d41333…ab87`. Uploaded to
`HoeioUser/vollie-kits` `r40/` (HF `91d73a87`), downloaded back, sha equal. Open for Annie: README rows for app 0009 and 0010.

| 2026-11-29 | 28 (lead) | R73 amendment 1: kit r40 (mobile-data download), HF `91d73a87`, sha checked; waiting for the run. |

| 2026-11-30 | 29 (annie) | README refresh (`7483db6` and this commit): rows for c3 patches 0011 to 0013 and app 0008 to 0010; README and campaigns/README name R77 as latest scored and R73 on kit r40 as next. Closes the README open item of 2026-11-28/29. The results.csv E-T25 rows for Llama-2 and DeepSeek stay open. |

## Update 2026-12-01 (lead): R73 ran and is scored

Kit r40, JSON `reports/device/vollie-research-r40-2026-12-01T1426.json` (`23695ced…bd58`). Result `reports/R73-result.md`. All 30
claim runs void (gate timeout: heat 0.68 to 0.86 against 0.65; warm start, battery 30.8 °C), so all three subjects "not measured"; S7
miss. Descriptive: profiled median token 6.30 / 4.79 / 4.85 tok/s, but void-run medians 3.90 / 1.24 / 1.37, because 1.3 to 3.5 GB of
the mapped model was lost in each gate wait and paged back in (major faults); `avail` 2.0 GB at start. Owner asked: (1) re-run under
amendment 2 (restart, 60 min rest), (2) research round on residency, (3) stop. Lead recommends (1).

| 2026-12-01 | 30 (lead) | R73 scored: all claim runs void (gate timeout), not measured; residency loss is the descriptive finding; question to the owner. |

## Update 2026-12-01 (lead): R73 run 2 scored

JSON `vollie-research-r40-2026-12-01T1759.json` (`c5bf7b05…292c`), scored as a second attempt under the same prereg (no amendment 2
existed). Again all 30 claim runs void by gate timeout (idle headroom 0.75 to 0.91 before any load); not measured; S7 miss. Descriptive:
void-run medians 5.09 / 2.94 / 1.44 tok/s, median token 5.41 / 4.71 / 4.74; residency loss reproduces (0.7 to 3.2 GB per wait). The
r16 gate cannot pass in this design (lead's prereg fault). Owner asked (R73-result §6.1): (1) residency joint round, then a new kit and
amendment 2; (2) amendment 2 for the gate only, third run on r40; (3) stop. Lead recommends (1).

| 2026-12-01 | 31 (lead) | R73 run 2 scored: void again (gate), residency loss reproduces; question to the owner. |

## Update 2026-12-01 (lead): owner chose R73 §6.1 option (1), joint round 14 on residency

Owner (2026-12-01, "1번으로 가죠"): residency first. Joint round 14 (Bonnie + Ebony, `reports/memo-14-work/`), one question: keep the
plain-mapped served file resident on the phone between replies under choice A, and a gate (or declared rest) that can pass. Ends in one
memo (memo-14) with a test list and a try list for Tom; then a new kit and R73 amendment 2 before the next run.

## Update 2026-12-01 (lead): joint round 14 done (memo-14)

`reports/memo-14-residency.md` merges Bonnie's and Ebony's work (`memo-14-work/`). Findings: the loss is re-read mostly in the prefill and
the first 1 to 7 tokens; zram full, so reclaim takes file pages; the r40 hold is cut short by the 5.4 per-call WILLNEED cap; the 0.65 gate
is below the idle floor. Ceiling of any residency lever: the clean token, 4.7 to 6.3 tok/s. Test list B1 to B5 (instrument, touch on/off,
chunked advice, mlock probe, gate rehearsal) for one kit r41 and an unscored probe round R78; then R73 amendment 2. Waiting for the owner.

| 2026-12-01 | 32 (lead) | Joint round 14 merged into memo-14 (residency); test list B1-B5 for r41; question to the owner. |

## Update 2026-12-02 (lead): kit r41 and R78 prereg; uploaded

Owner approved memo-14's plan ("좋습니다"). Tom built kit r41 (`memo-14-work/tom-r41-build.md`; app patch 0011; parser
`tools/c3_residency_parse.py`; native libs identical to r40). Prereg `prereg/R78-residency-probe-device.md` (`1c79524`). Kit on HF
`vollie-kits` `r41/` (`b2266bc7`), APK sha checked `b71e58a3…fa5d`. Waiting for tag `prereg-R78` and the run (restart, 60 min rest, ~68 min).

| 2026-12-02 | 33 (lead) | Kit r41 built, R78 pre-registered and uploaded (HF `b2266bc7`); waiting for the run. |

## Update 2026-12-02 (lead): R78 ran and is scored

JSON `vollie-residency-r41-2026-12-02T2124.json` (`3b71bd84…6d08`); result `reports/R78-result.md`. No void. 5 hits, 4 misses. Touch
on: 0 MB lost per wait on all three; chunking replaces the hold by rule (caveat: the touch pass recovers fastest); mlock 64 MiB works;
neither gate passes the rule → fixed 60 s rest. Descriptive: decode 5.38 / 4.63-4.70 / 4.35-4.61 tok/s with residency held (restarted
phone, 2.9 GB avail at start). Next: kit r42 (R73 action with touch, chunked hold, fixed rest) and R73 amendment 2; waiting for the owner.

| 2026-12-02 | 34 (lead) | R78 scored: touch holds on all three; fixed rest chosen; R73 amendment 2 proposed. |

## Update 2026-12-02 (lead): kit r42 and R73 amendment 2; uploaded

Owner approved ("좋습니다, 진행하세요"). Tom built kit r42 (`memo-14-work/tom-r42-build.md`, app patch 0012, parser r42 case; native libs
identical to r41): action "c3 decode R73b" = R73's 39 runs with touch, chunked hold + touch pass, fixed 60 s rest, no gate void.
`prereg/R73-amendment-2.md` (`30cf135`), bands unchanged. HF `vollie-kits` `r42/` (`852a1cc2`), APK sha checked `fe8957d9…9c95`.
Waiting for the run (restart, 60 min rest, ~70 min).

| 2026-12-02 | 35 (lead) | Kit r42 and R73 amendment 2 pushed and uploaded (HF `852a1cc2`); waiting for the R73b run. |

## Update 2026-12-03 (lead): owner asked for more research while R73b runs; joint round 15 opened

Owner (2026-12-03): "연구를 계속 시키세요". One joint round (pre-2026-11-23 method), question: with residency held (R78), what is the next
lever toward 12 tok/s under the frozen files? Bonnie re-bases the CPU ladder and A′ UD prices on R78's *device* readings; Ebony scouts
new byte-per-token routes and reviews. Work in `reports/memo-15-work/`; ends in memo-15 with test and try lists. R73b results re-base
it again when they arrive.

## Update 2026-12-03 (lead): R73b scored, the first valid choice-A decode

JSON `vollie-research-r42-2026-12-03T0023.json` (`7846b089…29e0`); `R73-result.md` §7. No void; residency held. **Choice A stock decode
6.24 / 4.67 / 4.75 tok/s (*device*, medians of 10)**; S1 to S3, S6, S7 hit, S4 and S5 miss (Brier 0.11). Re-based. Path-A check: Yi
+23 %, Llama-2 +2 %, DeepSeek +5 % (model holds by rule). The second JSON the owner sent is R78's report re-saved (identical sha).
Round 15: Bonnie done (`memo-15-work/bonnie-rebase.md`), Ebony running; memo-15 to be merged on the R73b base.

| 2026-12-03 | 36 (lead) | R73b scored: choice A 6.24 / 4.67 / 4.75 tok/s (*device*); re-base done. |

## Update 2026-12-03 (lead): joint round 15 done (memo-15)

`reports/memo-15-next-lever.md` merges Bonnie's re-base and Ebony's routes and review. Decode at the 1,555 MHz cap is compute-bound
(75 %); the cap is about 30 % of the gap. Goal line now 83.3 ms per token run-level. Best reachable (*estimated*): choice A about 6.6 /
4.9 / 5.0 capped, 7.3 / 5.9 / 6.3 uncapped; P(12 on all three) under 0.001. R1 reopened as a device test on the plain loop (E-T29).
Host tests E-T30, T3, E-T31, E-T32 next; device cells E-T29 and T1 in one later probe; prefix reuse needs an owner decision. Waiting.

| 2026-12-03 | 37 (lead) | Joint round 15 merged into memo-15; host tests proposed; question to the owner. |

## Update 2026-12-04 (lead): memo-15 host tests done (Tom)

`reports/memo-15-work/tom-host-tests.md` (*host*, repack freeze build; ratios to same-build stock, Yi / Llama-2 / DeepSeek):
- E-T30 R1 alone: full set 1.0142 / 1.0167 / 1.0113; 40 ch `-ub 1` 1.0146 / 1.0149 / 1.0152 → passes (line 1.035).
- T3 R3 alone: full set 1.0071 / 1.0158 / 1.0079; `-ub 1` 1.0110 / 1.0156 / 1.0112 → passes (line 1.05).
- E-T31 weighted `down` mask: gain 0.13 / 0.03 / 0.09 points → **killed** (needs 0.2 on two).
- E-T32 2 constant heads per layer: 40 ch screen 1.0253 / 1.0112 (full) / 1.0664 → **killed** on Yi and DeepSeek (line 1.015); fits Llama-2 only.
- R1 and R3 combine sub-additively (UD both: +1.79 / +2.35 / +1.50 %).
New patch `patches/llama.cpp-c3/0014-ud-modes-const-heads.patch` (`cec528b0…a2e8`, knobs off by default, identity checked). Next: device
probe of E-T29 (R1 on the plain loop) and T1 (K1 `down` vs plain, four threads); waiting for the owner.

| 2026-12-04 | 38 (lead) | memo-15 host tests: R1 and R3 alone pass; E-T31 and E-T32 killed; patch 0014. |

## Update 2026-12-04 (lead): kit r43 and R79 prereg; uploaded

Owner approved R79 ("좋습니다"). Tom built kit r43 (`memo-15-work/tom-r43-build.md`): patch 0015 makes R1 really skip `gate` rows on the
plain path at one token (before, 0010/0014 computed all rows and zeroed); 0016 adds the T1 K1 `down` cell; CPU module changed
(`cf5fbfd4…a43d`), identity on host. No R3 decode arm (no `down` copy path). Prereg `prereg/R79-r1-plain-t1-device.md` (`a6c29c3`).
HF `vollie-kits` `r43/` (`d7617ab3`), APK sha checked `44ff821c…e7e7`. Waiting for the run (restart, 60 min rest, ~65 min, two JSONs).

| 2026-12-04 | 39 (lead) | Kit r43 built, R79 pre-registered and uploaded (HF `d7617ab3`); waiting for the run. |
| 2026-12-04 | 40 (annie) | README refresh: patch READMEs (c3 0014-0016, app 0011-0013, sha256 checked on disk), root README and campaigns/README brought to R73b, R78, R79 waiting, memo-15 goal line; dated notes for stale lines. |

## Update 2026-12-04 (lead): R79 decode scored (T1 probe JSON still to come)

Decode JSON `vollie-research-r43-2026-12-04T1555.json` (`e69704b4…173e`); `reports/R79-result.md`. No void. **R1 killed** by rule:
R1 `gate` ÷ stock `gate` 0.935 / 0.945 / 0.956 (line 0.85); decode R1 ÷ stock 1.016 / 1.007 / 0.977 (quad medians); the UD op adds 3.5 to
3.7 ms per token. Stock arm 5.27 / 4.43 / 4.61 tok/s (Yi −15 % vs R73b, warmer phone, cap 1,555). Brier 0.26 over R1a to R1d. T1 (K1 `down`)
waits for the c3 probe JSON (`vollie-c3probe-r43-*.json`); the owner sent R73b's report again instead.

| 2026-12-04 | 41 (lead) | R79 decode scored: R1 killed; T1 waits for the probe JSON. |

## Update 2026-12-04 (lead): R79 T1 scored, R3 dead as written

Probe JSON `vollie-c3probe-r43-2026-12-04T1707.json` (`c650ff8a…4e9c`); `reports/R79-result.md` §2, §3, §5. K1 ÷ ggml plain on `down`:
4-7 median **1.698** (six trips 1.165 to 1.925; T1a miss), cpu 4 **0.713** (T1b hit). Rule: ≥ 1.00 on 4-7 → **R3 dead at four threads**;
the A′ `down` copy is not priced. Brier 0.25 over the six R79 statements. Caveats (reported, not voids): the probe ran after the decode run
(warm, A78 cap 2,150 at the end), and in every 4-7 K1 arm one or two probe threads sat on a little core at 0.20 to 0.23 of the others'
rate while ggml's plain arms stayed on-core; with all threads on-core K1 ÷ plain might be 0.35 to 0.45 (*estimated*, upper bound).
With R1 and R3 both out, no priced lever remains on choice A or A′ beyond the stock (R73b 6.24 / 4.67 / 4.75 tok/s *device*).

Open for the owner: (1) record R3 as dead and close the UD line; (2) fix the probe's thread pinning (or run K1 inside ggml's pool) and
re-run T1 under an amendment written first; (3) stop campaign 3 and record (12 tok/s on all three: P under 0.001, judgement).
Tags still for the owner: `prereg-R73`, `R76`, `R77`, `R78`, `R79` (`a6c29c3`).

| 2026-12-04 | 42 (lead) | R79 T1 scored: K1/plain 1.698 on 4-7 → R3 dead as written (off-core probe threads noted); options to the owner. |

*Correction 2026-12-04 (lead): the "0.35 to 0.45" figure above assumed a static split; the probe's K1 split is dynamic (shared counter).
Corrected, all threads on-core: K1 ÷ plain about 0.92 to 1.18, median about 1.04 (*estimated*; `R79-result.md` §5 note). The owner chose
option 2 (re-run T1 with fixed pinning) on the wrong figure; the lead reports the correction before building.*

| 2026-12-04 | 43 (lead) | Correction: T1 on-core estimate is ~1.04 (dynamic split), not 0.35-0.45; option 2 re-put to the owner. |

## Update 2026-12-04 (owner decision): R3 recorded dead; UD line closed

Owner, 2026-12-04 ("1번으로 가죠", after the corrected estimate): R3 (`down` keep 0.5 through K1, A′) is recorded dead on R79 T1
(4-7 K1 ÷ plain 1.698 measured; about 1.04 *estimated* with all threads on-core). With R1 killed (R79) and R3 dead, the UD line
(memo-13 to memo-15) is closed; no T1 re-run, no kit r44. Choice A stands at its stock: R73b 6.24 / 4.67 / 4.75 tok/s (*device*).
No lever is on the build list. Next: the lead proposes the campaign's next step to the owner (a new joint research round on an open
question, or stop and record); nothing runs until the owner chooses.

| 2026-12-04 | 44 (lead) | Owner: R3 dead, UD line closed; no lever on the build list; next step to be chosen by the owner. |

## Update 2026-12-05 (lead): joint round 16 (memo-16), tests to Tom

Owner chose option 2 (a joint round on the compute-bound cap). `reports/memo-16-compute.md`, work in `memo-16-work/`. Bonnie and Ebony
independently found one lever: a **no-sub (bias-form) plain Q4_0 dot**, bit-identical by construction, choice A, no copy; *host* time
÷ stock 0.74 to 0.87 (Ebony), price at the 1,555 cap −16 to −27 ms per token (*estimated*), about 6.2 / 5.4 / 5.3 tok/s. No runtime call
raises the cap; the prefill makes it. P(12 on all three) under 0.001 (both). Host tests E-T33 (identity), E-T34 (op count, host ratio),
E-T35 (R79 row puzzle) handed to Tom; a kit only if they pass, with a pre-registration and the owner's go.

| 2026-12-05 | 45 (lead) | Joint round 16: no-sub Q4_0 dot found by both; E-T33 to E-T35 to Tom. |

## Update 2026-12-05 (lead): memo-16 host tests (Tom): no-sub dot passes

`reports/memo-16-work/tom-host-tests.md`; patch `patches/llama.cpp-c3/0017-q4-nosub.patch` (`7bab72da…46e9`, on r43's series,
`VOLLIE_Q4_NOSUB=1`, off by default, acts only in the dotprod no-SVE module). All *host*.
- **E-T33 pass:** per-chunk PPL on = off at `-b 512`, `-ub 32`, `-ub 1` (20 chunks), three subjects; 32 greedy tokens and fp16 hidden
  states byte-identical. Not run on the phone's own NDK build.
- **E-T34 pass:** shipped armv8.2_2 module: stock 12 vector ops per 32 weights, no-sub 8. Host decode on ÷ off: one thread
  0.843 / 0.837 / 0.847, four threads 0.889 / 0.885 / 0.901.
- **E-T35 mixed:** scattered 70 % row lists cost 1.13 to 1.14 per row at four threads (contiguous 1.01), i.e. 79 % of the time for 70 %
  of rows on host against R79's 94 %; about 9 of R79's 24 excess points are explained on host, the rest is phone-side. Not relevant to
  no-sub on full rows (R1 is dead).
Next: owner's go for kit r44 and a pre-registration (R80: no-sub vs stock decode arms, R79's ABBA design in ggml's pool).

| 2026-12-05 | 46 (lead) | Tom's memo-16 host tests: no-sub (0017) bit-identical, 12 → 8 vector ops, host decode 0.84 to 0.90; kit pending owner. |

## Update 2026-12-05 (lead): kit r44 and R80 prereg

Owner approved R80 ("1번으로 가죠"). Tom built kit r44 (`memo-16-work/tom-r44-build.md`): R79's decode action with R1 replaced by the
no-sub dot (0017) and a `q4ns=` profile marker (0018); APK `dc70d73c…2124`. Prereg `prereg/R80-q4-nosub-device.md`. Next: upload r44 to
HF (write token from the owner), then the owner's run.

| 2026-12-05 | 47 (lead) | Kit r44 built, R80 pre-registered; upload waits for the token. |

| 2026-12-05 | 48 (lead) | Kit r44 on HF (`r44/`, rev `28db2fd2`, APK sha matches prereg); R80 waits for the owner's run. |

## Update 2026-12-05 (lead): R80 scored, no-sub dot adopted onto choice A's build list

JSON `vollie-research-r44-2026-12-05T1937.json` (`4b390705…d827`); `reports/R80-result.md`. No void. Decode time no-sub ÷ stock (quad
medians) 0.956 / 0.852 / 0.944; identity holds on all three → **adopted by rule** (two of three ≤ 0.95). Median tok/s stock → no-sub
5.57 → 6.13 / 4.47 → 5.19 / 4.70 → 5.35 (*device*). FFN op ratios 0.95 to 1.00 on Yi, 0.84 to 0.88 on Llama-2 and DeepSeek (Yi's small
gain is unexplained). Brier 0.15 over N1 to N5. Open for the owner: switch it on by default in the next build; why Yi gains less.

| 2026-12-05 | 49 (lead) | R80 scored: no-sub adopted (0.956 / 0.852 / 0.944, identity ok); default-on waits for the owner. |

Owner, 2026-12-05 ("2로 가죠"): the no-sub dot is switched on by default in the next build (VOLLIE_Q4_NOSUB=1 for every model; no kit
until one is needed), and Tom looks on host and in R80's JSON for why Yi gains less (`memo-16-work/tom-yi-gap.md`), no phone run.

| 2026-12-05 | 50 (lead) | Owner: no-sub on by default from the next build; Yi-gap analysis to Tom (host only). |

Yi gap explained (`memo-16-work/tom-yi-gap.md`): a clock mix, not the model. Stock arms had more tokens at 1,881 MHz (Yi 56 % vs 30 %);
at matched clock Yi's no-sub ÷ stock is 0.872 per token at 1,555 (Llama-2 0.867). No runtime fix needed. Next pre-registration: per-clock
op ratios in the parser and the A78 cap label (`clk_1hz[5]`, not `[6]`).

| 2026-12-05 | 51 (lead) | Yi no-sub gap = clock mix in run order (matched clock 0.872, as Llama-2); R80 scores stand. |

## Update 2026-12-06 (lead): joint round 17 (memo-17, non-FFN time); tests to Tom

`reports/memo-17-rest.md`. Rest at 1,555 MHz with no-sub: 51 / 71 / 79 ms per token = attention projections 30 / 53 / 50, head 12 / 6 / 18,
flash attention and small ops 9 / 11 / 9 (*device*). Outside-graph about 1 ms (memo-15's 6 to 11 ms was the unused 32nd decode). New:
token 1 is 8 to 176 ms slow, probably the prefill's KV swapped back from zram. Levers: K1 (mlock used KV), H1 (leaner Q6_K head dot),
KV1 (q8_0 flash loop), all bit-identical; HV and H2 wait for the owner. Stack ≈ +1 to +3 % (K1 + H1), up to ≈ +5 to +8 % with HV (*estimated*).
Books: `tools/ppl.sh` ran F16 KV without flash attention; KV-side identity checks need `-fa on -ctk q8_0 -ctv q8_0`. T1 to T4 to Tom.

| 2026-12-06 | 52 (lead) | Joint round 17: rest breakdown; K1, H1, KV1 to Tom (T1 to T4). |

## Update 2026-12-06 (lead): memo-17 host tests (Tom): H1, K1, KV1 pass

`reports/memo-17-work/tom-host-tests.md`; patches `0019-q6k-h1`, `0020-kv-lock`, `0021-fa-q8-kv1` (env-gated, off by default). All
*host*, identity with `-fa on -ctk q8_0 -ctv q8_0`, `--no-repack`, no-sub on, phone feature set: per-chunk PPL equal at `-b 512`,
`-ub 32`, `-ub 1` for each switch and all three together, three subjects; 32 greedy tokens equal.
- T1: 11 `MUL_MAT` per layer, 4 of them upstream's f32 rotation for a quantized KV (in Bonnie's "projections" row; numerics if removed).
  Flash attention 5 to 6 % of the graph at ~160 positions, 13 to 15 % at ~450.
- T2 H1: stock Q6_K dot 68 vector ops per 128 weights in the r44 build, H1 51.5; host head time 0.78 to 0.81. Pass.
- T3 K1: lock released cleanly (unlock_rc 0); 64 MiB limit stops at 241 positions on Llama-2, handled. Phone effect unmeasurable on host.
- T4 KV1: host flash-attention time 0.417 / 0.373 (Yi), 0.803 / 0.772 (Llama-2), 0.798 / 0.774 (DeepSeek) at 176 / 464 positions. Pass.
Next: owner's go for a kit r45 and R81 (the three switches as decode arms on top of no-sub).

| 2026-12-06 | 53 (lead) | memo-17 host tests: H1, K1, KV1 bit-identical and pass; kit r45 / R81 pending owner. |

## Update 2026-12-06 (owner decision): R81 approved; kit r45 being built

Owner, 2026-12-06 ("1"): run R81 with the three memo-17 switches together. Design handed to Tom (kit r45, `memo-17-work/tom-r45-build.md`
when done):
- Arms: **base** = no-sub on (`VOLLIE_Q4_NOSUB=1`, the adopted default), other new switches unset; **m17** = base + 0019 (H1, Q6_K head
  dot) + 0020 (K1, KV lock) + 0021 (KV1, q8_0 flash loop). R80's decode action otherwise unchanged: 2 warm-ups and three ABBA quads per
  model, every gated run profiled, identity m17 = base tokens.
- New in the kit: a print marker per switch (as 0018 for q4ns), K1's lock bytes / rc / errno per run, token-1 graph time and major faults
  per run (K1's target).
- New parser section "R81" (R80 section untouched): quad ratios m17 ÷ base; per-op ratios (gate/up/down, head, flash attention, other
  `MUL_MAT`) **per A78 clock state**, with a flag when the arms' fast-clock shares differ by more than 0.15 (R80's Yi lesson); token-1
  time and faults per arm; A78 cap read from `clk_1hz[5]` (R80's parser read `[6]`, the X1).
- Expected (*estimated*): head and flash-attention cuts about −6 / −3 / −5 ms per token, K1 0 to −6 ms on token 1; about +3 to +5 %,
  ≈ 6.4 / 5.4 / 5.6 tok/s from 6.13 / 5.19 / 5.35. P(12 on all three) under 0.001.
Next: Tom's build and sha check → prereg `prereg/R81-…` committed and pushed → upload r45 to HF (owner's token) → owner's run.

| 2026-12-06 | 54 (lead) | Owner approved R81 (base = no-sub vs m17 = + H1, K1, KV1); kit r45 build handed to Tom. |

## Update 2026-12-06 (lead): kit r45 built, R81 pre-registered

Tom built kit r45 (`memo-17-work/tom-r45-build.md`): arms base (no-sub) / m17 (+ 0019, 0020, 0021), print markers (0022), lock lines
captured (app 0015), parser R81 section. APK `0bc6ef43…19dd8`, sha checked by the lead. Prereg `prereg/R81-m17-switches-device.md`.
Note: the laptop's disk was nearly full during the build (36 MB free at one point; Tom deleted two regenerable build folders). Next:
upload r45 to HF (owner's token), owner's run.

| 2026-12-06 | 55 (lead) | Kit r45 built (0bc6ef43), R81 pre-registered; upload waits for the token. |

## Update 2026-12-06 (lead): laptop disk cleanup (owner-approved)

Owner asked for a cleanup list, then approved deletions (no file in the repository's tracked tree was touched; `lab/` is local only).
Free space 4.1 GB → 88 GB. Deleted:
- `lab/c3/models/`: dropped candidates mistral-7b-v0.3, qwen2.5-7b (2 parts), granite7b, chatglm3-6b, and deepseek7b-bos. The three
  served files stay (yi15-6b, llama2-7b, deepseek7b; also on public `HoeioUser/vollie3`).
- `lab/c3/head/llama2`, `lab/c3/head/yi`: 2026-11-22 head-experiment hidden-state dumps and checkpoints (13.3 GB).
- 33 old llama.cpp work trees under `lab/` (c1*, c2*, r28*, c3d/k/x6/h/ud/y1b, c3r32 to c3r43b). Before deletion each tree's HEAD,
  last commits and `git diff HEAD` were saved to `lab/_tree-diffs/<tree>.diff`, with its untracked files (c3d, c1h6) under
  `lab/_tree-diffs/untracked/`. Kept: c3r44, c3r45, c3m17, c3ns, c3, base.
- App build outputs (`lab/app-prod3/build`, `lab/app-c2/build`, `lab/app-c3/build`; regenerated by a build).
- Campaign 2 model files, each checked against Hugging Face by sha256 first: `granite-Mi.gguf` and `olmoe-Mi.gguf` (`HoeioUser/vollie2`),
  `granite-4.0-h-tiny-Q4_0.gguf` (`ibm-granite/granite-4.0-h-tiny-GGUF`), `OLMoE-1B-7B-0125-Instruct-Q4_0.gguf`
  (`allenai/OLMoE-1B-7B-0125-Instruct-GGUF`). Kept: their imatrix files and `lab/lfm25/lfm25-M.gguf` (not found on HF).
- The two Android emulator images on the laptop (not used: phone runs are on the real phone).

| 2026-12-06 | 56 (lead) | Laptop cleanup: 4.1 → 88 GB free; tree diffs saved, campaign 2 models verified on HF before deletion. |

| 2026-12-06 | 57 (lead) | Kit r45 on HF (`r45/`, rev `e6eb81ee`, APK sha matches prereg); R81 waits for the owner's run. |

| 2026-12-06 | 58 (lead) | Owner created tags prereg-R67 to R71, R73, R76 to R81 on origin; each checked against the commit that first added its prereg (all match). Amendment tags R69-a1, R73-a1, R73-a2 not created (optional). |
| 2026-12-06 | 59 (lead) | Amendment tags prereg-R69-amendment-1 (7a9f7a1), R73-amendment-1 (10bc71d), R73-amendment-2 (30cf135) verified on origin. |

## Update 2026-12-08 (lead): R81 scored, the memo-17 set closed as written

JSON `vollie-research-r45-2026-12-08T1445.json` (`9d52f16a…217d`); `reports/R81-result.md`. No void; ABBA order, warm-ups, markers and
lock lines as written; A78 at 1,555 MHz in nearly every token (Yi flagged: base 0.83 vs m17 1.00 at 1,555). M1 (m17 ÷ base decode time,
quad medians) 0.946 / 1.130 / 1.155 → **set closed by rule** (≥ 1.00 on two models); H1, K1, KV1 not adopted. Identity holds on all
three. Four of six predictions hit (M2 head 0.731, M3 fa 0.422 / 0.922 / 0.930, M5, M6); M1 and M4 (Llama-2 token-1 excess ratio 2.29)
missed; Brier 0.16. Median tok/s base → m17 5.92 → 6.37 / 5.13 → 4.88 / 5.11 → 5.44; per-token graph at 1,555 0.931 / 0.971 / 0.964
(*device*). The Llama-2 and DeepSeek loss is a token-1 stall (1.2 to 2.9 s, storage reads) in 5 of 12 m17 runs on those two models, none
in base; K1 (49 to 61 MB lock there, 6.5 MB on Yi) is the suspect, not proven. results.csv rows R77 to R81 backfilled (Annie, 2026-12-08).
Open for the owner: options 1 to 4 in R81-result §5 (lead: record closure + host-only diagnosis of the stall; R82 H1 + KV1 only
under a new prereg if wanted).

| 2026-12-08 | 60 (lead) | R81 scored: set closed (M1 0.946 / 1.130 / 1.155), 4 of 6 hits, Brier 0.16; token-1 stall in m17 on MHA models, K1 suspected. |

## Update 2026-12-08 (owner decision): R81 closure accepted; stall diagnosis to Tom; R82 paused; bottleneck list

Owner, 2026-12-08 ("1과 2를 하고 3번은 잠시 중단합시다. 현재 병목 5가지를 뽑아주고 미치는 영향을 계산해주세요"):
- Option 1: R81's closure accepted as written. No memo-17 switch (H1, K1, KV1) is adopted; choice A's build list stays at no-sub.
- Option 2: Tom diagnoses the token-1 stall in R81's Llama-2 and DeepSeek m17 runs from the JSON, host only (handed over by the main
  session).
  Result: `reports/memo-17-work/tom-r81-stall.md` (script `tom_r81_stall.py`): K1 is the likely cause via memory displacement, unproven; fix = leave `VOLLIE_KV_LOCK` unset (*host* analysis of *device* JSON).
- Option 3 (R82, H1 + KV1 without K1): **paused, not dropped.**
- New: `reports/bottlenecks-2026-12-08.md`, the top five decode bottlenecks on R81's base arm with their impact. FFN mat-vecs 106 / 106 /
  99 ms (55 to 67 % of the graph), attention projections 31 / 53 / 50, clock cap 14 / 22 / 31, outside-graph 10 / 17 / 16, head
  12 / 6 / 19 (*device*). All runtime cuts stacked (mat-vecs and head to the 29.9 GB/s floor, token 1 removed): 8.0 / 6.9 / 7.0 tok/s.
  Read-rate floor on stock bytes: 8.5 / 7.4 / 7.4 tok/s. 12 needs 59 to 69 % of today's bytes, or 43 to 51 GB/s (all *estimated*).

| 2026-12-08 | 61 (lead) | Owner: R81 closure accepted, stall diagnosis to Tom, R82 paused; bottleneck list written (floor 8.5 / 7.4 / 7.4 tok/s, *estimated*). |

## Update 2026-12-08 (owner decision and memo-18): R82 and the goal decision stopped, paradigm round opened

Owner, 2026-12-08: "1, 2 둘다 멈추고 연구를 진행합니다. destructive creative하게, 아예 새로운 연산 시스템이나 체계 혹은 추론 방식을 택하여야 하기 때문입니다". R82 (H1 + KV1) and the goal decision are both stopped; a joint research round, memo-18, on new compute and inference paradigms was opened.

Result: `reports/memo-18-paradigms.md` (Bonnie, joint with Ebony's `reports/memo-18-work/ebony-scout.md`; pricing `memo-18-work/bonnie-pricing.md`; scripts `bonnie_price18.py`, `ebony_ceil18.py`, `ebony_q4ent.py`). Verdict: no paradigm reaches 12 tok/s on all three models, under the terms or under any priced change of terms. Ranked (tok/s, Yi / Llama-2 / DeepSeek, all *estimated*):
1. Whole-SoC lane + width-2 lookahead: 8.6-11.3 / 8.1-10.5 / 8.0-10.4. Needs the owner to reopen the GPU lane closed 2026-11-26; numerics change.
2. Lower-bit new served file + table kernel: 7.0-10.0 / 6.3-8.7 / 6.2-8.6. A new file is the owner's decision.
3. Cool-start + width 2 on CPU: 6.7-7.8 / 6.4-7.4 / 6.2-7.1.

New closures: lossless re-coding (nibble entropy 3.76 bits, *host*, at most about 9 % fewer bytes), Hexagon (llama.cpp PR #17394 data), diffusion models, native low-bit 7B (none exists). Test list T1-T4 for Tom waits for owner decisions; the try list is empty. Open conflict: CAMPAIGN.md's 2026-11-24 note allows prefix reuse in the claim protocol, while memo-15 and memo-16 treat it as open.

Next: the owner decides among (a) reopen the GPU lane, (b) a new served file, (c) admissibility of a cool start, (d) record "no, with numbers". Nothing measured; no device round pending.

| 2026-12-08 | 62 (lead) | Owner stopped R82 and the goal decision, opened memo-18 (paradigms): no paradigm reaches 12 on all three (best 8.6-11.3 / 8.1-10.5 / 8.0-10.4 tok/s, *estimated*); owner decision among lane / new file / cool start / "no". |

## Update 2026-12-08 (owner decision and memo-19): GPU lane reopened as the base; inventions round

Owner, 2026-12-08: "SoC 전체(CPU와 GPU) 사용과 2토큰 동시 검증을 기본으로 깔고 가되, 아예 새로운 방법을 고안해봅시다." The GPU lane (ended 2026-11-26) is reopened as the base (memo-18 paradigm 1: whole-SoC lane + width-2 lookahead); joint round memo-19 was opened to invent new methods on top.

Result: `reports/memo-19-inventions.md` (Bonnie, joint; work files `reports/memo-19-work/`: `bonnie-base.md`, `bonnie_base19.py`, `bonnie_inv19.py`, `ebony-inventions.md`, `ebony_inv19.py`).
- Base re-priced (centre, 32 tokens, *estimated*), Yi / Llama-2 / DeepSeek: cool 9.73 / 9.43 / 8.81; at the 1,555 cap 8.16 / 8.07 / 7.35 tok/s. Largest term: clock state at decode start (the heat comes from the prefill).
- Stacks (cool, *estimated*): S1 (+B1 function split, +B4 head at lane rate, +N4) 11.97 / 11.07 / 10.88; S2 (+N3 3.5-bit GPU shard) 12.58 / 11.63 / 11.46; S3 (+F persistent kernel) 13.60 / 12.40 / 12.19. All need N1 (shared-unpack two-column Adreno kernel); without it S1 is 9.98 / 8.88 / 8.77.
- A paper route to 12 exists but needs nine unbuilt things. P(12 on all three in a claim round) about 0.01 (judgement); P(>= 10 on all three) about 0.10 (judgement). Nothing meets the device-round condition; the deciding unknowns (Adreno 660 second-column cost, clock 10 to 13 s after load) are phone-only.
- Owner decisions (memo section 6): probe-round exception, lane arm outside A', new sidecars, one +5 % budget for lane + B1 + N3, prefix-reuse reading, N7 streaming lag vs the metric clause, whether a below-goal S1 is wanted.
- Test list T1 to T9 (memo section 7; T1, T3, T7 useful regardless); try list D1 to D5 (memo section 8), none proposed for a kit.

Next: the owner answers the section 6 decisions; Tom takes T1, T3, T7 if released. Nothing measured; no device round pending.

| 2026-12-08 | 63 (lead) | Owner reopened the GPU lane as base (whole SoC + width-2 lookahead) and opened memo-19 (inventions): S1 / S2 / S3 cool 11.97 / 11.07 / 10.88, 12.58 / 11.63 / 11.46, 13.60 / 12.40 / 12.19 tok/s (*estimated*, Yi / Llama-2 / DeepSeek), all need N1; P(12 on all three) about 0.01. |

## Update 2026-12-09 (lead): memo-19 host tests and memo-20 (computation-level inventions)

Tom ran memo-19's T1, T3 and T7 on the host (`reports/memo-19-work/tom-host-tests.md`; no device run, no runtime patch; `tools/c3_head_dump.cpp` gained the knob `C3_HEAD_NOTOPK`, unset is byte-identical, checked with `cmp`). Bonnie and Ebony then re-priced the base at his values and added levers (`reports/memo-20-inventions.md`; work files `reports/memo-20-work/`; `joint20.py`, output `joint20-out.txt`).

Tom's results (*host* unless marked; triples Yi / Llama-2 / DeepSeek):
- T1, k = 2: pass (5.00 of 8 operations per extra position, host ratio 1.65). k = 16: **kill met** (best 0.705 to 0.713 per position against the 0.70 line; A78 issue count 0.73 to 0.79, *estimated*).
- T7 (*device* data, no run): **not killed.** 1,555 before second 12 in 0 of 18 released-start runs; at second 12 the A78 cap is 2,150 in 14 of 18 and 2,419 in 4.
- T3: head top-1 on the prompt set 0.349 / 0.449 / 0.457 (kill not met: one subject under 0.40); on the official prompt 0.419 / 0.258 / 0.323 on 31 pairs each (would meet it). The lead reads the prompt set as primary; **owner to confirm.** N7 sketch at rank 256, exact in the 256 rescored: 0.957 / 0.993 / 0.933, **kill met** on Yi and DeepSeek (rank 512: 0.989 / 0.999 / 0.982). N8 hindsight draft: **killed** (agreement share 0.11 to 0.12).

memo-20 (all *estimated*; probabilities are judgement):
- Weights-side reformulations are closed (low rank, delta reuse, progressive precision, layer-shared reads, factored scales; memo section 6, each with its *host* number).
- Best exact stack X1s (output identical): cool 11.68 / 10.80 / 10.87 tok/s. Best without F: X3es 12.13 / 11.29 / 11.34 (spends budget). Only X4 (with F) reaches 12 on all three from a cool start (13.44 / 12.15 / 12.63). At 2,150, T7's usual state, nothing does (X4 12.96 / 11.75 / 12.25). Llama-2 is now the binding subject. On the official prompt's tokens per pass (1.391 / 1.185 / 1.333, *host*) Llama-2 stays near 10.5 tok/s or under.
- P(12 on all three in a claim round): Bonnie 0.005, Ebony 0.01 to 0.02. P(>= 10 on all three): Bonnie about 0.06.

Next: the owner answers decisions 1 to 7 in memo-20 section 7 (Llama-2 on the scored prompt and the head's kill-line reading; probe round; copies; E3 and the budget; identity under a state-dependent design; sidecars; streaming). Tom's test list T10 to T17 (memo-20 section 8) waits for release. No device round pending; nothing measured on the phone.

## Update 2026-12-10 (owner decisions on memo-20 section 7)

Owner, 2026-12-10, verbatim: "1에 대해서는 a로 갑니다. 2에 대해서는 다시 고민해보세요. 3에 대해서는 시도할 여지가 있는 것 같습니다. 4에 대해서는 그것으로 검증이 충분하다고 생각합니다. 5에 대해서는 Ebony의 제안을 따릅니다. 6에 대해서는 전부 허용합니다. 7에 대해서는 권고안을 따르겠습니다".

Record (numbers are those of `reports/memo-20-inventions.md` section 7; sidecar sizes checked against it):
1. **(a): continue toward a below-goal result, reported per model.** This also settles memo-19 item 7: a below-goal stack such as S1 / X1s is wanted. Head kill line: the owner did not answer separately; the lead's reading stands (prompt set primary: kill not met). T11 tests whether Llama-2's official-prompt value is ordinary spread.
2. **Probe round: decided (owner, 2026-12-10, after first returning it to the lead for rethinking; on the lead's proposal: "좋습니다. 이렇게 하죠").** No probe now. Order: (1) Tom first runs host tests T10 to T17 (memo-20 section 8). (2) Then the lead proposes one minimal model-free probe holding only the cells no host test can settle and that every stack depends on: D2 (second column on the Adreno 660, decides N1) and ED1 (start gap / idle-to-cold, decides B7), plus ED4 only if T10 keeps B9 open; ED2 and ED3 only after T12 and T14 pass. The probe goes to the owner as an exception with a pre-registration; the device hold rule is unchanged.
3. **Copies: allowed to try.** A re-laid CPU shard in memory beside the GPU shard (arm A′'s kind of copy) may be built for E6 and G2 on the host, with A′'s fair-comparison rules. Device use still needs a pre-registration.
4. **E3:** the perplexity budget (+5 %, at `-b 512` and `-ub 1`) is a sufficient test; E3 is not excluded. On Yi the budget holds one of G2, N3, E3, chosen after T13 and T15.
5. **Identity under B8′:** Ebony's definition: the text is reproducible given the logged shard design.
6. **Sidecars: all allowed:** N7 rank-512 sketch (41 / 25 / 61 MB, *estimated*), B9's copy (84 / 42 / 134 MB, *estimated*), E3's two integers per model (triples are Yi / Llama-2 / DeepSeek).
7. **Streaming, lead's recommendation adopted:** N7's one-pass hand-over lag is inside the metric clause (CAMPAIGN.md line 51: committed tokens count) under three conditions: a token counts only when it is handed to the app; the timed window ends when the 32nd token is handed over (the last token's exact head inside the window, as priced in memo-19 and memo-20); greedy output identical to stock. The lag (one pass, in ms) is reported beside tok/s in every result. This also settles memo-19 item 6.

Next: Tom runs T10 to T17 on the host (released 2026-12-10; order T10, T11, T16, T17, then T12 to T15). No device round pending.

| 2026-12-09 | 64 (lead) | Tom's host tests T1 / T3 / T7 (k 16 kill met, T7 not killed, head kill reading open, N7 rank 256 and N8 killed) and memo-20: best X1s 11.68 / 10.80 / 10.87 cool, only X4 (with F) reaches 12 on all three cool, nothing at 2,150 (*estimated*); P(12 on all three) 0.005 to 0.02; owner decisions 1 to 7 open. |
| 2026-12-10 | 65 (lead / annie) | CLAUDE.md entry point brought up to date (campaign 3 state through memo-20); no research or device work. |
| 2026-12-10 | 66 (lead) | Owner decisions on memo-20 section 7 recorded: (a) below-goal result wanted, per model; probe round decided as the lead proposed (host tests T10 to T17 first, then one minimal model-free probe as an exception with a pre-registration); copies, E3 on the perplexity budget, B8′ identity (Ebony), all sidecars, N7 streaming lag inside the metric clause. Tom released on host tests T10 to T17; no device round pending. |

## Update 2026-12-10 (memo-21: tokens per pass)

The owner opened the round 2026-12-10: "지금 가장 큰 병목을 해결할 새로운 방법을 고안하고 개발하는 연구". Joint round Bonnie + Ebony; memo: [reports/memo-21-tokens-per-pass.md](reports/memo-21-tokens-per-pass.md), work files in [reports/memo-21-work/](reports/memo-21-work/). Every number below is *estimated* unless marked *host*; nothing ran on the phone. Triples are Yi / Llama-2 / DeepSeek. Numbers checked against the memo (sections 1 and 2, tables).

- **Bottleneck (Bonnie and Ebony, independently):** the weight stream per committed token, 51.0 / 55.5 / 51.2 ms of 86.7 / 94.3 / 92.9 ms per token on X1s at 2,150 MHz (*estimated*). Only tokens per pass has reach: 12 tok/s at 2,150 needs 1.36 / 1.61 / 1.61 tokens per pass (*estimated*).
- **V1 (copy-or-head proposer, rule T's form; *host*, exact):** 11.97 / 10.93 / 11.07 tok/s on X1s at 2,150 (*estimated* from the *host* tokens per pass).
- **B12 (a draft layer with attention, EAGLE form; 133 MB sidecar):** 13.49 / 11.64 / 11.63 at first-token acceptance 0.65 and 14.08 / 12.13 / 12.12 at 0.73 (*estimated*). No acceptance number exists on our states; the 0.73 to 0.81 is *published* for LLaMA2-Chat 7B.
- **V4 (the model's own last layer as the draft layer):** new, unbuilt, no measurement.
- **Closed:** V1', V1b, V1c, V2, V3, B14, B15 (reasons in memo-21 section 6).
- **Judgement:** P(12 on all three in a claim round) 0.01 (both researchers).
- **Test list T18 to T23 and try list ED5** are in memo-21 section 8; none run except as noted below. No device round is pending.

Owner decisions, 2026-12-10:
1. A draft layer of this size (B12, 133 MB) is allowed as a trained guess head / sidecar.
2. Training text is openly licensed text only; ShareGPT is not used for training.

Lead, 2026-12-10: the public checkpoint yuhuili/EAGLE-llama2-chat-7B is Apache-2.0 (checked 2026-12-10) and is used as a host test (T20) only. The owner approved running T19 and T20 on Llama-2 now; Tom has them queued first. T20 results are not reported yet and are not recorded here.

| 2026-12-10 | 67 (lead) | memo-21 joint round committed: bottleneck is weight touches per committed token; V1 11.97 / 10.93 / 11.07, B12 13.49 / 11.64 / 11.63 at 0.65 (*estimated*), V4 unbuilt; P(12 on all three) 0.01; T18 to T23, ED5. Owner decisions: B12-size draft layer allowed; openly licensed training text only. T19 and T20 (Llama-2, host) queued with Tom, not reported. |

## Update 2026-12-10 (T20: public EAGLE layer on Llama-2; lead's verdict)

Tom's T19 (every-position dump; knobs `C3_HEAD_ALLPOS`, `C3_HEAD_FORCE`, `C3_HEAD_SYSTEM` in `tools/c3_head_dump.cpp`, unset = byte-identical by `cmp`) and T20 (public `yuhuili/EAGLE-llama2-chat-7B`, Apache-2.0, on our Llama-2 Q4_0 states) are in `reports/memo-21-work/tom-t19-t20.md` and `tom-t20-out.txt`. All numbers *host* (relative only); nothing ran on the phone.

- **B12's kill is not met on Llama-2.** Kill lines: under 0.60 on the set, or under 0.45 on the scored prompt's host text. Layer values are above both lines in every arm (0.60 set, 0.45 scored prompt).
- **Plan value (lead):** Q4_0 layer, no system prompt, sketch read-out. First-token agreement **0.680** on the set (Q4_0 full head 0.6800; the rank-512 sketch costs under 0.001 for fp16), **0.774** on the scored prompt's host text, **0.645** on the phone's text (*host*; 31 pairs on the last two, one pair = 0.032).
- **The system-prompt arm is not the plan value.** It gives 0.743 on the set (Q4_0, 0.7427) but changes the served text. With it the scored prompt falls (fp16 0.613).
- **Quantising costs little:** Q8_0 within 0.002 of fp16; Q4_0 −0.006 on the set (0.6858 to 0.6800); rank-512 sketch read-out under 0.006 in every arm.
- **Rule T on top of the layer lowers agreement** (fp16 set 0.6858 to 0.6341, about −0.05). V1 applies only to the one-state head.
- **Against the lines:** 0.680 is above X3es's 0.62 and below the 0.71 that X1s needs at 2,150 on Llama-2 (memo-21 section 4).
- **Still open:** Yi and DeepSeek (T23 needs training; the owner allows only openly licensed text); the layer's ms on the phone (ED5); Q8 activations and the tree, which were not modelled (fp32 arithmetic on fp16 states; only the first token scored).
- **T11:** kill **met**. After the 3,000-prompt retrain Llama-2's official value is 1.2308 tokens per pass and 5.6 % of all windows lie below it (`memo-20-work/tom-host-tests-20.md`). Llama-2 is planned at the official value 1.2308 (*host*).

| 2026-12-10 | 68 (lead) | T19 and T20 reported (Tom, host): B12 kill not met on Llama-2; plan value 0.680 set / 0.774 scored / 0.645 phone text (Q4_0 layer, no system prompt, sketch read-out; 0.743 with system prompt is not the plan value); rule T on the layer lowers agreement; 0.680 is above X3es 0.62, below X1s 0.71; T11 kill met, Llama-2 at 1.2308. Open: Yi and DeepSeek, ED5, Q8 activations. |
| 2026-12-11 | 69 (lead) | memo-20 T12 to T17 scored and T23 Yi reported (Tom, host): T12 identity holds, per-block kernel 1.17 to 1.18 x 0017 (CPU side closed for that form), group-of-8 0.98 to 1.00 (adoptable once in patch 0025); T13 not killed (1.0124 / 1.0123 / 1.0120 at -b 512); T14 not killed (6.0 of 8, 0.777 x 0017); T15 kill met on DeepSeek (1.0347); T17 not killed; T23 Yi kill met (0.342 against 0.55). DeepSeek and Llama-2 control still running. |
| 2026-12-11 | 70 (lead) | T23 DeepSeek and Llama-2 control reported (Tom, host): DeepSeek kill met (0.387 against 0.55); Llama-2 control 0.386 against the public layer's 0.680, so B12's shortfall is the training, not the layer. Training-data decision open with the owner (deferred to this result, owner 2026-12-11). |
| 2026-12-11 | 71 (lead) | Owner approved T24 (Llama-2, about 10x open training text, streamed); rule written (0.55 on the set, Q4_0 layer, no system prompt); handed to Tom. |
| 2026-12-12 | 72 (lead) | T24 reported (host): Llama-2 layer on 5.05 M open reply positions reaches 0.5343 on the set (Q4_0, no system prompt) against the 0.55 line: kill met. From 0.386 (T23), half the gap to the public layer's 0.680; held-out flat at 0.48 over the last two shards; rule T on top 0.5538 (not the rule's measure). B12 closed on open text at this scale; Yi and DeepSeek not run. Tom's agent lost to a session restart; the queue finished on its own; lead wrote the result. |
| 2026-12-12 | 73 (lead) | Owner: try further. T25 written (Llama-2, continue from T24, second pass plus oasst2's new English trees; 0.55 line, Q4_0 layer, set); handed to Tom. |

## Update 2026-12-11 (memo-20 T12–T17 scored; T23 Yi)

Lead's verdicts on Tom's host tests (all *host*; sources `reports/memo-20-work/tom-host-tests-20.md`, `reports/memo-21-work/tom-t23.md`). Patches 0023 to 0026 and the scripts are committed with this block.

- **T12 (E6):** per-chunk identity holds at `-b 512`, `-ub 32`, `-ub 1` on Llama-2 and Yi. The per-block kernel runs at 1.17 to 1.18 x 0017 (medians at load 15; best/best 1.13 to 1.17 at load 46 to 52), so the CPU side is closed for that form. The group-of-8 form runs at 0.98 to 1.00 (medians 0.977 to 0.997), under 1.05, and is adoptable once written into patch 0025 (the hook calls the per-block form today).
- **T13 (G2):** not killed. `-b 512` ratio 1.0124 / 1.0123 / 1.0120 (Yi / Llama-2 / DeepSeek); `-ub 1` (10 chunks, a deviation from 40) 1.0215 / 1.0078 / 1.0103. N3 not built.
- **T14 (G2 kernel):** not killed (6.0 of 8 ops; 0.777 x 0017).
- **T15 (E3):** kill met on DeepSeek (1.0347 against the 1.02 line), so E3 is closed for DeepSeek. Yi 1.0153 and Llama-2 0.9992 pass. Greedy replies differ (identical replies 1, 2, 0 of 32 for Yi, Llama-2, DeepSeek).
- **T17 (B7 numerics):** not killed (B7 / stock 0.9982 to 0.9999); greedy tokens not run.
- **T23 Yi:** kill met. The trained draft layer reaches 0.342 held-out on the set against the 0.55 line (one-state head 0.349); train 0.694 at epoch 6 (overfit). Data: 444,254 reply positions of openly licensed text (oasst1 Apache-2.0 rev fdf72ae0, dolly-15k CC BY-SA 3.0 rev bdd27f4d; 3,000 pairs). The lead reads this as B12 closed on Yi at one night's open data, not closed as an architecture. Pass cost by count 5.5 to 6.7 ms with overlap (*estimated*). *Added 2026-12-11 (lead):* DeepSeek kill met (0.387); the Llama-2 control gives 0.386 against the public layer's 0.680 on the same set, so the shortfall is the training, not the architecture (data amount and recipe not separated). See tom-t23.md.
- **Open owner decision:** more training data needs about 45 GB of fp16 states (lead's figure, *estimated*; tom-t23.md records 46 GB free falling to 41 GB for the 688,139-row dump) against 41 GB free, so streamed training or lower-precision storage is needed.
  *Owner, 2026-12-11: the decision waits for the Llama-2 control (same text and recipe against the public layer's 0.686). Nothing is expanded or built for it before then.*
  *Added 2026-12-11 (lead): the control has reported (above); the decision is now open with the owner. Free disk is 28 GB (*host*, `df`), less than the 41 GB above.*
  *Owner, 2026-12-11: approved T24: Llama-2 only, about 10 times the T23 data (about 4.8 M reply positions of the same openly licensed text, oasst1 + dolly-15k, records with embedded role markers or special tokens dropped), streamed so the states never all sit on disk; same layer, same evaluation as T23/T20. Rule written before the run (lead): **pass** if the Q4_0 layer, no system prompt, reaches 0.55 or more top-1 on the set, then Yi and DeepSeek follow; **kill** if under 0.55, then B12 is closed on open text at this scale. In between nothing: 0.55 is the line. Budget about one day of laptop time.*
  *Added 2026-12-12 (lead): T24 kill met, 0.5343 (see tom-t24.md). B12 on open text is closed at this scale.*
  *Owner, 2026-12-12: try further ("시도할 여지가 있다면 해서 나쁠 건 없을 것 같습니다"). Lead's plan, T25: Llama-2 only, continue from T24's layer (weights only, new optimiser and a new cosine schedule), one more pass over T24's 39,389 pairs re-dumped, plus the English trees of oasst2 not in oasst1 if its licence is Apache-2.0 (checked before use; same filters as T24). This separates "the schedule ended" from "the text ran out". Rule written before the run (lead): **pass** if the Q4_0 layer, no system prompt, reaches 0.55 or more top-1 on the set, then Yi and DeepSeek follow with the same recipe; **kill** if under 0.55, then B12 is closed on open text. Budget about one day of laptop time.*

## Update 2026-12-13 (owner decision): T25 stopped and discarded; memo-22 opened

Owner, 2026-12-13: "T25는 비효율이 너무 큰 것 같습니다. 관련 내용 및 작업을 폐기하여 디스크 공간을 확보하고 Bonny와 Ebony에게 각각 연구를 시키세요."

- **T25 stopped at 22:15 KST, unscored** (no pass or kill: the rule's measure, top-1 on the set, was never run). Progress at the stop: shards 0 to 5 of 27 trained, shard 6 dumping; training held-out top-1 0.4131 / 0.4142 / 0.4239 / 0.4183 / 0.4293 after shards 0, 2, 3, 4, 5 (*host*; T24's held-out was 0.481). About 23 of the 52 hours since the start were idle: the queue waited for 13 GB free disk between shards. Logs kept: `reports/memo-21-work/tom-t25-queue.log`, `tom-t25-train.log`, `tom-t25.md`.
- **Deleted (untracked lab files):** `lab/c3/head/m21/llama2-t25` (4.5 GB: states, layer, shards), `lab/c3/t25` (T25 pairs), `lab/c3/t25-dl` (oasst2 download). Free disk 13 to 18 GB. T23 and T24 lab files are kept (about 22 GB: `lab/c3/head/m21/{yi,llama2,deepseek,llama2-t24}`).
- *Added 2026-12-13 (owner approved): T23/T24 training states deleted too (`{yi,llama2,deepseek}/train.a16`, `llama2-t24/state.pt`, about 18 GB); the trained layers (`draft.pt`, 4 x 0.9 GB) and the set's evaluation states are kept for evaluation and as a starting point. Free disk 36 GB.*
- **B12 by more open-text training at this scale is not pursued further.**
- **memo-22 opened:** separate briefs to Bonnie and Ebony (work files in `reports/memo-22-work/`).

| 2026-12-13 | 74 (lead) | Owner: T25 stopped and discarded as inefficient (unscored; held-out 0.4293 after 6 of 27 shards, *host*); 4.6 GB of T25 lab files deleted; memo-22 opened with separate briefs to Bonnie and Ebony. |

## Update 2026-12-13 (memo-22: Bonnie and Ebony, separate briefs)

Work files: `reports/memo-22-work/bonnie.md`, `reports/memo-22-work/ebony.md` (scripts and outputs beside them). All tok/s *estimated* (memo-21's model unchanged); nothing ran on the phone; triples Yi / Llama-2 / DeepSeek.

- **Ebony (no training on our data):** nothing reaches 12 on all three. Best A1 (public EAGLE layer on Llama-2 + V1 on Yi and DeepSeek) 11.97 / 11.82 / 11.07 at 2,150, 12.10 / 12.00 / 11.17 cool; with G2 12.30 / 12.11 / 11.33. DeepSeek is the hole (needs 0.71, head 0.457, E3 closed). Public heads exist for Llama-2 only (search, not a full listing). Closed: 1B same-tokenizer drafters, training-free tree proposers at one guess (0.25 to 0.33, *host*), logit bonus. New untested A2: transplant the Llama-2 layer through two linear maps (ET12, one hour). Tests ET12 to ET16.
- **Bonnie (cheaper training):** 0.71 on open text is out (+0.148 per tenfold of data, *host*, two points; about 13 laptop-days per subject). Best one night (own greedy replies, int8 states, EAGLE's lr and batch): 0.50 / 0.54 / 0.54 ± 0.05. Top recommendation: half-width layer (about 43 MB, +2.5 to +3 ms per pass) lowers the 12 tok/s line at 2,150 to 0.40 / 0.65 / 0.65 on X1s. int8 states safe (*host*). Only route to 0.71: fine-tune the public layer, Llama-2 only. Tests T26, T27a to c, T28, T29.
- **Judgement:** P(12 on all three) about 0.01 (Ebony), P(0.71 on Llama-2 and DeepSeek) 0.02 or less (Bonnie).
- **Owner decisions open (lead's merge of both lists):** (1) the public Llama-2 layer (third-party, ShareGPT-trained) as shipped sidecar or as a fine-tune start; (2) the model's own greedy replies to openly licensed prompts as training text; (3) any training after today's stop: short tests (ET12 1 h, T27c 1.5 to 3 h, T26 4 h) and possibly two to five nights per subject; (4) a sidecar for one subject of three under the generality rule. Nothing is handed to Tom before these answers.

| 2026-12-13 | 75 (lead) | memo-22 work files committed (Bonnie, Ebony separately): no route to 12 on all three; Ebony A1 11.97 / 11.82 / 11.07 at 2,150; Bonnie half-width layer lowers the line to 0.40 / 0.65 / 0.65; four owner decisions open. |

## Update 2026-12-13 (owner decision): draft family set aside; memo-23 opened

Owner, 2026-12-13, after memo-22: "이 방법 말고 다른 방법을 택해야 할 것 같습니다. 아예 새로운 방법을 고안해보세요." The draft / speculation family (B12, public heads, V1, retrieval and tree proposers, layer-skip self-draft, A2, half-width layers) is set aside as the main line; memo-22's four owner decisions lapse with it. memo-23 opened with two lenses: Bonnie the system and hardware side (how bytes reach the compute), Ebony the inference and model-math side (what is computed per token). Work files: `reports/memo-23-work/`.

| 2026-12-13 | 76 (lead) | Owner set the draft family aside; memo-23 opened (Bonnie system/hardware, Ebony inference/model math). |

## Update 2026-12-13 (memo-23 reported: Bonnie system side, Ebony inference side)

Work files: `reports/memo-23-work/bonnie.md`, `reports/memo-23-work/ebony.md` (scripts and outputs beside them). All tok/s *estimated*; nothing ran on the phone; triples Yi / Llama-2 / DeepSeek at 2,150 MHz.

- **Bonnie:** read rate closed as a route (bus at full LPDDR5 nominal: 11.84 / 10.04 / 10.23); idle units closed (results return through DRAM; upstream Hexagon is v73+, the 888 is v68). Top idea **B16**: column-sparse lane at one position per pass, no guess (TEAL rule, body bytes 0.627 / 0.703 / 0.703, *host* 2026-11-22). C1 12.39 / 10.05 / 10.14; C2 (+F) 14.53 / 11.41 / 11.43; C2b (+B1, F, E6 index) 15.82 / 12.29 / 12.19, about eight unbuilt pieces. Deciding unknown: Adreno 660 cost per touched weight on a strip kernel. Tests T30 to T35, device cells D6 to D8. Side finding: R81's token-time spread is bursts of slow mat-vecs (1.9 / 2.1 / 2.1 ms per token), not page faults.
- **Ebony:** top idea **DD** (demand-driven decode: the app's 32nd graph is never read; bit-identical) about −3 ms per metric token (+3 % on any base; C2b + DD about 16.3 / 12.7 / 12.6); collides with campaign 2's decision 3 ("unused final decode included"); ET17 checks the premise. **LS** (linear surrogate for attention sublayers): host screens Llama-2 4 sublayers 0.995, DeepSeek 4 sublayers 1.038; about −1 ms beyond E3; Yi not run. Fourteen inference-side ideas closed (memo §4.2), including MoE-ification and head gating. Tests ET17 to ET20.
- **Lead's reading:** only reading fewer bytes per token or more tokens per read can pass 12; restructuring the compute alone stays under the read-rate floor (8.5 / 7.4 / 7.4). B16 is the main line; the only paper route to 12 on all three is C2b (+ DD), with thin margin and many unbuilt pieces. P(12 on all three) about 0.01 (both). Cheap first checks, host only: T32 (Adreno column cost by operation count), T30 (TEAL frontier on the frozen files), ET17 (app loop, one hour).
- **Owner decisions open:** (1) base width 1 for B16 instead of the 2026-12-08 width-2 base; (2) the TEAL rule spending most of the +5 % budget; (3) DD against campaign 2's decision 3 (a measurement-clause change); (4) LS's fitted matrices as a sidecar; (5) release T32, T30, ET17 to Tom.

| 2026-12-13 | 77 (lead) | memo-23 reported: Bonnie B16 column-sparse lane (C2b 15.82 / 12.29 / 12.19, *estimated*), read rate and idle units closed; Ebony DD (−3 ms, needs a ruling against campaign 2 decision 3) and LS screens; P(12 on all three) about 0.01; five owner decisions open. |

## Update 2026-12-14 (owner decisions on memo-23)

Owner, 2026-12-14: "Tom에게 넘기세요. 3번을 제외하고 전부 허용합니다." Record (numbering of the 2026-12-13 memo-23 block):
1. **Base width 1 for B16: allowed** (replaces the 2026-12-08 width-2 base for this line).
2. **TEAL column rule may spend most of the +5 % budget: allowed.**
3. **DD: not allowed.** Campaign 2's decision 3 stands (the unused final decode is included in the metric). ET17 and ET18 are dropped with it, and DD is removed from every stack (C2b stays 15.82 / 12.29 / 12.19, *estimated*).
4. **LS's fitted matrices as a sidecar: allowed.**
5. **Host checks to Tom: released.** T32 (Adreno strip-kernel cost by operation count under PoCL) and T30 (column rule on the frozen served files); pass and kill lines as written in `reports/memo-23-work/bonnie.md` section on tests, before any run. ET17 is not run (moot after 3).

| 2026-12-14 | 78 (lead) | Owner on memo-23: width-1 base, budget for the column rule, LS sidecar allowed; DD refused (campaign 2 decision 3 stands; ET17/ET18 dropped); T32 and T30 handed to Tom (host). |

## Update 2026-12-14 (T32 scored; T30 queued)

Source: `reports/memo-23-work/tom-t30-t32.md` (Tom, *host*).
- **T32: pass (lead), with a declared deviation.** Identity holds (0 differing elements in 12 runs: two shapes, keep 1.0 and 0.6, three seeds, served Llama-2 Q4_0 rows; the check catches an fma swap, 9,348 of 11,008 differ). Count 1.056 to 1.064 operations per touched weight against the noshuffle row kernel (1.068 to 1.076 counting the row kernel's divergent load) against the ≤ 1.25 line. Deviation: counted on LLVM IR from clang's OpenCL front end (both kernels same compiler, -O2), not under PoCL (Docker did not answer). A count, not a timing; occupancy (4x fewer work items), buffer vs image loads and Adreno's compiler are left to device cell D6.
- **T30: no verdict yet.** Tool identity at `-b 512` passed on Llama-2 (KleidiAI stock values reproduced). Cells queued detached (`tom_t30.sh`, waits for load average under 6; the laptop is loaded by another of the owner's jobs since about 23:24). ETA about 4 to 5 h of idle laptop (*estimated*); progress `reports/memo-23-work/t30-logs/times.txt`. Lines (pass at stock × 1.045, kill above × 1.05) are in the report.

| 2026-12-14 | 79 (lead) | T32 pass (identity exact; 1.056 to 1.064 ops per touched weight against ≤ 1.25, *host* count on clang IR, not PoCL); T30 queued behind the laptop's load, no verdict. |

## Update 2026-12-14 (T30 paused for chatfly; memo-24 opened)

Owner, 2026-12-14: "다른 세션에서의 chatfly 실험이 끝나면 우리 실험을 시작합시다. 그동안 ebony와 bonnie에게 새로운 방법을 고안하게 하십시오."
- T30 paused at 20:4x KST with SIGSTOP (queue and the running DeepSeek `-ub 1` cell; Llama-2 cells are done, logs in `reports/memo-23-work/t30-logs/`). A detached watcher resumes it with SIGCONT once no chatfly process has been seen for 10 minutes; both events are written to `t30-logs/times.txt`. The paused cell keeps its progress.
- Before that (2026-12-14 17:5x), the owner had two Android emulators (hy_test, hy_tab) stopped by the lead at the owner's request so T30 could start.
- memo-24 opened: Bonnie (bytes and data layout around B16), Ebony (ideas from other fields; restating the problem). Desk work only while the laptop is busy. Work files `reports/memo-24-work/`.

| 2026-12-14 | 80 (lead) | T30 paused for the owner's chatfly run (auto-resume when chatfly is idle 10 min); memo-24 opened (Bonnie bytes/layout, Ebony other fields), desk work only. |

## Update 2026-12-14 (memo-24 reported: Bonnie bytes/layout, Ebony other fields)

Work files: `reports/memo-24-work/bonnie.md`, `ebony.md` (scripts beside them). All tok/s *estimated*; no model, perplexity or device run. Triples Yi / Llama-2 / DeepSeek at 2,150 MHz.
- **Both:** no new mechanism gives Llama-2 and DeepSeek real margin; P(12 on all three) 0.01 to 0.02 (judgement).
- **Bonnie:** byte-only cuts saturate on C2b (GPU and CPU near arithmetic-bound; bytes × 0.9 worth +0.84 tok/s on Llama-2). C2b's margin (2.0 / 1.3 ms) is smaller than two unpriced terms carried from R81 (token-1 excess 3.35 / 3.5 ms, spread). Live: PD (prefill run as decode passes, −1.8 / −3.35 / −3.5 ms if the excess exists on the lane), KS (k and v on GPU, CPU attends earlier positions; C2 + KS 15.76 / 12.25 / 12.16), MS (open), HR (needs an owner reading), S1 (insurance). Stack Z5 = C2 + KS + PD 16.22 / 12.78 / 12.70; F required at 12. Missing piece found in C2/C2b (GPU-side threshold test). memo-23 T31 withdrawn (closed by memo-08 T3). Tests T36 to T41.
- **Ebony:** GR (graded-precision column reads from the frozen nibbles; published GRINQH, desktop GPUs): on C2b 16.62 / 12.79 / 12.67 at split-plane kernel cost 1.00, loses at 1.15 (break-even 1.09 to 1.12); equal-energy-equal-perplexity untested. Smaller: GR-kv about −2 ms, LD −0.5 to −1.7 ms, PD (rule off above batch 1). Closed: static centring, prompt-mean reference, ASTC, scale block skip, rotations. Tests ET21 to ET26.
- **T30 partial (*host*, `-ub 1`, 40 chunks, not scored; verdict after `-b 512`):** Yi 42 % 1.0379; Llama-2 40 % 1.0459 (pass line 1.045); Llama-2 35 % 1.0237. At 35 %, C2b is 15.82 / 11.81 / 12.19.
- **Open for the owner:** PD's reading of the both-settings rule; HR (budget spend, bilingual cost); release of desk tests to Tom (ET22 split-plane kernel count, T41 PD desk check, T38 KS).

| 2026-12-14 | 81 (lead) | memo-24 reported: no new margin for Llama-2/DeepSeek; best paper stacks Z5 16.22 / 12.78 / 12.70 and C2b+GR 16.62 / 12.79 / 12.67 (*estimated*, conditional); T30 partial Llama-2 40 % at 1.0459 `-ub 1`; owner questions PD, HR, desk tests. |

## Update 2026-12-15 (T30 scored; owner decisions on memo-24)

**T30 (lead's verdict, *host*; ratio to same-build stock, `-ub 1` 40 chunks / `-b 512` full set; pass ≤ 1.045 at both, kill above 1.05 as written).** All cells finished 01:15 (chatfly ended about 21:37; the watcher resumed T30 at 21:47).

| subject | cell | `-ub 1` | `-b 512` | verdict |
|---|---|---|---|---|
| Yi | 42 % | 1.0379 | 1.0212 | **pass** |
| Llama-2 | 40 %, k v dense | 1.0459 | 1.0329 | not pass (`-ub 1` over 1.045), not killed |
| Llama-2 | 35 %, k v dense | 1.0237 | 1.0179 | **pass** |
| DeepSeek | 40 %, k v dense | 1.0326 | 1.0470 | **not pass** (`-b 512` over 1.045), not killed (under 1.05) |

Consequences (*estimated*, memo-23/24 models): Llama-2 runs at 35 % (C2b 11.81, Z5 12.26). DeepSeek has no passing cell; its usable share lies below 40 % and was not measured, so its C2b 12.19 and Z5 12.70 are upper values that do not hold. B16 is kept, but no priced stack now reaches 12 on Llama-2 and DeepSeek with a measured cell.

**Owner, 2026-12-15, on memo-24:** "1. 허용합니다. 2. 맞습니다. 3. 검토를 진행하세요."
1. Desk tests released to Tom: ET22 (split-plane kernel count), T41 (PD desk), T38 (a) (KS schedule, no build).
2. PD reading confirmed: a rule that is off above batch 1 (prefill) needs to hold the budget at single-token decode only, because prefill numerics are then stock (the both-settings rule binds only rules active at both).
3. HR review proceeds (Ebony reviews; T40 on existing set dumps).

| 2026-12-15 | 82 (lead) | T30 scored: Yi 42 % pass; Llama-2 35 % pass, 40 % not; DeepSeek 40 % not pass (1.0470 at `-b 512`). Owner: desk tests ET22, T41, T38a to Tom; PD reading confirmed; HR review opened. |

## Update 2026-12-15 (Tom's desk tests ET22, T41, T38a scored)

Source `reports/memo-24-work/tom-desk24.md` (*host* counts, *estimated* schedule). Lead's verdicts against the written lines:
- **ET22: not pass, not killed.** Identity exact (0 of 36 GPU runs, 360 CPU runs differ; control sensitive). GPU count 1.116 at T32's 8-row work item (pass ≤ 1.05, kill > 1.12); CPU 1.20 to 1.21 (pass ≤ 1.10; a lower bound). GR is closed on the CPU; GR on the GPU shard alone stays open at low priority (0.004 under the kill line; the 2-bit lookup counted as one operation).
- **T41: pass.** The app sends the prompt as one decode call with logits on the last token; a one-line env knob in `llama_context::decode` (ubatch 1) would give PD without an app change (proposed, not built). Heads at positions without logits are already pruned.
- **T38 (a): pass on C2's schedule.** KS gains 3.15 / 2.71 ms per token (Llama-2 / DeepSeek, 2,150, with F); GPU idle before `o` ≤ 0.1 ms in 100 % of layers. Without F the idle condition fails; Yi loses 2.1 to 3.5 ms in most rows (KS is not for Yi).
- Tracked change: `tools/c3_k1v_bench.c` gained variant `k1p` and switches `K1V_SHARE2`, `K1V_WARM_ONLY` (existing variants unchanged, identity holds).

| 2026-12-15 | 83 (lead) | Tom's desk tests: ET22 not pass (CPU 1.20 against 1.10; GPU 1.116), GR closed on the CPU; T41 pass (PD as a runtime-only knob); T38a pass (KS −3.15 / −2.71 ms on Llama-2 / DeepSeek with F). |

## Update 2026-12-15 (HR review: closed)

Source `reports/memo-24-work/ebony-hr.md` (Ebony; *host* on dumped positions, not perplexity).
- **T40 as written: kill met on all three in all four cells.** Best cell (hot 0.5, rank 512) loses 0.138 / 0.080 / 0.258 nat (kill > 0.01), argmax agreement 0.987 / 0.987 / 0.976. Cause: the N7 sketch ranks rows but puts the true token's logit about 9.6 nat low (Llama-2), so every cold next token costs 8 to 11 nat.
- Chinese arm (oasst1 Chinese, Apache-2.0, beside the lines): 3.50 / 4.03 / 1.72 nat at hot 0.5; other languages 1 to 4.5 nat. A fixed hot set is not inside the budget's intent on these subjects.
- Variant HR+R (exact rescoring of the sketch's best 256 cold rows) is the closed screen class; out-of-calibration text still pays 0.13 to 0.83 nat. Not opened.
- **Lead: HR closed.** The 3.0 GB of new dumps for this check (`lab/c3/head/m21/*/{zh24,x24}.*`) deleted; texts kept.

| 2026-12-15 | 84 (lead) | HR closed: T40 kill met on all three (0.080 to 0.258 nat on English, 1.7 to 4.0 nat on Chinese); HR+R not opened. |

## Update 2026-12-15 (T42 written before the run: DeepSeek's column-rule cell)

Owner approved ("좋습니다"). **T42 (Tom, host):** T30's method and tools unchanged, DeepSeek served unmodified, k and v dense, cells 38 % and 35 %; `-b 512` full set first (it bound at 40 %), then `-ub 1` 40 chunks. Lines written now: a cell **passes** at ≤ same-build stock × 1.045 at both settings (9.1652 / 8.6465); DeepSeek's B16 share is the largest passing cell. **Kill:** 35 % above × 1.045 at either setting → B16 has no measured DeepSeek cell at or above 35 %, and no B16 stack reaches 12 on DeepSeek. Runs wait for a quiet laptop (load gate, one cell at a time).

| 2026-12-15 | 85 (lead) | T42 written and handed to Tom: DeepSeek column-rule cells 38 % and 35 % (pass ≤ × 1.045 at both settings; kill if 35 % fails). |

## Update 2026-12-15 (T42 scored: DeepSeek at 38 %)

Source `reports/memo-24-work/tom-t42.md` (*host*). Ratios to same-build stock (`-b 512` full / `-ub 1` 40 chunks): 38 % 1.0385 / 1.0237, 35 % 1.0259 / 1.0170. **Both pass; DeepSeek's B16 share is 38 %; kill not met.** `-b 512` binds at every level. Deviation: `tools/c3_colskip.py` gained the 0.38 level in its calibration list `QS` (one line; existing tables unchanged); the re-run calibration `thr8` equals T30's `thr6` exactly at every shared level.

Measured shares now: Yi 42 %, Llama-2 35 %, DeepSeek 38 %. Z5 (C2 + KS + PD) at these shares, 2,150 MHz: 16.22 / 12.26 / about 12.5 tok/s (*estimated*; DeepSeek by the lead's interpolation between the 40 % row and the 35 %-per-point cost seen on Llama-2, not re-run in Bonnie's script). Every row still needs F (unbuilt) and assumes the token-1 excess is gone and the kernel costs hold (at kg 1.5 / kc 2.1: about 14.9 / 11.3 / 11.6). The remaining unknowns are phone-only.

| 2026-12-15 | 86 (lead) | T42: DeepSeek 38 % passes (1.0385 / 1.0237), share 38 %; Z5 at measured shares 16.22 / 12.26 / about 12.5 (*estimated*), conditional on F and phone-only unknowns. |

## Update 2026-12-15 (R83 model-free lane probe: draft for the owner)

Owner approved drafting (2026-12-15, "좋습니다. 진행하죠"). Draft `prereg/R83-probe-lane-draft.md` (not committed, not tagged, nothing built; scoring script `reports/memo-24-work/clyde_r83_z5.py`, loads `bonnie_price24.py` unchanged). R83, because R82 (H1 + KV1) is paused, not dropped. Kit r46, no model. Cells: A (D6, strip kernel against row kernel on the Adreno 660: pass kg ≤ 1.30 and bus sum ≥ 38 GB/s; kill kg > 2.0 or sum < 38; Llama-2's Z5 falls under 12 above kg 1.40), B (F, persistent strip kernel: pass join ≤ 10 µs and rate ≥ 0.90; kill join > 18 µs or rate < 0.80; host identity gate before upload), C (start state, proxy: token-1 excess with prefill as decode passes, pass ≤ 50 ms and ≤ 1,000 major faults, kill > 107 ms or > 5,000; clock in the decode window, pass no step below 2,150 in ≥ 8 of 10, kill ≤ 1,555 in ≥ 3 of 10). Z5 reference 16.22 / 12.26 / 12.50 (*estimated*). Four questions are open with the owner (draft §9): D6 replacing D2 and ED1, E6 strip scales on the GPU (ED2), block B's build risk, block C's memory. No device round is pending until the owner accepts the draft.

| 2026-12-15 | 87 (lead) | R83 model-free probe drafted (D6 kg, F, start state: token-1 proxy and clock), with pass and kill lines mapped to Z5 16.22 / 12.26 / 12.50 (*estimated*); not committed; four owner questions open. |

## Update 2026-12-15 (owner decisions on the R83 draft)

Owner, 2026-12-15: "좋습니다. 권고대로 하죠" (the lead's recommendations on draft §9): (1) D6 replaces D2, ED1 left out; (2) E6 strip-scales kernel (ED2) added to block A as a third kernel; (3) if B fails its host gate, the round runs with A and C only (amendment before upload); (4) block C's about 3.9 GB peak accepted (other apps closed before the run; results saved after every block). Next: Clyde folds these into the pre-registration (E6 lines written before any build result is seen); Tom builds kit r46 (patch 0027, knob off by default, identity checks); the final pre-registration with hashes is committed and pushed before upload; the owner creates `prereg-R83`.

| 2026-12-15 | 88 (lead) | Owner accepted the lead's recommendations on the R83 draft (D6 for D2, E6 kernel added, A+C fallback, 3.9 GB peak); Clyde finalises, Tom builds kit r46. |

## Update 2026-12-15 (kit r46 built; R83 pre-registration final with hashes)

Kit r46 built by Tom (`reports/memo-24-work/tom-kit-r46.md`): identity with the knob unset (per-chunk perplexity equals r45, *host*), E6 and B host gates pass (A + C fallback not needed). APK sha256 `edd5ca56…d0b8`. Lead filled the hashes into `prereg/R83-probe-lane.md` and recorded four pre-data changes in a dated note (correctness rule against a half-rounded reference at 1e-4; A2 runs K1; block C load phase ends after 188 passes; file names). No band, pass or kill line changed. **This commit is the one for the owner's tag `prereg-R83`.** Upload to `HoeioUser/vollie-kits` `r46/` follows the tag.

| 2026-12-15 | 89 (lead) | Kit r46 built (identity and host gates pass); R83 pre-registration final with hashes and a dated pre-data note; ready for tag `prereg-R83`, then upload. |

## Update 2026-12-15 (R83 tagged and uploaded)

The owner created `prereg-R83` at `8e2c407` (checked with `git ls-remote`). The lead uploaded kit r46 to `HoeioUser/vollie-kits` as `r46/` (APK, `BUILD-r46.txt`, `SHA256SUMS`) with the owner's token (not stored). R83 is ready for the owner's phone run (pre-registration §8).

| 2026-12-15 | 90 (lead) | `prereg-R83` tagged by the owner; kit r46 uploaded to HF `r46/`; R83 waits for the owner's phone run. |

## Update 2026-12-15 (kit r47: R83 amendment 1)

Owner allowed automatic result upload from research kits (ADB not available). Kit r47 = r46 + upload of the saved report to the private HF repo `HoeioUser/vollie-results` (`r83/`), after the last block; all 14 native libraries and `classes.dex` byte-identical to r46 (`reports/memo-24-work/tom-kit-r47.md`). Fine-grained token (write to `vollie-results` only; `vollie-kits` blocked, checked by the lead), injected at build, in no tracked file. `prereg/R83-amendment-1.md` records the change; no cell, band or line changed. Upload of `r47/` follows this push; the owner tags `prereg-R83-a1` on this commit.

| 2026-12-15 | 91 (lead) | R83 amendment 1: kit r47 (auto-upload to `vollie-results`, native libs identical to r46). |

## Update 2026-12-15 (memo-25: Bonnie's re-price and build plan; Ebony's column-rule review; T-A1, T-C, T-B written before the runs)

Sources `reports/memo-25-work/bonnie.md`, `ebony.md` (all *estimated* unless *host*).
- **Bonnie:** Z5 at 42 / 35 / 38 % with E6: 16.22 / 12.26 / 12.50 at 2,150 (margins 1.75 / 3.32 ms on Llama-2 / DeepSeek); cap 15.43 / 11.71 / 11.98; without E6 Llama-2 11.88. The bus sum binds: 12 needs 43.7 to 44.0 GB/s (Llama-2) and 42.4 to 43.0 (DeepSeek), above R83's A2 pass line of 38 (the line stands as written; the lead will report A2 beside the 12-line). B4 (head on the lane) is in Z5 but in no build list or R83 cell. All R83 cells at their pass edges give 15.13 / 11.54 / 11.79. Build plan common to all branches: P0 PD knob (handed to Tom 2026-12-15), P1 column rule on the CPU path, P2 lane in the decode graph.
- **Ebony:** no published rule skips more at equal perplexity here (WINA flat: column-norm CV 0.010 to 0.020, *host*; CHESS, per-layer allocation, top-k closed). DeepSeek's `-b 512` failure at 40 % is two chunks (156, 267; +3.76 / +2.04 nat per token, both starting with 5 to 6 whitespace tokens on a no-BOS file); without them 1.0370. Llama-2's 40 % `-ub 1` failure (1.0459) is within the 40-chunk cell's resolution (SE about 0.006). One point of share is worth about 0.11 / 0.10 tok/s on Llama-2 / DeepSeek.
- **Lead:** the position guard (rule off at the first N ≤ 8 context positions) is a runtime numerics rule on the unmodified file, not a BOS change, so it is inside the terms. T-B is a new, higher-resolution test with its lines written now; T30's 40-chunk verdict on Llama-2 stays recorded as it was. Lines (as in `memo-25-work/ebony.md`, unchanged):
  - **T-A1:** DeepSeek 40 %, `-b 512`, chunks 156, 267 + controls 1, 32, 89, at `dense_first` 0, 1, 8. Pass: both chunks dlog ≤ 0.10 at some N ≤ 8, controls within ±0.03, N = 0 reproduces +3.76 / +2.04. Kill: either chunk above 0.5 at N = 8 → guard closed, DeepSeek stays 38 %. Pass → T-A2 (40 % and 42 % full set with that N, T42's lines).
  - **T-C:** `up` alone against gate|up, Llama-2 and DeepSeek, `-b 512`, 40 chunks. Pass: dlog(ii) ≤ 0.25 or ≥ 0.75 of dlog(i) on both → per-matrix levels to the try list. Kill: 0.35 to 0.65 on both → closed.
  - **T-B:** Llama-2 40 %, `-ub 1`, chunks 41 to 120 (with T30's 1 to 40, 120 chunks), rule and stock. Pass: 120-chunk ratio ≤ 1.045 and paired `-ub 1` − `-b 512` within 2 SE of zero → Llama-2 may be scored at 40 %. Kill: ratio > 1.045 → 35 % stays.
  Order after P0: T-A1, T-C, T-B (one at a time, load gate).

| 2026-12-15 | 92 (lead) | memo-25: Z5 exact 16.22 / 12.26 / 12.50 (bus sum binds at about 44 GB/s; B4 missing from lists); no better published rule; DeepSeek's 40 % failure is two whitespace-led chunks; T-A1, T-C, T-B written before the runs; P0 with Tom. |

## Update 2026-12-16 (P0, T-A1, T-C, T-B scored)

Sources `reports/memo-25-work/tom-p0.md`, `tom-tests25.md` (Tom, *host*). Lead's verdicts against the lines written 2026-12-15:
- **P0 (PD knob, `patches/llama.cpp-c3/0028-pd-knob.patch`): pass.** Knob unset: per-chunk identical to the build without it at `-b 512`, `-ub 32`, `-ub 1`. Knob set: `-b 512` and `-ub 32` equal `-ub 1`. Host prefill 2.2 to 2.4 x slower per token with the knob (the `-ub 1` rate), so PD lengthens time to first token. Build note: `vollie-release.h` needs `<cstdio>` with KleidiAI on Apple clang (not fixed in the series).
- **T-A1: kill met.** At `dense_first` 8 chunk 156 gets worse (+3.76 → +4.84 nat per token) while 267 recovers (+0.019). The position guard is closed; DeepSeek stays at 38 %; T-A2 not run. `tools/c3_colskip.py` gained `C3_CHUNKS` (unset unchanged, checked).
- **T-C: not scored.** Arm (ii) as written cannot run (the tool reads `ffn_gate` before `ffn_up`). The mirror arm (unscored deviation) gives gate alone 0.42 / 0.45 of the both-sparse damage, inferring up alone at 0.58 / 0.55, inside the symmetric band. The lead does not pursue per-matrix levels (expected value small, test not scorable).
- **T-B: pass.** Llama-2 40 % at `-ub 1` over 120 chunks: 1.0366 (SE 0.0030); paired `-ub 1` − `-b 512` +0.0047 at 1.96 SE (inside 2 SE). **Llama-2's B16 share is now 40 %** (T30's 40-chunk record stays as written). Z5 at 42 / 40 / 38 %: about 16.22 / 12.78 / 12.50 tok/s at 2,150 (*estimated*; Llama-2 by memo-25's 0.11 tok/s per point, not re-run in Bonnie's script).

| 2026-12-16 | 93 (lead) | P0 pass (PD knob identical off, -b 512 = -ub 1 on); T-A1 kill (DeepSeek stays 38 %); T-C not scorable (symmetric by inference, not pursued); T-B pass, Llama-2 share 40 % (Z5 Llama-2 about 12.78, *estimated*). |
| 2026-12-16 | 94 (lead) | R83 scored: A void (hang; strip kernel ~180x slower than row, 0.15 GB/s, kernel defect, numerics fine), A-E6 void, B void (child timeout), C token-1 PASS (1.86 ms), C clock PASS (8/8 at or above 2,150). Screen faults during A explained by 100-160 ms GPU launches. |
| 2026-12-17 | 95 (lead) | READMEs brought up to date (root README campaign 3 section to 2026-12-17: B16/Z5 line, R83; campaigns README row 3; CLAUDE.md dated correction; memo index backfilled by Annie: T25 row, memo-22 to memo-25, R83, device JSONs). No numbers changed. |

## Update 2026-12-17 (R83 strip-kernel defect: Tom's host analysis, patch 0029)

Source `reports/memo-25-work/tom-r83-strip-defect.md` (Tom, *host* checks; phone facts from R83, *device*).
- **Leading cause (not proven on the host):** the strip, E6 and persistent kernels call strict `fma()` 8 times per kept column under `FP_CONTRACT OFF`; on a GPU without a fused fp32 unit that runs in software. Memory pattern is fine (each byte once, coalesced, no host sync in the time). Evidence: time scales with kept columns (0.606 vs 0.600, *device* arithmetic); R75's naive kernel without `fma()` ran 1.83 GB/s (*device*), 12x the strip; upstream llama.cpp OpenCL kernels use `mad()`, never `fma()`; T32 counted each `fma()` as one op.
- **Block A did not hang:** about 1,360 s of work against a 600 s limit (*estimated*). **Block B:** persistent dispatches of about 3.1 s (*estimated*) and an untimed `clFinish` after the 2 s deadline.
- **Patch `patches/llama.cpp-c3/0029-r84-strip-fix.patch`** (sha256 `a6a3b452…`), off by default (`VOLLIE_C3_R46_V2=1`): v2 kernels with `mad()` and a 4-way unrolled column loop; attribution cells `r83` (unchanged) and `r83m` (`fma`→`mad` only); FMA-bit and private-memory lines; per-launch cap `VOLLIE_C3_GPU_CAP_MS` (default 16 ms) with pre-flight projection, batched timed runs, deadlines on every wait; a tripped cell is void, the block returns.
- **Host checks pass:** numerics 36/36 (worst 4.85e-6 against ≤ 1e-4); E6 v2 = strip v2 exactly; `r83m` = strip v2 exactly; persistent = launched 10/10; cap trips fire and return; knob unset identical to kit r46 (block A lines; per-chunk PPL at `-b 512`, `-ub 32`, `-ub 1`, Llama-2 10 chunks).
- **Estimate:** strip v2 0.9 to 2.0 ms at keep 1.0, 0.6 to 1.3 ms at keep 0.6 against row 881 µs; kg at 0.6 about 1.1 to 2.5, centre 1.5 (*estimated*; above R83's prior centre 1.15). If `r83m` is as slow as `r83` on the phone, `fma()` is not the cause.
- **Next (lead):** R84 pre-registration (A with v2 + `r83`/`r83m` attribution, B under the cap; C only after A shows v2 inside the cap; a cap trip counts void, not kill), then kit r48. Owner decision: proceed to R84.

| 2026-12-17 | 96 (lead) | R83 defect analysed by Tom (host): leading cause software `fma()` in the strip loop; patch 0029 (v2 `mad` kernels, attribution cells, 16 ms per-launch cap) off by default, host numerics and identity pass; kg at 0.6 about 1.5 (*estimated*); R84 prereg next on the owner's word. |

## Update 2026-12-18 (R84 pre-registration final; kit r48 built)

- Owner on the R84 draft (2026-12-18, "1, 2 모두 허용합니다"): block C dropped (R83's C pass stands); per-launch GPU cap 16 ms.
- `prereg/R84-probe-lane-v2.md` (Clyde): model-free rerun of R83's A and B with the v2 kernels. A: pass kg ≤ 1.30 at keep 0.6 and A2 ≥ 38 GB/s, kill kg > 2.0 or A2 < 38; prediction kg 1.5 (80 % band 1.1 to 2.5). A-ATT ρ = t(r83m)/t(r83) diagnoses `fma()` (unscored). B under the cap: R83's lines, scored only if ngroups ≥ 4. Cap trip = cell void, not kill. Z5 at the joint pass edges 15.63 / 12.35 / 12.10 (*estimated*): DeepSeek binds.
- Kit r48 (Tom, `reports/memo-25-work/tom-kit-r48.md`): r47 + llama.cpp-c3 0029 + 0030 (stage-2 pre-flight, left out of 0029's patch file by mistake; matches the prereg) + app-c3 0018; APK sha256 `41c04b48…7117a`; only `libllama.so` and `libapp.so` differ from r47; host gates pass. Built without an upload token: the owner sends the JSON by hand.
- Laptop disk: about 250 MiB free after the build (Tom). Owner should free space before any large job.
- Next: owner tags `prereg-R84`, gives the HF write token for `vollie-kits` upload `r48/`, then runs R84.

| 2026-12-18 | 97 (lead) | R84 prereg final (owner: C dropped, cap 16 ms); kit r48 built (0029 + 0030 + app 0018), host gates pass; waits for tag `prereg-R84` and the kit upload. |
| 2026-12-18 | 98 (lead) | Laptop disk (owner): campaign 1 model files moved to private HF `HoeioUser/vollie-c1-models` (laptop `vollie-granite-4.0-h-tiny-q4_0.gguf` sha `49829612…`, which differs from the served `a454ea66…` in `HoeioUser/vollie-qwen3.5-4b`; `granite4-tiny-abl-q4_0.gguf`; `var/` d6-q3k-e6 sidecars; hashes checked) and `vollie/lab/models` deleted (26 GB). Huihui f16 and LiquidAI LFM2.5 Q4_0 not uploaded (re-download; sources and hashes in the HF README). Free disk 78 GB. |

## Update 2026-12-21 (kit r49: R84 amendment 1, automatic upload)

Owner gave a fine-grained token (write to `HoeioUser/vollie-results` only, checked with `whoami-v2`; not stored in any file) so that R84's report uploads itself. Kit r49 = kit r48 built with the token + `patches/app-c3/0019-kit-r49.patch` (labels r49, report `kit` r49, upload dir `r84`). Native libraries byte-identical to r48 (only `libapp.so`, manifest, `kit_build.json` differ); `flutter test` 47 passed; `hf_selftest` upload/delete to `r84/` ok. APK sha256 `30b552b5…26db83`. `prereg/R84-amendment-1.md` records the change; no cell, band or line changed. Files in `lab/dist-c3/r49/` (not tracked). Next: owner tags `prereg-R84` on `faec45e` and `prereg-R84-a1` on this commit; `r49/` is uploaded to `HoeioUser/vollie-kits` (the results token cannot write there: the owner uploads, or gives a `vollie-kits` token); then the owner runs R84 with r49.

| 2026-12-21 | 99 (lead) | R84 amendment 1: kit r49 (r48 + auto-upload of the report to `vollie-results` `r84/`; native libs identical to r48; selftest ok). Waits for tags, the `r49/` kit upload and the owner's run. |

## Update 2026-12-21 (memo-26: B4 priced, Bonnie)

Source `reports/memo-26-work/bonnie-b4.md` (all *estimated* unless marked; no model loaded, no build, under the owner's memory rule while a Lean job runs). Head bytes Q6_K 215.0 / 107.5 / 344.1 MB. The CPU-head term excludes H1 (R81 base arm, *device*); with H1 the no-B4 row is 15.27 to 15.68 / 11.98 to 12.10 / 11.61 to 11.99, so H1 does not replace B4 on DeepSeek. Upstream at `620d2225c` has Q6_K OpenCL kernels (untested on the 660's driver; upstream notes A6x as likely unsupported). Hand op count: 1.02 to 1.15 x Q4_0 per byte, no `fma()`; bandwidth-bound in the lane. Z5 at 2,150: no B4 15.15 / 11.94 [12.43 at 40 %] / 11.50; B4 centre 16.22 / 12.25 [12.78] / 12.50; floor case 8.6 GB/s 15.85 / 12.15 / 12.15. DeepSeek needs B4 at about 5.7 GB/s or more for 12. Proposal: a model-free Q6_K head cell (memo-19 D2) in the probe kit after R84, before P7; P7 after P2. Lead: accepted as pricing; the D2 cell goes into the post-R84 kit plan.

| 2026-12-21 | 100 (lead) | memo-26 B4 priced (Bonnie): needed only for DeepSeek (≥ 5.7 GB/s for 12); upstream Q6_K kernels exist, untested on the 660; D2 head cell proposed for the kit after R84. |

## Update 2026-12-22 (R84 amendment 2: kit r50, block C Q6_K head)

Owner (2026-12-21): add memo-26's D2 head cell to R84 before it runs. Tom built kit r50 (`reports/memo-26-work/tom-kit-r50.md`): r48 + llama.cpp-c3 0031 (block `r84c`, upstream `q6k2`/`q6k4g` on synthetic Q6_K heads at full and 0.58-share rows, under the 16 ms cap) + app-c3 0019, 0020 + auto-upload (new fine-grained results token; the earlier one was revoked by the owner). Only `libllama.so` differs among native libraries; A/B deterministic lines identical (*host*); the Q6_K kernels cannot compile on the host (OpenCL 1.2), so their numerics are first checked on the phone. `prereg/R84-amendment-2.md`: g6 = `q6k4g` alone GB/s on DeepSeek's share (fallback Yi, Llama-2 if the cap trips); pass g6 ≥ 15, between 5.7 to 15, kill < 5.7 or compile/correctness failure; prediction g6 centre 24 (80 % 9 to 30), P(compile fail) 0.25. Amendment 1 (r49) superseded, never run. `prereg-R84` tagged by the owner at `faec45e`. Next: owner tags `prereg-R84-a2`; lead uploads `r50/`; owner runs R84 with r50. Then P1 with Tom under the owner's memory rule (Lean job on the laptop).

| 2026-12-22 | 101 (lead) | R84 amendment 2: block C (Q6_K head, model-free) and kit r50 (auto-upload); lines g6 ≥ 15 pass, < 5.7 kill; waits for tag `prereg-R84-a2`, the `r50/` upload and the owner's run. |

## Update 2026-12-22 (P1 stage 1: column rule in the CPU runtime, Llama-2 gates pass)

Source `reports/memo-26-work/tom-p1.md` (Tom, *host*). Patch `patches/llama.cpp-c3/0032-p1-column-rule.patch` (sha256 `9586bcee…50cb`), off by default: `VOLLIE_C3_COL=<sidecar>` (the rule of `tools/c3_colskip.py`, sidecar by `tools/c3_col_table.py`, refused on any sha/name/type mismatch), `VOLLIE_C3_STRIP=<file>` (disk strip copy, K1 kernel at one token), `VOLLIE_C3_E6=1` (11-bit scale indices). Llama-2 40 % (k, v dense), phone path `--no-repack`, same-build stock: knobs unset identical at `-b 512`, `-ub 32`, `-ub 1`; runtime = tool on 4 chunks; gate (a) strip = stock kernel on masked inputs, 40 chunks `-ub 1`, identical; gate (c) E6 on = off; gate (b) `-ub 1` 120 chunks 1.0323 (SE 0.0034), `-b 512` full set 8.0046 against 7.7451 = 1.0335 (SE 0.0016). **Lead: P1 stage 1 pass on Llama-2.** Absolute: 8.0046 is under the served budget 8.1307 (`results.csv` row S3, stock 7.7435 × 1.05) and the ceiling 8.9918. Notes: the rule's PPL depends on the kernel (KleidiAI T30 build vs plain rows differ per chunk at 4 chunks; full runs agree on Llama-2); gate (b) did not use the phone's `-fa on -ctk/-ctv q8_0` setting (open, small). Free memory stayed 66 to 79 % (memory rule never fired). Next: gate (b) on DeepSeek 38 % and Yi 42 % (`tom_p1_stage2.sh`, serial, memory-guarded, about 5.5 to 7 h each), then (a) and (c) on both.

| 2026-12-22 | 102 (lead) | P1 stage 1: patch 0032 (column rule on the CPU path, strip kernel, E6, sidecar); Llama-2 gates (identity, a, b, c) pass (*host*), 8.0046 under budget 8.1307; DeepSeek and Yi gate (b) started. |

## Update 2026-12-22 (memo-27 filed: read-bandwidth utilisation of the plain Q4_0 mat-vec, outside draft)

Owner handed in a draft written in a cloud session outside the team ("memo 26"); filed as `reports/memo-27-read-utilisation.md` (memo-26 is Bonnie's B4), text unchanged plus a dated note. Useful: **b1s**, a plain-row Q4_0 dot claimed bit-identical to stock, port model about +11 to +15 % on Q4_0 ops at the 1,555 cap over no-sub (*estimated*; the same model overrated no-sub, 0.75 against 0.84 to 0.87 *device*); and the point that every read cell so far ran at 2,419 MHz, so the utilisation denominator at the cap is unknown. Not new: the magic-bias convert (memo-08 `k1m`). Its code is not in the repository. Owner (2026-12-22): file it and have Tom re-create b1s on the host (`reports/memo-27-work/`). No device round; the utilisation targets are a diagnostic, not the campaign goal.

| 2026-12-22 | 103 (lead) | memo-27 filed (outside draft: b1s bit-identical Q4_0 dot, read rate at the cap unknown); Tom re-creating b1s on the host. |

## Update 2026-12-22 (memo-27 work: b1s re-created by Tom, host)

Source `reports/memo-27-work/tom-b1s.md`, bench `tools/c3_b1s_bench.c` (*host* unless marked). **b1s is bit-identical** to stock and to no-sub: 0 `memcmp` mismatches in 1,000,000 rows (widths 32 to 14,336, edge scales and nibbles); magic convert exact on all of [−2²², 2²²]; two broken variants caught. A78 count (*estimated*, NDK clang 19): stock 6.5, no-sub 4.5, b1s 3.375, b2 3.0 cycles per block; b1s's gain comes from total pipe work, not from freeing V0. Corrections to memo-27: stock is 6.5 not 6.0 (so the model overrates no-sub even more, 0.69 against 0.84 to 0.87 *device*, and memo-27's bands are optimistic); the LDRH gather needs an `asm` pin or clang emits lane loads; front end about 3.3 cycles may cap b1s; the table function is `ggml_vollie_q4_nosub_prep`, not `q4_prep2`. M4 one thread: b1s ÷ no-sub 0.92 to 0.93 (*host*, weak proxy). Phone binary built (`lab/c3/bench/b1s-android`, not tracked), not run. No runtime patch, no prereg.

| 2026-12-22 | 104 (lead) | b1s re-created (Tom): bit-identical in 1 M rows (*host*); A78 3.375 against no-sub 4.5 cycles (*estimated*); memo-27's bands optimistic (stock 6.5, not 6.0). Next, if wanted: phone microbench or a runtime patch with per-chunk PPL. |

## Update 2026-12-22 (R84 ran on kit r50; block D becomes R85)

- **R84 ran** (owner, kit r50, 18:08:59 to 18:16:30, not stopped early). Raw report `reports/device/vollie-c3probe-r50-2026-12-22T1808.json`, sha256 `32595fcba05d3a40727dccd40245523d02a0e78fd151191ed9a4921a202af2cb`. Not yet scored.
- Kit r51 (Tom, `reports/memo-27-work/tom-kit-r51.md`): r50 + block D (`r84d`, knob `VOLLIE_C3_R84_B1S=1`; llama.cpp-c3 0033, app-c3 0021; parser additive), host gates pass; only `libllama.so`, `libapp.so`, manifest, `kit_build.json` differ from r50. Built **without** the results upload token.
- Clyde's draft "R84 amendment 3" was written before any R84 data and was uncommitted when the report arrived; it is filed as **`prereg/R85-b1s-microbench.md`** (dated note on top; predictions and lines unchanged). R85 = block D of kit r51; A to C reruns in r51 score nothing. APK hashes in §6 are filled when the kit is final (token decision); the owner tags `prereg-R85` on that commit.

| 2026-12-22 | 105 (lead) | R84 ran on kit r50 (report filed, not scored yet); kit r51 (block D, b1s microbench) built, host gates pass; block D pre-registered as R85 (written before R84 data). |

## Update 2026-12-22 (R84 scored: A kill, A-E6 kill, B void, C kill)

Source `reports/R84-result.md` (Clyde; *device* unless marked). **A kill:** kg at keep 0.6 = 3.162 (kill > 2.0); A2 bus sum 25.21 GB/s (GPU 8.60 + CPU 16.61; kill < 38). Strip v2 correct, no cap trip or hang. **A-E6 kill:** k6 1.328 (> 1.10). **A-ATT:** ρ 0.0475 → software `fma()` was R83's main cause; `r83m` (mad) kg 2.38, still above 2.0. **B void:** persistent child exit 4 (same class as R83); F unmeasured. **C kill:** `q6k4g` compiled, but `wg_max` 128 below upstream's local size 256, so no cell ran; a kernel cause, so kill, not void (lead confirmed against amendment 2). Thermal levels 3 to 4 from mid-A; kg on unthrottled cells alone 2.82, kill holds. Score 9 hits / 7 misses, Brier 0.257.
**Consequences (*estimated*):** Z5 at measured kg 12.99 / 10.32 / 10.17 (with measured k6 12.17 / 9.67 / 9.54); no priced stack reaches 12 on Llama-2 or DeepSeek. Even a strip kernel at row-kernel speed gives kg 1.67, past DeepSeek's 1.63. B4 on upstream's Q6_K kernel closed. Unpriced: two `q6k2` dispatches of 29,696 rows for DeepSeek's head share. Parser label stale ("kit r48", "block C not run") and misses the `r84 c void` line: fix additively. Ask the owner: UI-fault note and the 30-min rest (not in the JSON).
**Open for the owner:** whether B16 continues (needs a step-change strip kernel, S1, and a new device cell) or is reported as a below-goal stack; R85 (b1s, CPU-only, independent of B16) still ready.

| 2026-12-22 | 106 (lead) | R84 scored: A kill (kg 3.16, A2 25.2 GB/s), A-E6 kill, B void, C kill (q6k4g wg_max 128); fma() was R83's cause; Z5 at measured kg 12.99 / 10.32 / 10.17 (*estimated*): main line below 12 on two subjects. |

## Update 2026-12-22 (owner: R85 and B next)

Owner (2026-12-22, after the R84 result and the duration check): proceed with R85 (b1s microbench) and with B (fix R84 B's exit 4, then re-measure; B was void, so a re-run is a new measurement, not a re-score). A is not re-run (complete, kill). R84's short run (7.5 min against 8 to 19) is explained: A's v2 launches about 1.5 ms (74 s), B exited early (26 s), C lost its `q6k4g` cells (54 s). R85 §6 filled with kit r51 as built (no results upload token; the owner sends the report by hand). Next: owner tags `prereg-R85` on this commit and gives the `vollie-kits` write token for `r51/`; Tom diagnoses B's exit 4 on the host.

| 2026-12-22 | 107 (lead) | Owner: R85 and B. R85 §6 filled (kit r51 sha `28db682e…4020`, no upload token); waits for tag `prereg-R85` and the r51 upload. Tom on B's exit 4. |

## Update 2026-12-22 (B's exit 4 diagnosed, Tom, host)

Source `reports/memo-27-work/tom-b-exit4.md`. **Certain:** R84 B's hang line comes from the persistent dispatch's event wait in `pers()` (0029): two 2.0 s deadlines passed with the abort flag set, in repeat 0 after L, so P or N (not separable). The dispatch had about 12 ms of work (*estimated*) and did not finish in about 4 s. Sizing was not the cause. **Likely:** the 11-work-group persistent dispatch does not complete on the Adreno 660 (R83 failed the same way). Mechanisms, guesses: flags not seen across work-groups, GPU fault or stalled context, N unabortable in 0029, or pers2's own wg_max below 256. Patch `0034-r46b-b3.patch` (sha `29179e38…5c6`, off unless `VOLLIE_C3_R46_B3=1` with V2): kernel pers3 (abort read every tile, started-group and progress counters), wg_max check (void instead of launch), a line before every wait, state on the hang line. Knob unset: A/B/C/D deterministic lines identical to r51 (*host*). Judgement: P(re-run says where it stops) 0.9, P(scored J_F) 0.3. Recommended: next B run as a **diagnostic block**, real fix planned from its lines. Parser does not read the new lines yet (pinned by R85; extend after R85).

| 2026-12-22 | 108 (lead) | B's exit 4 traced to the persistent dispatch never completing (likely); 0034 (pers3 + wait-by-wait lines, off by default), host identity pass; next B run proposed as diagnostic. |

| 2026-12-22 | 109 (lead) | Kit r51 uploaded to HF `HoeioUser/vollie-kits` `r51/` (APK sha `28db682e…4020` checked on the hub, `BUILD-r51.txt`, `SHA256SUMS`) with the owner's token (not stored). R85 waits for tag `prereg-R85` at `5b90d50` and the owner's run. |

| 2026-12-23 | 110 (lead) | Kit r51's probe button and report `design` text say "R84": stale label (built as R84 amendment 3 before the block became R85). r51 is the right kit for R85 and is not rebuilt (APK hash pinned in the prereg §6). Owner: from the next kit on, only the button(s) needed for the round are shown (CLAUDE.md). |

## Update 2026-12-23 (P1 gate (b) passes on DeepSeek and Yi)

*Host*, `reports/memo-26-work/tom-p1.md` section 7; column rule against same-build stock, line 1.045. DeepSeek 38 %: `-b 512` full set 9.0679 / 8.7305 =
1.0386 (budget 9.1677), `-ub 1` 40 chunks 1.0267. Yi 42 %: 8.5426 / 8.3854 = 1.0187 (budget 8.8069), `-ub 1` 40 chunks 1.0390. With Llama-2,
gate (b) passes on all three subjects; rows added to `results.csv` (Llama-2's was missing). Gates (a) strip = masked stock and (c) E6 on = off are running on
DeepSeek; Yi follows (`tom_p1_stage3.sh`). This is a quality result only: B16's speed is still below 12 on two subjects at R84's kg.

| 2026-12-23 | 111 (lead) | P1 gate (b) passes on DeepSeek (1.0386) and Yi (1.0187) at `-b 512`, and at `-ub 1` on 40 chunks (*host*); recorded in results.csv; gates (a), (c) started on DeepSeek, then Yi. |

| 2026-12-23 | 112 (lead) | P1 gates (a) strip = masked stock and (c) E6 on = off pass on DeepSeek and Yi (*host*, `-ub 1`, 40 chunks, 0 differ; `tom-p1.md` section 8). All P1 host gates pass on the three subjects; knob-unset identity was run on Llama-2 only. Next: owner's R85 run (kit r51) and the owner's decision on B16. |

| 2026-12-23 | 113 (lead) | `results.csv`: missing quotes added around the model field of five rows (R69 x2, R72, S3 DeepSeek, R74), whose commas shifted the columns; no value changed, all rows now have 14 fields (owner's request). |

| 2026-12-23 | 114 (lead) | Owner ran the r51 probe (more than once) but sent the 2026-12-08 R81 report (sha `9d52f16a…`, already filed). Cause, from the app source: the c3 probe is stored under its own key and exported by "Save c3 probe to Downloads"; "Save research results", placed right under the run buttons, exports the last decode run and names it with the current kit. The probe also saves itself to Downloads at the end. R85 not scored, data expected on the phone. `R85-amendment-1.md`: the earliest non-void run is scored. Next kit: one save button (this round's), file named by the report's own `kit`. |

## Update 2026-12-23 (R85 scored: b1s passes cold, core cell void)

Source `reports/R85-result.md` (*device*). **D-ID pass** (100,000 rows identical). **D-COLD pass:** b1s ÷ no-sub c = 1.130 (line 1.08; predicted 1.09). **D-HOT void:** the pin
to cpu 4 failed and the thread ran on cpu 7. For the same reason the cold cells ran on cpus 3, 5, 6, 7 (one A55 in place of an A78), the same in all scored cells, so c counts with
that caveat. Provisional: only one r51 report received; an earlier non-void run would replace it (amendment 1). Next by section 5: Tom's b1s runtime patch
(off by default, per-chunk identity on three subjects, host), Bonnie prices c. The next kit must handle a failed pin. B16 decision still open.

| 2026-12-23 | 115 (lead) | R85 scored: D-ID pass, D-COLD pass (c 1.130), D-HOT void (pin to cpu 4 failed; cold ran on 3, 5, 6, 7); 5 of 5 scored bands hit. Next: b1s runtime patch and host identity gates. |

## Update 2026-12-23 (R85 final: the 2026-12-22 19:34 run is scored)

Two earlier r51 reports arrived. 19:32 is void (stopped after block A), so by amendment 1 the **19:34 run is scored** and the 2026-12-23 run is descriptive. *Device*: **D-ID pass**;
**D-HOT core gain confirmed**, h 0.819 on the A78 (6.75 / 5.06 / 4.14 cycles per block stock / no-sub / b1s); **D-COLD pass**, c 1.125, on cpus 1, 2, 5, 6 (pins to 4 and 7
refused). 6 of 7 bands hit (u 0.710 missed), Brier 0.112. Both complete runs agree on c (1.125, 1.130), neither on the intended cpus 4 to 7. Next actions unchanged: b1s runtime patch
with host identity gates; the next kit must handle failed pins; B16 decision open.

| 2026-12-23 | 116 (lead) | R85 final: 19:34 run scored (19:32 void, stopped): D-ID pass, D-HOT confirmed (h 0.819), D-COLD pass (c 1.125, on cpus 1, 2, 5, 6). Row 115's score becomes descriptive. |

## Update 2026-12-23 (b1s runtime patch with Tom; memo-28 opened)

Owner (2026-12-23): Tom does the b1s runtime patch and host gates; research continues, many subagents allowed. This opens one round, **memo-28**, desk work only while Tom's
perplexity gates run; the 2026-11-26 rule (no automatic re-tasking) otherwise stands. Work files: `reports/memo-28-work/`. Four lanes: **A** Bonnie, best stack at R84 / R85 inputs without the GPU strip
kernel; **B** Ebony, whether any GPU column-sparse form can reach the kg line, or close the route; **C** Bonnie (second instance), refused CPU pins and whether they slow real decode, joins without F, verdict on F;
**D** Ebony (second instance), closures worth reopening, new literature and ideas, reachability of the goal. The lead writes the joint memo. The lead session runs on `claude-opus-5-6` today, not
the pinned `claude-opus-5-5`.

| 2026-12-23 | 117 (lead) | b1s runtime patch handed to Tom (0035, host gates); memo-28 opened with four desk lanes (stack re-price, GPU column forms, CPU pins and joins, fresh scouting). Lead's model corrected to `claude-opus-5-6` in R85 amendment 1. |

## Update 2026-12-23 (memo-28 lane B reported; R84 reading corrected; lead model repinned)

- **Correction to the R84 block of 2026-12-22:** "a strip kernel at row-kernel speed gives kg 1.67" is wrong; equal bytes per second is kg 1.074, and 1.67 is the dense row kernel (note in `R84-result.md`).
  R84's kill stands: it closed strip v2, not every GPU column form.
- **Lane B** (`reports/memo-28-work/ebony-gpu-strip.md`): strip loses on the load path (*inferred*: buffer loads and per-lane reloads against the row kernel's image reads and broadcast). Two unbuilt forms,
  S2 (image weights + broadcast; kg 1.5, band 1.1 to 2.2) and M (row kernel with a column mask; 1.4, 1.2 to 1.8), *estimated*; P(best ≤ 1.63) 0.6 (judgement). Proposed: host identity test, then one model-free device block;
  the route closes if the best form is above 1.67. Not decided: waits for the other lanes.
- Owner (2026-12-23): the lead's pin is now `claude-opus-5-6` (`CLAUDE.md`, `.claude/agents/clyde.md`); other pins unchanged.

| 2026-12-23 | 118 (lead) | memo-28 lane B in: GPU forms S2 and M proposed (kg 1.5 / 1.4 *estimated*); R84's "1.67 at row speed" corrected to 1.074; lead repinned to `claude-opus-5-6`. |

## Update 2026-12-23 (memo-28 lanes C and D reported; joint memo waits for A and Tom)

- **Lane C** (`reports/memo-28-work/bonnie-placement-joins.md`). Refused pins come from Qualcomm core control isolating one A78 (*device*; the lead checked `core_ctl/global_state` in the reports: in kit r40's
  2026-12-01 14:26 session every refusal of cpus 4 to 6, 29 of 29, was the isolated cpu). Refusals of cpu 7 stay unexplained. Decode recovers at the next graph start, so misplacement does not explain slow decode; probes, which pin once, are hit
  (all R85 D-COLD cells). Decode pays through run-queue waits; a pin fix is worth 1 to 4 % (*estimated*). Joins without F: "padded chain" 34 to 68 µs per join (*estimated*, unbuilt). Recommends no device round for 0034 alone.
- **Lane D** (`reports/memo-28-work/ebony-scout.md`). Judges the goal not reachable as written (P about 0.01; CPU-only 0). Best new item: **k1zm**, an SDOT form of K1 with b1s's float step, bit-identical, never built. No literature route found.
  Would carry b1s at ×0.89 to 0.96 op time in decode, not 1 ÷ 1.125 on every op.
- Nothing is decided. The lead writes the joint memo when lane A's report and Tom's gates are in.

| 2026-12-23 | 119 (lead) | memo-28 lanes C and D in: pins refused by core control (one A78 isolated), decode gain 1 to 4 % (*estimated*); goal judged P 0.01; k1zm proposed. Waiting for lane A and Tom. |

## Update 2026-12-23 (memo-28 joint memo)

Source `reports/memo-28-after-r84-r85.md` (all tok/s *estimated*). From measured parts nothing reaches 12 on all three: CPU only about 5.6 to 6.9; lane without a GPU column kernel 10.23 / 9.03 / 8.90 at 2,150. The lead priced the new parts
together: 12 on all three needs S2 at kg 1.1, K1 at 20.8 GB/s and 34 µs joins (15.60 / 12.60 / 12.06), or S2 at 1.5 with F (12.16 on DeepSeek), only at 2,150; P about 0.01 (judgement). Middling values give 10 to 12. The CPU-only column rule is worth nothing
beside dense b1s; P1 matters only on a lane. T43 (k1zm) and T44 (S2, M) handed to Tom instances on the host, lines in memo section 5. **Owner decisions open:** the goal (keep, lower, close); the next device kit (b1s decode arm T46, GPU block T47 if T44 passes).

| 2026-12-23 | 120 (lead) | memo-28 joint memo: no measured stack reaches 12 on all three; combined unbuilt parts reach it only at 2,150, P 0.01; T43, T44 started on the host; owner to decide the goal and the next kit. |

## Update 2026-12-23 (T43: k1zm passes on the host)

Report `reports/memo-28-work/tom-t43-k1zm.md`, bench `tools/c3_k1zm_bench.c`. k1zm against P1's K1 kernel: 0 mismatches over 6,082,560 rows (*host*); both broken variants caught. A78 count 0.141 cycles per kept weight at keep 0.60 (0.146 if LD1R takes a V pipe),
line 0.15, K1 0.177 (*estimated*). The count model reads low: with the biases seen on R85 and K1 the device band is 0.174 to 0.240 (*estimated*). Memo-28's prices do not change; no speed was measured, and the phone build has not been run. Lead checked the hashes and both logs.

| 2026-12-23 | 121 (lead) | T43 pass: k1zm bit-identical to K1 (*host*), 0.141 cycles per kept weight (*estimated*); speed unmeasured. T44 and the b1s gates still with Tom. |

## Update 2026-12-23 (T44: S2 and M pass on the host; M looks weak)

Report `reports/memo-28-work/tom-t44-gpu-forms.md`. S2 against strip v2 and M against the row kernel with the dropped inputs zeroed: 0 differing elements in 12 of 12 cases each (*host*, broadcast and half rounding emulated). S2 needs 1.21 loads per lane per 8 kept weights at keep 0.6
(line 1.25, strip v2 3.16; count). M passes identity, but it does 0.993 of the dense row kernel's operations: if the Adreno compiler behaves like clang, its kg is about 1.6 to 1.67 (*estimated*), not lane B's 1.4. S2 is therefore the main cell of T47 and M a side cell.
Memo-28's S2 prices do not change: a count is not a speed, and R84's band failed on the same kind of reasoning. T47 must first check a sub-group size of exactly 64 (S2 is wrong otherwise) and identity on the phone. T47's gate (T44 passes) is met; it still needs a pre-registration and the owner's word.

| 2026-12-23 | 122 (lead) | T44 pass: S2 and M bit-identical on the host; S2 1.21 loads per 8 kept weights, M about dense by count (kg 1.6 to 1.67 *estimated*). b1s gates still with Tom; owner's goal and kit decisions open. |

## Update 2026-12-23 (owner: 12 stays, campaign open until reached; R86 drafted)

Owner decision recorded in `CAMPAIGN.md`: the goal stays 12 on all three and campaign 3 continues until it is reached. This answers memo-28 section 6 item 1. Next round: **R86** (draft `prereg/R86-lane-parts-and-b1s-decode-DRAFT.md`), one button: a model-free probe of the parts the lane
needs (S2 and M, k1zm, GPU beside CPU, padded chain), then b1s against no-sub in decode. Tom builds the probe code; the b1s gates run on. The kit is built only after the gates pass.

| 2026-12-23 | 123 (lead) | Owner keeps 12, campaign open until reached. R86 drafted with lines and predictions; probe code handed to Tom. |

## Update 2026-12-23 (memo-29 opened)

Owner: "기다리는 동안 새로운 방법 연구도 계속하세요". One joint round, desk work only: lane A (Bonnie) works back from 12 (what each term must reach, the best design if R86 kills GPU column sparsity, where the +5 % budget is best spent); lane B (Ebony) looks for new ways to read
fewer bytes per token. Files go to `reports/memo-29-work/`. The round ends in one memo with a test list; no automatic follow-up (owner, 2026-11-26).

| 2026-12-23 | 124 (lead) | memo-29 opened (two desk lanes) while the b1s gates and the R86 probe code run. |

## Update 2026-12-23 (memo-29 lane A filed)

`reports/memo-29-work/bonnie-need12.md` (script reproduced by the lead; all *estimated* unless marked). At the 45.2 GB/s bus sum (*device*, R76) and 34 us joins the body may read 2.94 / 2.93 / 2.65 GB per token at 2,150; the best measured-parts stack reads 2.47 / 2.99 / 2.83 GB, so Llama-2 and DeepSeek are over
the byte limit whatever the kernels do. Largest gaps: Yi joins (17.2 ms); Llama-2 dense k and v (0.60 GB, about 12 ms); DeepSeek k and v plus the head. If R86 kills GPU column sparsity, nothing priced reaches 12 on Llama-2 or DeepSeek (best FF, every hypothetical and F: 14.31 / 11.91 / 11.59).
**Next host test: T48** (rule on k alone, v alone), tool only, queued behind the b1s gates because it is a perplexity run. T49 to T52 wait for R86.

| 2026-12-23 | 125 (lead) | memo-29 lane A filed: byte limit and gaps per subject; T48 queued after the b1s gates; lane B still out. |

## Update 2026-12-23 (memo-29 closed)

`reports/memo-29-toward-12.md` (all *estimated*). New idea **LV** (lazy value rows: `attn_v` computed only when a later query asks for it) aims at the dense k, v bytes that keep Llama-2 and DeepSeek over the byte limit. The lead priced the stacks lane B left out: with LV at f 0.5, S2 at its centre kg 1.5, K1 20.8 GB/s and
34 us joins give 14.79 / 12.80 / 12.21 at 2,150 (base 11.65 on DeepSeek), so 12 no longer needs kg 1.3. f and the perplexity cost are unmeasured; at 1,555 it does not pass. If R86 kills GPU column sparsity, nothing priced reaches 12. P(12 on all three) about 0.02 (judgement).
**Host queue after the b1s gates, one at a time:** T53 (LV screen, about 1 h), T48 (rule on k alone, v alone), T54 (DT oracle).

| 2026-12-23 | 126 (lead) | memo-29 closed: LV and DT are new, LV lets the centre kg reach 12 at 2,150 on paper; T53, T48, T54 queued. |

## Update 2026-12-23 (R86 part 1 probe built, host checks pass)

Patch `0036-r86-lane-parts.patch` (on 0033; no persistent kernel), parser `r86report`, report `reports/memo-28-work/tom-r86-probe.md`. All five host checks pass (*host*, function only). The lead checked the hashes and that the r50 and r51 reports parse exactly as before. Definitions added to the R86 draft, section 7; lines unchanged. Gap: about 99 % of
chained joins missed on the laptop, so the hit path is first really tested on the phone. T53 (LV screen) waits in a queue behind the b1s gates (`memo-29-work/lead_t53.sh`; owner: "b1s 검사 끝나면 LV 검사 바로 돌려주세요"). Next: app patch with one R86 button; the APK only after the b1s gates pass.

| 2026-12-23 | 127 (lead) | R86 part 1 probe passes its host checks; draft section 7 fixes definitions; T53 queued behind the b1s gates. |

## Update 2026-12-23 (kit r52 app source ready, not built)

`patches/app-c3/0022-kit-r52.patch` (sha256 in `reports/memo-28-work/tom-kit-r52.md`): one R86 run button, one save button that exports only r52 reports named by their own `kit` field. Lead review found and Tom fixed three faults before commit: a second press deleted part 1's report and could block part 2; the stop flag survived into the resume path;
the screen could turn off at the gate. 49 app tests pass; the prefs and Downloads calls are checked by reading only. Decode parser has the r86 arms and reads the A78 cap from `clk_1hz[5]`. Native patch series applies without conflict. The APK waits for the b1s gates (on DeepSeek, the last subject).

| 2026-12-23 | 128 (lead) | Kit r52 app source and decode parser ready; draft section 8 fixes which run counts; APK waits for the b1s gates. |

## Update 2026-12-23 (owner: no stop until 08:00 on 2026-12-24)

Owner: "연구 및 개발을 다음날 08시까지 멈추지 마세요". Until 2026-12-24 08:00 KST the lead opens the next item as soon as one ends; at 08:00 the rule of 2026-11-26 (no automatic follow-up) applies again. Unchanged: one model process at a time on the laptop, no phone run, no upload without the owner's token, budgets and lines as written.
**Night plan.** Laptop queue: b1s gates, T53, kit r52 build and checks, T48, T54. Beside it, light work: lane runtime design and host code (Tom), LV's price and the placement gain (Bonnie), DT script and the 1,555 / K-dead gap (Ebony).

| 2026-12-23 | 129 (lead) | Owner: work on without a stop until 2026-12-24 08:00; night plan written. |

## Update 2026-12-23 21:15 (memo-30 lane B filed)

`reports/memo-30-work/ebony-night.md` (all *estimated* unless marked). T54 is ready to queue (DeepSeek's deeper level is 0.50, 12 points instead of 10, because `thr8` has no 0.48; declared before the run). LV needs a per-head eps table and a store bound.
**HS, sketch shortlist for the output head:** a rank-512 int8 sketch picks 4,096 rows, the served head is exact on those; the greedy token was inside on 0.9997 / 0.9997 / 1.0000 of rows (*host*, T10). DeepSeek's head falls from 10.9 to about 2.8 ms; the S2 kg 1.5 stack goes from 14.79 / 12.13 / 11.65 to about 15.9 / 12.4 / 12.9.
Perplexity cost unmeasured (range +0.2 to +3 %). HS needs a 33 / 16 / 52 MB table built from the served head and calibration text, **which arm A' does not allow: owner decision before any runtime work.** The host screen E30-3 changes nothing served and runs now.

| 2026-12-23 | 130 (lead) | memo-30 lane B filed: T54 ready, HS shortlist head could close DeepSeek on paper (owner decision needed for its table), E30-3 next. |

## Update 2026-12-23 21:45 (lane runtime stage 1, patch 0037)

`reports/memo-30-work/tom-lane-stage1.md`. The GPU and CPU rows of one tensor now run inside a real decode, off by default, not in any kit. *Host*, tiny random-weight model: knob unset identical at all three batch settings; GPU rows equal the emulation (0 mismatches, 6,425 ops); output identical under injected faults. No served model and no phone yet.
**Two copies the 10 to 12 tok/s stacks need are outside arm A', owner decisions:** a re-laid GPU shard of 1.06 / 1.24 / 1.16 GB, and CPU strips of all seven kinds, about 2.0 to 2.4 GB (both *estimated*). The only plain-layout GPU kernel measured ran at 1.88 GB/s (*device*, R69).
Queue: the last b1s setting (DeepSeek `-ub 1`) is slow, 3 of 10 chunks after 45 min; T53 still waits for it.

| 2026-12-23 | 131 (lead) | Lane stage 1 (0037) built, host checks pass on a tiny model, reviewed; two copy questions for the owner; b1s gate slow, T53 waiting. |

## Update 2026-12-23 21:55 (E30-3 ready, night chain running)

`reports/memo-30-work/ebony-night.md` section 9. With HS in, Llama-2 binds; every combination that passes 12 on all three does so by 0.1 to 0.5 tok/s, inside the model's error, and with K dead at 1,555 MHz Llama-2 still misses (all *estimated*). E30-3 (perplexity of the shortlist head) is built and smoke-tested on a tiny model only.
**Order after the b1s gates:** T53, E30-3, T48, T54, E30-1, run by `reports/memo-30-work/lead_chain30.sh` (log `lab/c3/chain30/driver.txt`); nothing new after 08:00. E30-3 goes before T48 because the owner's decision on the HS table depends on it. The kit r52 build follows the b1s verdict.

| 2026-12-23 | 132 (lead) | E30-3 ready and reviewed; one night chain runs all laptop queues in order; Llama-2 is the binding subject once HS is in. |

## Update 2026-12-23 22:25 (LV withdrawn from the lane; clock paths; R86 decision table)

`reports/memo-30-work/bonnie-r86-table.md` (all *estimated* unless marked). **Correction: LV makes the lane slower, not faster** (centre row Llama-2 / DeepSeek 12.13 / 11.65 goes to 11.31 / 10.94, not 12.80 / 12.21); dated correction in memo-29.
**Clock:** a 32-token answer ends before the 1,785 MHz step in the three sessions with a lane-like load. The hazard is the GPU: its maximum fell from 840 to 676 MHz in R84 and R85 (*device*), which costs S2 stacks 1.3 to 2.2 tok/s if it holds. R86 records `gpu_max_mhz`: read it by seconds of load before believing any S2 price.
**R86 table:** `bonnie_r86_table.py` turns R86's K, Z, P, J numbers into the best stack and the next step. Of 81 canonical outcomes two reach 12 on all three at 2,150, none over the measured clock paths. HS is not in this table.
Open levers for the lane: HS (E30-3), DT (T54), T48. The owner has been asked whether E30-3 may run before T53; without an answer the owner's order stands (T53 right after b1s).

| 2026-12-23 | 133 (lead) | LV's gain on the lane withdrawn (price error, reproduced); GPU cap is the clock hazard; R86 decision table ready. |

## Update 2026-12-23 22:35 (owner: E30-3 before T53)

Owner, 2026-12-23: "네, HS 품질 검사를 먼저 돌려주세요". The chain was restarted before any of its runs began. **Order after the b1s gates: E30-3, T53, T48, T54, E30-1** (`lead_chain30.sh`, log `lab/c3/chain30/driver.txt`).
b1s gates: Tom left out one optional arm for time, DeepSeek `-ub 1` no-sub (its log says NOT RUN). The arms the b1s verdict needs (base, unset, b1s, broken control) all stay.

| 2026-12-23 | 134 (lead) | Owner put E30-3 before T53; night chain restarted; one optional b1s arm not run. |

## Update 2026-12-24 02:30 (kit r52 built, provisional)

Kit r52 (R86) is built and checked on the host (`reports/memo-28-work/tom-kit-r52.md` section 5); APK sha256 `90ee9966…5803`. Not uploaded. The R86 draft now has sections 5 and 6. It becomes the pre-registration when the last b1s gate passes (DeepSeek `-ub 1`, running). Then: owner's token, upload, tag `prereg-R86`, run.

| 2026-12-24 | 135 (lead) | Kit r52 built (provisional until the b1s gates pass); R86 draft sections 5 and 6 filled. |

## Update 2026-12-24 03:55 (b1s gates pass; R86 pre-registered)

b1s in the runtime (patch 0035) is bit-identical to stock on all three subjects at `-b 512`, `-ub 32` and `-ub 1` (*host*, 10 chunks, printed values and logit-file hashes; the broken control is caught in all 9 cells). One optional no-sub arm was not run. Report: `reports/memo-27-work/tom-b1s-runtime.md`.
**[prereg/R86-lane-parts-and-b1s-decode.md](prereg/R86-lane-parts-and-b1s-decode.md) is final; kit r52 is final, not uploaded.** Next for the owner: Hugging Face token for the upload, tag `prereg-R86` on this commit, run R86.
Laptop queue: E30-3 (HS perplexity) started 03:45; then T53, T48, T54, E30-1.

| 2026-12-24 | 136 (lead) | b1s gates pass; R86 pre-registered with kit r52; E30-3 running. |

## Update 2026-12-24 09:40 (T53 does not pass; two checks caught faults; the chain runs again)

**T53 (LV screen, *host*, 4 chunks): pass line not met.** Ratio to dense, with the 32-step reads in brackets:

| eps | Llama-2 | DeepSeek | Yi (outside the lines) |
|---|---|---|---|
| 0.005 | 1.0153 (0.621) | 0.9980 (0.670) | 1.0002 (0.975) |
| 0.010 | 1.1257 (0.480) | 1.0016 (0.540) | 1.0016 (0.937) |
| 0.020 | 1.8059 (0.356) | 1.0329 (0.416) | 1.0008 (0.866) |

DeepSeek passes at 0.010; Llama-2 has no eps at or under 1.004. The kill line is not met on DeepSeek; on Llama-2 no tested eps is at or under 1.010, so it has nothing to judge there. LV was already withdrawn from the lane (row 133), so E30-2 (per-head eps) is not opened.
**E30-3, check B:** the head script stopped on Yi, then on DeepSeek. The runtime's head reads the state as int8 with scale -127 / largest value; the script used the float state, then the lead's wrong -128. With -127 DeepSeek's largest difference is 0.0151 % (limit 0.30 %, unchanged). DeepSeek is analysed again. The Llama-2 result (float state) and the Yi result (-128) passed the check as run; their states are deleted, so they are not repeated.
**T48, no verdict yet:** the identity cell differs from memo-07's reference logs, which come from another build. The scorer printed a verdict all the same; that verdict is void. The references are run again in the arms' build, and the scorer now stops on a mismatch.
Chain (`lead_chain30b.sh`): E30-3 on DeepSeek, T48 references, T54, E30-1. The night's 08:00 limit stopped T54 and E30-1; the owner asked on 2026-12-24 to continue.
**Waiting for the owner:** Hugging Face token for kit r52, tag `prereg-R86` on `8875741`, then the R86 run.

| 2026-12-24 | 137 (lead) | T53 does not pass (Llama-2); E30-3 scale fault fixed; T48 first score void, references rerun; T54 and E30-1 queued. |

## Update 2026-12-24 10:50 (night's screens finished; R86 decides what is left)

[reports/memo-30-work/lead-screens.md](reports/memo-30-work/lead-screens.md) (ratios *host*, speeds *estimated*). **T48: kill** (v or k under the rule adds 2.1 to 4.1 points; references rerun in the same build, identity equal). **T54: DT closed** (DeepSeek oracle ratio 0.62 against 0.60, narrow; no real-signal class passes). **E30-3: between** (no form at 25 % of the bytes within 1.005; DeepSeek 1.0014 at 43.8 %). E30-1 is descriptive.
**What is left:** with the GPU kernel alive (K, kg 1.5, 2,150 MHz), HS on DeepSeek only, three column points given back: 14.79 / 12.13 / about 12.6 tok/s at 1.0390 / 1.0335 / 1.0403. With K dead no priced combination reaches 12 on Llama-2 (about 11.6 at best).
**Next:** R86 (owner: token for kit r52, tag `prereg-R86` on `8875741`, run). HS gets no runtime work and the owner is not asked about its table until R86 shows K alive. No host test is queued; no follow-up round is opened (rule of 2026-11-26).

| 2026-12-24 | 138 (lead) | T48 kill, T54 closes DT, E30-3 between; 12 on all three now depends on R86's K; laptop queue empty. |

## Update 2026-12-24 (kit r52 uploaded)

Kit r52 is on `HoeioUser/vollie-kits` as `r52/` (APK, `BUILD-r52.txt`, `SHA256SUMS`; Hugging Face commit `86108a46`). All three files were downloaded again and match the hashes in the R86 pre-registration, section 6 (APK `90ee9966…5803`).
**Waiting for the owner:** tag `prereg-R86` on `8875741`, then the R86 run (pre-registration section 5).

| 2026-12-24 | 139 (lead) | Kit r52 uploaded and verified by re-download; R86 waits for the tag and the run. |

## Update 2026-12-24 evening (R86 part 1 scored; part 2 cut by the battery)

[reports/R86-result.md](reports/R86-result.md) (*device*, run 18:00:32). **K between** (S2 kg 1.614, kill line 1.67), **Z kill** (k1zm ÷ K1 0.934), **P between** (K1 12.95 beside GPU row 24.23 GB/s),
**J between** (3.3 % misses at 100 us, but the chain is slower than launched joins). None of K, Z, J passes, so the lane runtime is not built on these numbers.
Priced again with the measured numbers (*estimated*, 2,150 MHz): 10.39 / 8.88 / 8.71 with launched joins, 11.71 / 9.81 / 9.55 if the chain cost what the formula says. This replaces 14.79 / 12.13 / about 12.6
in the update of 10:50. **No priced combination reaches 12 on all three.**
**Part 2 is open.** [prereg/R86-amendment-1.md](prereg/R86-amendment-1.md), written before any part 2 data was seen, says how the cut file and the rerun are scored.
**Waiting for the owner:** R86 again from a full battery, all files including the cut part 2; tag `prereg-R86` on `8875741` (not on the remote yet). After part 2 the lead puts the campaign's direction to the owner; no joint round is opened before that.

| 2026-12-24 | 140 (lead) | R86 part 1: K between, Z kill, P between, J between; no priced lane at 12; amendment 1 fixes how a cut part 2 is scored; part 2 rerun awaited. |

## Update 2026-12-24 night (kit r52 fault; kit r53)

Part 2 of R86 never started on kit r52: the gate between the parts left a status text set, and the decode returns silently while it is set. Row 140's "cut by the battery" is corrected by this; no cut part 2 file exists.
Kit r53 = r52 with that fix (app patch 0023); native libraries byte-identical. [prereg/R86-amendment-2.md](prereg/R86-amendment-2.md) names its hashes; uploaded to `HoeioUser/vollie-kits` as `r53/` after this commit. Part 1's score stands.
**Waiting for the owner:** install r53 over r52 (no uninstall), run R86 (part 2 only, about 65 min) from a full battery, send `vollie-research-r53-*.json`; tag `prereg-R86` on `8875741`.

| 2026-12-24 | 141 (lead) | Kit r52 fault found from the owner's screenshot; kit r53 built; amendment 2; part 2 awaited. |

## Update 2026-12-24 late night (R86 part 2 scored; R86 is complete)

[reports/R86-result.md](reports/R86-result.md), end. **D: KILL.** b1s ÷ nosub decode time 0.963 / 1.009 / 0.977 (Yi / Llama-2 / DeepSeek, *device*, 3 quads each, none void); tokens equal on all three. b1s does not go on the build list.
Clock-matched, b1s is 2 to 5 % faster; time to first token fell by about 13 % on all three (no line was written for it).
**The goal of 12 on each of three is out of reach with every lever priced so far.** Best measured this round 7.55 / 6.44 / 6.53 tok/s (*device*); best lane the measured parts support 10.39 / 8.88 / 8.71 (*estimated*, not built).
**Waiting for the owner:** the campaign's direction: (1) close it as "not met" with a final report, (2) open one joint round for a new idea, or (3) set a lower goal and build the GPU lane. Lead's recommendation: (1).
Also the tag `prereg-R86` on `8875741` (not on the remote yet). No work is queued and no kit is pending.

| 2026-12-24 | 142 (lead) | R86 part 2: b1s kill (0.963 / 1.009 / 0.977), tokens equal, TTFT −13 % (no line); no priced lever reaches 12; direction put to the owner. |

## Update 2026-12-24 (owner: one more joint round, and build the GPU lane under a lower goal; memo-31 opened)

Owner's words and the lead's reading are at the end of [CAMPAIGN.md](CAMPAIGN.md). In parallel, folder `reports/memo-31-work/`:
- **Bonnie:** price the lane again with R86's numbers (launched joins measured 200 and 232 us), give bands for a goal number, then review Ebony's list.
- **Ebony:** new ideas that attack what R86 measured (CPU rate beside the GPU, join cost, kg on the wide shape), and one pass over approaches never tried here.
- **Tom:** the served-model checks of patch 0037 (written on 2026-12-23, never run), then the stage 2 plan and the first phone cell's code.
**Waiting for the owner:** whether the lane may hold derived copies (GPU part and CPU strips); the goal number follows Bonnie's price.

| 2026-12-24 | 143 (lead) | Owner opens memo-31 and the lane build, goal to be lowered (number open); three briefs handed out. |

## Update 2026-12-24 (owner: derived copies allowed for the lane, and they count for the goal)

New **arm L** at the end of [CAMPAIGN.md](CAMPAIGN.md): the lane may hold derived in-memory copies, and its speed counts for the lowered goal, with a residency gate. Tom's stage 2 follows the branch with copies; Bonnie prices the memory. The goal number is still open.

| 2026-12-24 | 144 (lead) | Owner allows derived copies for the lane and counts them for the goal: arm L. |

## Update 2026-12-24 (memo-31: Bonnie's lane price)

[reports/memo-31-work/bonnie-lane31.md](reports/memo-31-work/bonnie-lane31.md), output reproduced by the lead. Everything here is *estimated* or judgement.
- **The 10.39 / 8.88 / 8.71 in R86-result.md is too high:** it leaves out the joins' slow tail. Repriced centre 9.30 / 8.15 / 8.05; with the judgement factors the median is **8.45 / 7.26 / 7.25** (2,150 state, full stack d).
- Dense GPU rows only (stack b, no column rule): 7.73 / 6.79 / 6.87. Today: 7.55 / 6.44 / 6.53 (*device*).
- Memory: 3.6 / 4.1 / 4.1 GB in all, against 4.11 GB held once (R75) and 4.2 GB not held (R72). P(resident on all three) about 0.5 to 0.55. The GPU's served pages must be left cold.
- Her goal number: **7.0** on each (P 0.65 if resident, about 0.36 jointly). The lead proposes a number to the owner when Ebony's and Tom's reports are in.

| 2026-12-24 | 145 (lead) | Bonnie's lane price filed: median 8.45 / 7.26 / 7.25, memory at the edge on two subjects, goal number 7.0 suggested; copy size corrected to 1.5 to 2.0 GB. |

**Update 2026-12-24 (lead, log row 146): memo-31, Ebony's lane filed** ([ebony-ideas31.md](reports/memo-31-work/ebony-ideas31.md); her output is reproduced by the lead). All speeds *estimated* at 2,150, Yi / Llama-2 / DeepSeek.

- **No new lever is worth +1 tok/s on the slowest subject at a probability above about 0.2; none is a route back to 12.** 14 candidates, 8 new.
- **Reading of R86 (arithmetic on *device* rates, checked by the lead; the cause is *inferred*):** K1 passes over the matrix at 27.7 GB/s dense-equivalent alone and 20.1 beside the GPU; 20.1 + 24.2 = 44.3 against a bus sum of 45.2. K1's strips take the bus almost as if they skipped nothing, so as measured they are worth no more than dense CPU rows beside the GPU. The premise behind k1zm (K1 is arithmetic-bound) was wrong.
- **Kept:** (1) K1g, strips ordered by column, bit-identical to K1: stack (d) 9.87 to 10.08 / 8.61 to 8.79 / 8.52 to 8.68 if its device cell E31-2 passes (P 0.35); (2) GD, the column rule on the GPU's rows only: about 9.03 / 7.96 / 7.93, no strip copy, perplexity unmeasured (E31-3); (3) W2b, width 2 on the lane: set aside by the owner on 2026-12-13, needs the owner's word.
- Her review of Bonnie: the join tail is sound; stack (c) should leave the list; nothing against the goal number 7.0.
- Handed to Tom, after his running checks: E31-1 and E31-3 (host), and E31-2 as an optional cell in the first lane probe. E31-4 and E31-5 wait for the owner.

| 2026-12-24 | 146 (lead) | Ebony's memo-31 lane filed: no route back to 12; K1g and GD handed to Tom as tests; W2b waits for the owner's word. |

**Update 2026-12-25 (lead, log row 147): Tom's lane work filed, memo-31 closed** ([memo-31](reports/memo-31-lane-and-ideas.md)). The lead recomputed Tom's gates from the raw logs.

- Done: tag `prereg-R86` is on the remote at `8875741` (owner, 2026-12-24); it is no longer waited for.
- 0037 on the served models (*host*): knob unset identical in 9 of 9 cells (40 chunks); GPU = emulation with 0 mismatches; emulated lane ÷ stock 0.9982 / 1.0010 / 0.9995 at 40 chunks, `-ub 1`. A screen; the full-set gate is not started.
- 0038, the first phone cell (identity, copy at design size, CPU rows beside the GPU, 30 s residency), is written and host-checked. Not in a kit; app wiring and parser are open.
- E31-1 (K1g = K1) passes. E31-3 (rule on the GPU's rows only) is running on the laptop; no result yet.
- Caution: stock `-ub 1` perplexity depends on `-t`; both sides of a gate use the same `-t`.
- **Waiting for the owner:** (1) the goal number, proposed 7.0 tok/s on each subject; (2) whether width 2 may be reopened, first as a cost measurement only.
- **Next (lead):** write the number into CAMPAIGN.md, pre-register R87 around 0038, build kit r54, then upload.

| 2026-12-25 | 147 (lead) | Tom's lane checks pass on the host, 0038 written, memo-31 closed; goal number 7.0 and width 2 put to the owner; E31-3 running. |

**Update 2026-12-25 (lead, log row 148): E31-3 scored** ([memo-31 section 7](reports/memo-31-lane-and-ideas.md)), *host*, 40 chunks. The column rule on the GPU's rows only: PASS at GPU share 0.5 (0.31 to 0.59 of the full rule's points, 6 of 6 cells); BETWEEN at 0.65 (Llama-2 `-b 512` 0.672 over the 0.65 line). Largest cost 1.0284. GD stays on the try list. No host run is left; the two owner questions of row 147 are open.

| 2026-12-25 | 148 (lead) | E31-3: GD passes at GPU share 0.5, between at 0.65; memo-31 added to the memo index. |

**Update 2026-12-25 (lead, log row 149): the owner keeps the goal at 12 tok/s** (CAMPAIGN.md, end). The 7.0 proposal is dropped. Joint round memo-32 is open on the bottleneck, bytes per token against the bus: Bonnie prices what 12 requires and the best combinations (`reports/memo-32-work/bonnie-bottleneck32.md`), Ebony looks for ways to get more tokens or fewer bytes per pass (`reports/memo-32-work/ebony-bottleneck32.md`). The lane build stands; R87 (patch 0038) is pre-registered after memo-32, so that one kit can carry the cells it asks for.

| 2026-12-25 | 149 (lead) | Owner: goal stays 12, research the bottleneck; memo-32 opened with two briefs. |

**Update 2026-12-25 (lead, log row 150): memo-32 closed** ([memo-32](reports/memo-32-bottleneck.md)). All speeds *estimated*.

- No known combination reaches 12 on all three: P under 0.001 (Bonnie), 0.002 to 0.01 (Ebony). The goal is unchanged.
- The bottleneck is bytes and joins together. Llama-2 on the first lane build: 90.9 ms bytes, 25.6 joins, 18.4 the rest; 12 allows 83.3.
- Nearest stack inside the budget without draft-type methods: 9.46 / 8.01 / 7.89, or 11.30 / 9.55 / 9.24 if four joins fit in one GPU submission.
- Width 2 does not rescue Llama-2 (needs 1.66 tokens per pass, scored prompt gives 1.333, *host*); the lead withdraws the recommendation to reopen it.
- **Next: R87**, one phone round: residency, single-submission joins, dense CPU rows and K1g beside the GPU, and a zigzag-form GPU column kernel if it is ready. Tom is writing patch 0039, the parser and the app wiring. The pre-registration comes before the kit.
- Checked by the lead: Ebony's model output reproduces; Bonnie's 20-minute script is being rerun. **Waiting for the owner:** nothing now; a Hugging Face token when kit r54 is ready.

| 2026-12-25 | 150 (lead) | memo-32 closed: no route to 12 at a useful probability; bytes and joins must fall together; R87 probe handed to Tom. |

**Update 2026-12-25 (lead, log row 151): R87's lines are fixed** ([prereg/R87-lane-residency-joins-skipping.md](prereg/R87-lane-residency-joins-skipping.md)), before kit r54 is built. Patch 0039 (single-submission joins, K1g, zigzag kernel), app patch 0024 and the parser are in the repository; host checks only (`reports/memo-32-work/tom-r87-probe.md`). The lead reran the patch reproduction, the parser self-test and the 51 Dart tests: all pass. Bonnie's memo-32 script reproduces. Next: build kit r54, add its hashes, push, upload (owner: Hugging Face token). H1 (FF on the host, 6 to 8 h) is not started.

| 2026-12-25 | 151 (lead) | R87 lines and predictions fixed; patches 0039 and app 0024 committed; kit r54 build next. |

**Update 2026-12-25 (lead, log row 152): kit r54 is built and checked on the host**; hashes in [prereg/R87](prereg/R87-lane-residency-joins-skipping.md) section 6 (APK `8ae3ab6f…7963`). Not uploaded. **Waiting for the owner:** a Hugging Face write token for the upload, the tag `prereg-R87` on this commit, then the R87 run (one button, 20 to 45 min).

| 2026-12-25 | 152 (lead) | Kit r54 built and checked; waiting for the token, the tag and the R87 run. |

**Update 2026-12-25 (lead, log row 153): kit r54 is uploaded** to `HoeioUser/vollie-kits/r54/` (Hugging Face commit `7cf9f121`; re-downloaded, all three hashes match). Tag `prereg-R87` is on the remote at `59dcbe1`. **Waiting for the owner:** the R87 run and `vollie-c3probe-r54-*.json`.

| 2026-12-25 | 153 (lead) | Kit r54 uploaded and verified; tag prereg-R87 present; R87 run waits for the owner. |

**Update 2026-12-25 (lead, log row 154): R87 is scored,** [reports/R87-result.md](reports/R87-result.md) (*device*, run 12:40:53, all six blocks finished).
**D1 residency PASS** on all three (the lane's copy fits). **D2 joins in one submission KILL as written**, but the gap inside a submission was never observed (inferred: the host sees the end of a kernel only when the submission retires).
**D3** between / pass / pass (Yi / Llama-2 / DeepSeek). **D4 K1g KILL. Z KILL:** GPU column skipping is closed on this phone. The GPU's row kernel equals emulation mode 2 on every tensor the lane splits.
In heat both engines together give 32 to 42 GB/s, not 45.2, so stage 2 alone is priced at about today's CPU speed (*estimated*). Without draft-type methods C8 is the one byte lever left, and 12 also needs nearly free joins at nearly the full bus.
**No known combination reaches 12 on all three; the goal is unchanged.** Next, for the owner's word: (1) E32-1, C8 perplexity on the host (pass ≤ 1.025, kill > 1.040); (2) a done-flag join cell with new lines; (3) stage 2 of the lane after both, or now if the owner prefers. No agent or job is running.

| 2026-12-25 | 154 (lead) | R87 scored: D1 pass; D2, D4, Z kill; D3 between / pass / pass. C8 host screen proposed first, then a done-flag join cell, then stage 2. |

**Update 2026-12-25 (lead, log row 155): C8 is killed.** E32-1 on Yi, 40 chunks (*host*): 11.0082 ÷ 7.6862 = **1.432** at `-b 512`, 11.0177 ÷ 7.6897 = **1.433** at `-ub 1`; kill line 1.040. Pipeline and weights checked independently ([lead-c8-screen.md](reports/memo-32-work/lead-c8-screen.md)). Llama-2 and DeepSeek not measured.
**Consequence:** no priced lever that lowers bytes is left without draft-type methods. Q4_0 with free joins at the full bus gives 11.5 / 10.1 / 9.9 (*estimated*), so no known route reaches 12; the goal is unchanged. Items 2 (done-flag join cell) and 3 (stage 2) of row 154 stay open, and neither reaches 12 alone.
Open for the owner: a joint round on one question, fewer bytes per token at no quality loss, with draft-type methods in or out of scope. No agent or job is running.

| 2026-12-25 | 155 (lead) | E32-1: C8 killed on Yi (1.432 / 1.433 against 1.040). No byte lever left without draft-type methods. |

**Update 2026-12-25 (lead, log row 156): joint round memo-33 is open** ([reports/memo-33-fewer-bytes-per-token.md](reports/memo-33-fewer-bytes-per-token.md)). The owner put draft-type methods back in scope for research (CAMPAIGN.md). Bonnie: requirements and prices per pass width. Ebony: methods. Paper only; tests go to the owner with their cost first.

| 2026-12-25 | 156 (lead) | memo-33 opened: fewer bytes per committed token, draft-type methods in scope. |

**Update 2026-12-25 (lead, log row 157): memo-33 is closed** ([reports/memo-33-fewer-bytes-per-token.md](reports/memo-33-fewer-bytes-per-token.md)). No known combination reaches 12 on all three, draft-type methods included (P 0.0005 to 0.001, *estimated*); the goal is unchanged.
A road needs nearly free joins, a cheap second GPU column and a draft layer at about 0.6 or better per subject. The first two are unmeasured and cost about 15 phone minutes. **Next, for the owner's word:** R88, one kit with T33-A (done-flag join) and T33-B (two-column kernels on GPU and CPU). No training before that. No agent or job is running.

| 2026-12-25 | 157 (lead) | memo-33 closed; R88 proposed (done-flag join, two-column kernels). R87-result's hot-state lane price corrected. |

**Update 2026-12-25 (lead, log row 158): R88 is pre-registered** ([prereg/R88-done-flag-join-two-column-kernels.md](prereg/R88-done-flag-join-two-column-kernels.md)), lines and predictions before the code. The owner agreed to the round. Tom writes patch 0040, app patch 0025 and the parser part; then kit r55.

| 2026-12-25 | 158 (lead) | R88 lines fixed (done-flag join, two-column kernels); code handed to Tom. |

**Update 2026-12-25 (lead, log row 159): kit r55 is built and checked on the host**; hashes in [prereg/R88](prereg/R88-done-flag-join-two-column-kernels.md) section 6 (APK `29140b55…e998`). Not uploaded. **Waiting for the owner:** a Hugging Face write token for the upload, the tag `prereg-R88` on this commit, then the R88 run (one button, about 7 min of work plus up to 6 min of gates, *estimated*).

| 2026-12-25 | 159 (lead) | Kit r55 built and checked; waiting for the token, the tag and the R88 run. |

**Update 2026-12-25 (lead, log row 160): kit r55 is uploaded** to `HoeioUser/vollie-kits/r55/` (Hugging Face commit `3e85a852`; re-downloaded, all three hashes match). **Waiting for the owner:** the tag `prereg-R88` on `052361b` (not on the remote yet), the R88 run and `vollie-c3probe-r55-*.json`.

| 2026-12-25 | 160 (lead) | Kit r55 uploaded and verified; tag prereg-R88 and the R88 run wait for the owner. |

**Update 2026-12-25 (lead, log row 161): R88 is scored,** [reports/R88-result.md](reports/R88-result.md) (*device*, run 19:47:36, both blocks finished).
- **A passes:** a join inside one submission costs 56.6 us with a GPU-written done flag, 0 misses of 600. R87's failure was the OpenCL event arriving over 1 ms late.
- **B-CPU passes its line (1.721 ≤ 1.75), but the line was too loose:** re-priced, width 2 on the CPU path is 7.36 / 5.58 / 5.92 tok/s (*estimated*), below today's 7.55 / 6.44 / 6.53. Not recommended as a build.
- **B-GPU is not measured,** by our faults: the kernel source used macros the phone's compiler refuses, and the clock was read from a closed file.
- **Draft road:** not closed by rule, but even a free second GPU column would need first-guess acceptance 0.44 / 0.68 / 0.65 at the best rates (*estimated*); own layers give 0.342 / 0.534 / 0.387 (*host*). ET24 and T33-D are not proposed.
- **Next, waiting for the owner's word:** lane stage 2 with flag joins at width 1, about 8.6 / 8.2 / 7.5 cool and 7.5 / 7.3 / 6.6 hot (*estimated*); the fixed B-GPU block rides in the same kit. Tag `prereg-R88` on `052361b` is still missing on the remote.

| 2026-12-25 | 161 (lead) | R88 scored: flag joins pass (56.6 us); CPU width 2 passes its line but is priced below today; GPU second column not measured; lane stage 2 with flag joins proposed. |

**Update 2026-12-25 (lead, log row 162): the owner agreed to build lane stage 2.** Lines and predictions of [prereg/R89](prereg/R89-lane-decode-flag-joins.md) are fixed before the code. Tag `prereg-R88` is on the remote.
Next: Tom writes the runtime (patch 0041) and the probe fixes (0042); the lead reviews; then the app patch, the parser and kit r56.

| 2026-12-25 | 162 (lead) | R89 lines fixed (lane decode with flag joins; R88's GPU block filled in the same kit); Tom starts the code. |
| 2026-12-25 | 163 (lead) | READMEs brought to 2026-12-25 (root, campaigns, both c3 patch indexes; they stood at 2026-12-17 to R87), CLAUDE.md state note. |

**Update 2026-12-26 (lead, log row 164): kit r56 is built and checked on the host**; hashes and run steps in [prereg/R89](prereg/R89-lane-decode-flag-joins.md) section 6 (APK `d96f3016…a71a`). Lane off: bit-identical on all three subjects. Never run on a phone. **Next:** upload to `HoeioUser/vollie-kits/r56/`; the owner tags `prereg-R89` on the commit that adds the hashes, runs R89 and sends both `vollie-*-r56-*.json` files. Then the lead scores S and L (and R88's B-GPU as a dated addition). The full quality gate (31 to 34 laptop hours) only if L does not kill.

| 2026-12-26 | 164 (lead) | Kit r56 (CPU + GPU lane decode, spin joins) built and checked; three faults found and fixed while joining code and app; tag and R89 run wait for the owner. |

**Update 2026-12-26 (lead, log row 165): kit r56 is uploaded** to `HoeioUser/vollie-kits/r56/` (Hugging Face commit `a4381190`; re-downloaded, all three files match). **Waiting for the owner:** the tag `prereg-R89` on `67087c1`, the R89 run and both JSON files.

| 2026-12-26 | 165 (lead) | Kit r56 uploaded and verified; tag prereg-R89 and the R89 run wait for the owner. |

**Update 2026-12-26 (lead, log row 166): R89 is scored,** [reports/R89-result.md](reports/R89-result.md) (*device*). **S PASS** (spin join 30 us, no misses in the probe). **L not measured** on Llama-2 and DeepSeek (residency gate), Yi 0.551: the lane as built is slower than today on all three. **B-GPU of R88 PASS** (1.273).

- Causes: a missed spin costs 3.1 to 4.5 ms because the GPU still computes stale products; the prompt brings the GPU rows' pages back and the first decode token pays 1 to 4.5 s; the GPU share of `down` is too large. Launched joins (one run each) were 1.18 / 1.02 / 1.06 times T at steady state.
- The lane as built stops; the full quality gate is not run.
- **Waiting for the owner:** (1) the repair round R90 (stale products skipped, GPU computes its rows for the prompt, share per product), priced at most 8.59 / 8.21 / 7.53 cool (*estimated*), below 12; (2) ET24 (about 8 laptop hours), which R88's pre-registration requires the lead to raise and which the lead does not recommend now.
- Next run: battery at 80 % or more at the start; part 2 of R89 went from 55 to 4 %.

| 2026-12-26 | 166 (lead) | R89 scored: spin join pass, lane decode slower than today (Yi 0.551, two subjects not measured), B-GPU pass; R90 repair round proposed. |

**Update 2026-12-26 (lead, log row 167): the owner agreed to the repair round.** Lines and predictions of [prereg/R90](prereg/R90-lane-repair.md) are fixed before the code. Cause 3 of R89 (share of `down`) is withdrawn as not shown; the shares stay. ET24 is not started. Tom writes patch 0043; then kit r57.

| 2026-12-26 | 167 (lead) | R90 lines fixed (cheap misses, 2,500 us spin, GPU rows of the prompt on the GPU); R89-result corrected; code handed to Tom. |

**Update 2026-12-26 (lead, log row 168): kit r57 is built and checked on the host**; hashes and run steps in [prereg/R90](prereg/R90-lane-repair.md) section 6 (APK `fdc76bf3…ef3e`). Lane off: bit-identical on all three subjects. Prompt batches and decode on the GPU equal the emulation. 40-chunk screen at `-b 512`: 0.99995 / 1.00026 / 1.00028 of stock (*host*). The lead halved the size of a batch submission after review. Parser: `tools/c3_r90_parse.py`.
**Next:** upload to `HoeioUser/vollie-kits/r57/`; the owner tags `prereg-R90` and runs the round.

| 2026-12-26 | 168 (lead) | Kit r57 (repaired CPU + GPU lane) built and checked; settled note, parser and app patch 0027 pushed before the build. |

**Update 2026-12-26 (lead, log row 169): kit r57 is uploaded** to `HoeioUser/vollie-kits/r57/` (Hugging Face commit `e31e0c32`; re-downloaded, all three files match). **Waiting for the owner:** the tag `prereg-R90` on `4137ca7`, then the R90 run (battery 80 % or more, no charger, about 1.5 h, *estimated*). Then: score R90 with `tools/c3_r90_parse.py`; the full quality gate only if L passes.

| 2026-12-26 | 169 (lead) | Kit r57 uploaded and verified; tag prereg-R90 and the R90 run wait for the owner. |

**Update 2026-12-27 (lead, log row 170): two pieces of work beside R90.** (1) **memo-34 is open** (owner, 2026-12-26): joint round of bonnie, ebony and tom, all on `claude-opus-5-6`, talking directly; phase 1 files are written, discussion runs ([frame](reports/memo-34-work/frame.md), [agenda](reports/memo-34-work/agenda.md)). (2) **R91 is pre-registered and its app is built:** campaign 1's Vollie against stock llama.cpp in one session, interleaved, because 20.51 and 9.4 were measured on different days (owner, 2026-12-26) ([prereg/R91](prereg/R91-c1-stock-vs-vollie-same-session.md)). R71 had 21.68 against 16.61 in one session on another Granite file (*device*), so the headline factor of about 2.2 is probably too large.
**Waiting for the owner:** R90's phone run; R91's tag, a Hugging Face token for its APK, and its phone run.

| 2026-12-27 | 170 (lead) | memo-34 opened with direct talk between researchers; all agent pins to `claude-opus-5-6`; R91 (stock against Vollie 1, same session) pre-registered, corrected (repack on) and its app built. |

**Update 2026-12-27 (lead, log row 171): memo-34 is closed** ([memo-34](reports/memo-34-road-to-12.md)). No stack reaches 12 on all three (best P 0.005, judged); the goal stays 12. The first signed conclusion was returned by the lead because a road was missing; the second is signed by all three. New *host* values at 40 chunks: skipping rule on the CPU's half 1.0237 / 1.0184 / 1.0126, 3-bit copy on the GPU's half 1.0210 / 1.0259 / 1.0354, on the whole body 1.0586 / 1.0388 / 1.0420 (over on Yi). **Next:** R90's phone run. The repaired skipping kernel (would be R92, not registered) waits for R90 to pass.
**Waiting for the owner:** tags `prereg-R90` (`4137ca7`) and `prereg-R91` (`c78f5ae`); R90's phone run; how R91's APK is delivered, and its phone run.

| 2026-12-27 | 171 (lead) | memo-34 closed: joint conclusion returned once, corrected and signed again; raw perplexities and the T49 change saved; no stack at 12 on all three; next is R90. |

**Update 2026-12-27 (lead, log row 172): R90 is scored** ([R90 result](reports/R90-result.md)). The repaired lane is faster than today's decode on all three: F / T 1.103 / 1.083 / 1.231, medians 7.34 / 6.66 / 6.55 tok/s, best single runs 9.33 / 8.53 / 8.10 (*device*, quality gate not run, not a campaign result). L neither passes nor is killed (one gated quad on Llama-2), misses fail by Llama-2 (0.58 against 0.5), time to first token passes (0.726 / 0.734 / 0.660). The GPU's share is too large when the GPU runs at 443 MHz.
**Waiting for the owner:** go-ahead for R92 (share round, with memo-34's skipping probe in the same kit); tags `prereg-R90` (`4137ca7`) and `prereg-R91` (`c78f5ae`); delivery and phone run of R91.

| 2026-12-27 | 172 (lead) | R90 scored: lane repaired and faster on all three, L no pass and no kill, M fail, P pass; R92 proposed, not started. |

**Update 2026-12-27 (lead, log row 173): R91 is scored** ([R91 result](reports/R91-result.md)). Campaign 1's Vollie against stock in one session: 22.89 against 17.21 tok/s, R = 1.331 (*device*), all 24 runs valid. Faster is confirmed; the factor of about 2.2 does not hold, and README and docs/campaign-1.md carry a dated correction.
**Waiting for the owner:** go-ahead for R92; tags `prereg-R90` (`4137ca7`) and `prereg-R91` (`c78f5ae`).

| 2026-12-27 | 173 (lead) | R91 scored: Vollie 1 is 1.33 times stock in one session; README corrected. |

**Update 2026-12-27 (lead, log row 174): R92 is pre-registered and its kit r58 is built** ([prereg](prereg/R92-share-and-kv.md), hashes and run steps in section 6). No device data yet.
- **Arms:** T (today), F (R90's lane), G (F + a GPU share that follows the GPU's speed + the KV kept in memory). The repaired skipping kernel is timed first (memo-34 tests 2 and 2b).
- **Cause of the slow first token (R90 data):** 11 of 24 Llama-2 and DeepSeek runs had more than 5,000 major faults there. Ten are most likely swap-ins of the prompt's KV; one T run read 935 MB of the model file back.
- **Not a road to 12 by itself:** about 7.9 / 7.2 / 6.9 tok/s in the slow clock state (*estimated*).
- **Next:** upload r58 to the kit repository (needs the owner's write token), owner tags `prereg-R92` on the commit that adds section 6, owner runs it (about 2 to 2.5 h, battery 90 % or more, charger out throughout), then `tools/c3_r92_parse.py`.
- **Still open for the owner:** tags `prereg-R90` (`4137ca7`) and `prereg-R91` (`c78f5ae`).

| 2026-12-27 | 174 (lead) | R92 pre-registered (`75e9f3e`), code pushed (`a878670`), kit r58 built and checked; waiting for the upload and the phone run. |
| 2026-12-27 | 175 (lead) | Kit r58 uploaded, tags `prereg-R90` to `prereg-R92` on origin; root, campaigns and tools READMEs brought to R90, memo-34 and R92 (waiting for the phone run). |

**Update 2026-12-28 (lead, log row 176): R92 is scored** ([R92 result](reports/R92-result.md)).
- **U and U2 KILL (*device*):** the repaired skipping kernel reaches 0.86 / 0.85 of K1 (needed 1.20), the two-position kernel 1.145 / 1.506. CPU column skipping is closed for good; memo-34's test 3b is not opened.
- **S, K and L not measured.** In Yi's last block one GPU submission took 21.6 ms (cap 16 ms), which switched the GPU off for the process; its 1.4 GB of copies were never freed, and every later run fell to about 0.1 tok/s until the battery was at 5 %. DeepSeek did not run. The phone was also hot (34 °C, thermal status "severe"), because the probe ran first.
- **Yi before that (reported, no line):** at equal clock T / F 1.14, but F / G 0.96 and 0.90: the moving share looks worse than the fixed one. All 11 lane runs lost about a tenth of the CPU's pages.
- **Kit r58 is not run again.** Proposed: repeat the decode part with a repaired kit (one slow submission does not switch the GPU off; copies are freed when it is; the round stops itself on a collapse; no probe first, cool start; one arm without the band), with its own pre-registration.
- **Waiting for the owner:** go-ahead for that repeat.

| 2026-12-28 | 176 (lead) | R92 scored: CPU column skipping closed for good (U, U2 kill); share, KV lock and lane lines not measured (GPU switched off, copies not freed); repeat with a repaired kit proposed. |

**Update 2026-12-28 (lead, log row 177): R93 is pre-registered and its kit r59 is built** ([prereg](prereg/R93-lane-decode-repeat.md), hashes and run steps in section 7). No device data yet.
- **What it is:** R92's decode part again (T, F, G on all three subjects), without the kernel probe. F no longer holds the band, so S asks whether G's whole package pays.
- **Repairs:** up to three slow GPU submissions per run no longer end the lane; a dead GPU's copies are freed; the kit waits for a cool phone and stops itself on a collapse.
- **Found while building:** the band was read once per model load, so with F first G's share could not have moved. Fixed in patch 0046 before the build.
- **Next:** upload r59 to the kit repository (needs the owner's write token), owner tags `prereg-R93` on the commit that adds section 7, owner runs it (about 2 h after cooling, battery 80 % or more, charger out throughout), then `tools/c3_r93_parse.py`.

| 2026-12-28 | 177 (lead) | R93 pre-registered (`bffc475`), code pushed (`d7d0b51`), kit r59 built and checked; waiting for the upload and the phone run. |
| 2026-12-30 | 178 (lead) | Kit r59 uploaded to `HoeioUser/vollie-kits/r59/` (Hugging Face commit `f5228388`; re-downloaded, all three files match); tag `prereg-R93` on origin at `15c9020`. Waiting for the owner: the R93 phone run. |

**Update 2027-01-01 (lead, log row 179): R93 is scored** ([R93 result](reports/R93-result.md)). The round ran to its end, all 54 scored runs usable, no void.
- **Nothing passed, nothing killed.** LF (lane, fixed share ÷ today) 1.098 / 1.053 / 1.064, LG (moving share) 1.179 / 1.040 / 1.067, both against a line of 1.10 on gated runs (*device*, same CPU clock class). S not measured on Yi, 0.994 / 1.025 on the others. K: 1 / 4 / 2 of 6 G runs over 200 faults. The quality gate is not run.
- **Why less than R90:** today's decode is unchanged, the lane is slower. In lane runs the main thread waits about 13 ms per token for core 4 on Llama-2 and DeepSeek, against about 6 in R90; over 10 runs this wait tracks the token time (r 0.95 and 0.98). Swap was full in R93 and not in R90. Who takes the core is not recorded.
- **Parts of G:** the KV lock removes the swap-ins of the first token (Llama-2 330 to 200 ms); the band does not stay in memory on Llama-2 and DeepSeek (0.92 resident), so no G run there passes the gate.
- **Proposed, not started: R94** with its own lines: record what runs on core 4, one arm that frees the main thread's core, one arm with the KV lock but without the band. Worth at most about 7.5 / 7.3 tok/s on Llama-2 / DeepSeek in the slow clock state (*estimated*); it does not reach 12.
- **Waiting for the owner:** go-ahead for R94.

| 2027-01-01 | 179 (lead) | R93 scored: lane faster than today on all three but under the line; S not measured, K, LF, LG no pass and no kill; main thread's wait for its core found as the likely loss; R94 proposed. |

**Update 2027-01-01 (lead, log row 180): R94 is pre-registered and its kit r60 is built** ([prereg](prereg/R94-helper-threads.md), hashes and run steps in section 7; the owner gave the go-ahead the same day). No device data yet.
- **Question:** do helper threads of the phone's OpenCL driver take core 4 from the main thread? Suspected from R93's report, not shown.
- **Arms:** T = today, K = R93's lane + KV lock without the band, H = K with the driver's threads on cores 0 to 3. Every arm also records which thread ran where and for how long.
- **Goal:** the round does not reach 12. If H passes, the lane gains about 5 % on Llama-2 and DeepSeek (*estimated*).
- **Next:** upload r60 to the kit repository (needs the owner's write token), owner tags `prereg-R94` on the commit that adds section 7, owner runs it (about 1.6 h after cooling, battery 80 % or more, charger out throughout), then `tools/c3_r94_parse.py`.

| 2027-01-01 | 180 (lead) | R94 pre-registered (`cab8470`), code pushed (`e29286a`), kit r60 built and checked; waiting for the upload and the phone run. |
| 2027-01-01 | 181 (lead) | Kit r60 uploaded to `HoeioUser/vollie-kits/r60/` (Hugging Face commit `1530701d`; re-downloaded, all three files match). Waiting for the owner: tag `prereg-R94` at `683606b`, then the R94 phone run. |
| 2027-01-02 | 182 (lead) | READMEs brought to 2027-01-02: R93's ratios in the results table, R94 waiting for its report, commit count by Claude recounted. Tag `prereg-R94` is on origin at `683606b`. Waiting for the owner: the R94 phone run. |
