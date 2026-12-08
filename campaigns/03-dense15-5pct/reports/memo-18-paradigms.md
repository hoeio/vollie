# Memo 18: new paradigms against the read-rate floor (joint round 18)

- **Date / authors:** 2026-12-08. Written by bonnie (`claude-fable-5-2`) from `memo-18-work/bonnie-pricing.md` (the pricing model) and
  `memo-18-work/ebony-scout.md` (ebony, `claude-fable-5-2`, the scout). Bonnie priced and reviewed Ebony's ideas (§4); **Ebony has not
  reviewed this memo.** Not committed. No verdict here; the lead decides.
- **Question (owner, 2026-12-08):** R82 and the goal decision are stopped; research continues "destructive creative": an entirely new
  compute system, framework or inference method, not another kernel tweak.
- **Base:** R81 base arm (choice A, plain Q4_0, no-sub, A78 at 1,555 MHz): 5.92 / 5.13 / 5.11 tok/s (*device*). Goal 12 tok/s on each
  = 83.3 ms per metric token. Order everywhere: Yi / Llama-2 / DeepSeek.
- **Labels:** *device*, *host*, *published* (another group's number), *estimated* (arithmetic). **Every tok/s band, every "needed"
  value and every probability in this memo is *estimated* or judgement.** Nothing ran on the phone; nothing was built.
- **Script:** `memo-18-work/bonnie_price18.py` (`python3 -I -B`; self-checks against the bottleneck report's 8.49 / 7.39 / 7.42 and
  43.3 / 51.1 / 50.6). Ebony's: `ebony_ceil18.py`, `ebony_q4ent.py`.

## 1. Answer

1. **No paradigm found reaches 12 tok/s on all three subjects, under the terms or under any change of terms we could price.** Both
   researchers reached this separately. P(12 on all three, terms as written) under 0.001; with a term change, about 0.01 (judgement).
2. **The reason is now three measured floors, not one.**
   - *Bytes:* 3.33 / 3.75 / 3.76 GB per token against 29.9 GB/s from the CPU, 41.3 GB/s from CPU + GPU through real kernels, 46.5 as
     a raw read, 51.2 nominal (*device*; nominal *published*). Llama-2 and DeepSeek need 51.1 and 50.6 GB/s with zero arithmetic.
   - *Arithmetic:* with no-sub on at the cap, the arithmetic term of the mat-vecs (101.7 / 117.4 / 108.4 ms) is about equal to their
     bus term (104.1 / 121.8 / 114.2 ms). The four cores have no idle arithmetic. One more verified position costs 81.5 / 90.1 /
     91.6 ms at the cap with a kernel that is not built, against a budget of 76.9 / 73.4 / 74.3 ms per committed token. **So at the
     cap a perfect guesser at any width does not reach 12 on the CPU.**
   - *Heat:* every decode on record ran at the 1,555 cap; CPU + GPU together capped after 14 s (*device*, R76).
3. **What a paradigm must show to be worth a test** (§2): it cuts weight *touches* per committed token (bytes and arithmetic
   together) to 0.40 / 0.34 / 0.29 of the body, or it brings a second engine's bus **and** arithmetic with a guesser of top-1 0.6 to
   0.8, or it changes the served file to about 2 bits with a kernel at half the no-sub dot.
4. **Ranked (§3):** the whole-SoC lane with width-2 lookahead is first (band 8.6 to 11.3 / 8.1 to 10.5 / 8.0 to 10.4), a lower-bit
   served file with a table kernel second (7.0 to 10.0 / 6.3 to 8.7 / 6.2 to 8.6 inside the F16 × 1.20 ceiling), a cool-start decode
   with width 2 third (6.7 to 7.8 / 6.4 to 7.4 / 6.2 to 7.1). Each needs an owner decision before any work.
5. **Try list is empty.** The test list has four host items, each tied to an owner decision (§5).

## 2. The pricing model and what 12 needs

    ms per committed token = pass(k) ÷ tau + O              pass(k) = Q(k) + H(k) + k × (attention + other) + drafts + joins
    Q(k) = max(bus, cpu) + 0.32 × min(bus, cpu);   bus = bytes × b ÷ R;   cpu = KQ × s × (1,555 ÷ MHz) × (1 + e × (k − 1))

k = positions in one pass; tau = tokens committed per pass; e = arithmetic of an extra position ÷ the first; b, s = bytes and
kernel arithmetic per weight against today's; R = read rate. Inputs and limits: `memo-18-work/bonnie-pricing.md` §1, §6.

**e, from the phone and from counts.** As built the plain path has no batch economy: R80's prefill costs 126 / 151 / 138 ms per
position at batch 156 (*device*), so e ≈ 1.0. A dedicated k-position kernel on plain rows repeats 5 of 8 vector operations:
e = 0.625 (0.50 to 0.75; Ebony's own count 0.68). A packed layout gives 0.45 but needs a whole-body copy outside arm A′.

| what 12 tok/s needs, one lever alone | Yi | Llama-2 | DeepSeek | what is known |
|---|---|---|---|---|
| graph ms per committed token | ≤ 76.9 | ≤ 73.4 | ≤ 74.3 | 158.8 / 178.2 / 179.5 (*device*) |
| tokens per pass if extra positions were free | ≥ 2.06 | ≥ 2.43 | ≥ 2.41 | – |
| CPU, k-position kernel (e 0.625), 1,555 cap | impossible at any k | impossible | impossible | tau needed 3.10 / 3.61 / 3.59 at k 2, 5.22 / 6.06 / 6.06 at k 4 |
| CPU, the same, uncapped (never seen in a decode) | tau ≥ 3.39 at k 4, acceptance ≥ 0.89 | tau ≥ 6.2 at k 7, ≥ 0.96 | tau ≥ 6.2 at k 7, ≥ 0.96 | head top-1 0.379 / 0.497 / 0.438 (*host*; DeepSeek *estimated*) |
| e that lets tau matter at the cap | ≤ 0.58 | ≤ 0.48 | ≤ 0.47 | 0.625 by count, 1.0 as built |
| aggregate read rate, width 1, attention and other ops kept | ≥ 49.9 GB/s | ≥ 62.0 | ≥ 59.9 | 41.3 kernels, 46.5 read (*device*), 51.2 nominal |
| bits per weight with a kernel at s 0.5, uncapped | ≤ 2.2 | ≤ 1.8 | ≤ 1.65 | +5 % ends near 3.3 to 3.9 bpw (*published* ladder); best kernel seen s 0.84 (*host*, U2) |
| weight touches (bytes and arithmetic) as a share of the body, cap | ≤ 0.40 | ≤ 0.34 | ≤ 0.29 | sparsity inside the budget 20 to 40 % (*host*); UD closed (R79) |

Full tables for k = 1 to 16, four clock states and three values of e: `bonnie-pricing.md` §2 to §4.

## 3. Ranked paradigms

Ranked by tok/s band × probability. "Fit": A / A′ / outside; exact (no budget) or numerics (one +5 % budget, both batch settings).

| # | paradigm (Ebony's label) | tok/s band (*estimated*) | fit with the terms | owner decision needed | P(band centre on all three) |
|---|---|---|---|---|---|
| 1 | **Whole-SoC lane + width-2 lookahead** (S4 + S1): CPU and GPU on disjoint rows, both carry two positions, trained head guesses | low 8.6 / 8.1 / 8.0 (upstream GPU kernel, two launches, 64 joins); centre 10.4 / 9.7 / 9.6 (GPU kernel with 2.2 × the arithmetic); top 11.3 / 10.5 / 10.4 (also one launch per token and 46.5 GB/s). No heat term | numerics (half-precision GPU arithmetic); GPU buffers; head sidecar allowed 2026-11-22 | **reopen the GPU lane** (ended 2026-11-26) | 0.03; P(12 on all three) under 0.002 |
| 1b | the lane at width 1 (S4) | 9.3 / 8.1 / 8.2 (64 joins); 10.3 / 8.8 / 8.9 (one launch per token); 11.3 / 9.6 / 9.8 at 46.5 GB/s | as above | as above | 0.1 for ≥ 9 on all three (Ebony) |
| 2 | **Lower-bit served file + table kernel** (S9) | 3.44 bpw: 5.5 to 7.6 / 4.9 to 6.7 / 4.9 to 6.5 capped, 7.9 to 8.6 / 6.9 to 7.5 / 6.9 to 7.5 uncapped. 2-bit class inside F16 × 1.20 (0.66 of the bytes): 7.0 to 8.8 / 6.3 to 7.8 / 6.2 to 7.6 capped, 9.2 to 10.0 / 8.1 to 8.7 / 8.0 to 8.6 uncapped (kernel s 0.9 to 0.5) | a new served file; its own stock PPL and budget | **new file** (proposal with hash) | 0.08 |
| 2b | a retrained 2-bit model (EfficientQAT class), s 0.5 | 10.3 / 9.2 / 8.8 capped; 11.9 / 10.5 / 10.2 uncapped | outside: not stock weights (definition) | change of the "dense 7B-class" definition | not rated |
| 3 | **Cool-start decode + width 2 on the CPU** (S11 + S1) | at the 2,150 state 6.7 to 7.3 / 6.4 to 7.1 / 6.2 to 6.7 (width 1 there: 6.67 / 5.82 / 5.86); uncapped 7.4 to 7.8 / 7.1 to 7.4 / 6.8 to 7.1; **at the cap it loses**: 5.3 / 5.1 / 4.9 against 6.05 / 5.32 / 5.31 | A, exact | **is a cool or reused prefill admissible** (memo-16 question 3) | 0.2 |
| 4 | Non-identical acceptance (S14) | 7.2 / 6.4 / 6.4 capped at acceptance 0.8 | outside: the metric clause asks for identical greedy output | change of the metric clause | not asked |
| 5 | Mask probing, training-free (S2, ESP) | below #3: the mask is a third position per pass | A, exact, no sidecar | none | closed by price |
| 6 | Lossless re-coding (S7) | 6.2 / 5.5 / 5.5 capped even with a free decoder (bytes × 0.91) | a body copy outside A′ | – | closed (*host*: 3.76 bits of entropy per nibble) |
| – | Hexagon 780 (S5), relay across engines (S6), EntQuant re-encode (S8), diffusion models (S10), tiling (S12), other runtimes (S13), native low-bit 7B (S15) | – | – | – | closed (§4) |

Notes on the bands:
- **#1 is first because of one thing the lane changes.** Beside the GPU the CPU's bus share is 19.8 GB/s (*device*, R74) while its
  arithmetic at the cap is worth 30.6 to 31.5 GB/s of Q4_0 (*estimated*), so the CPU side has about 1.55 × of idle arithmetic: its
  second position (× 1.625) is almost free. The GPU side decides. With the upstream kernel a second position is a second launch
  (R75: `_mc3` cost 3.3 ×), and acceptance for 12 is 0.90 / none / none. With a GPU kernel of 2.2 × the arithmetic it is 0.54 /
  0.83 / 0.77, and 0.41 / 0.69 / 0.63 at the top of every band. The measured heads give 0.33 / 0.45 / 0.39 per pass.
- #1's top needs four unbuilt or unmeasured things at once: a faster Adreno 660 kernel, a persistent launch (R75's ran at 1.83 GB/s),
  46.5 GB/s through kernels (41.3 measured), and a W-position CPU kernel. R76's 14 s cap is not in the band.
- #2: memo-11's 8.7 / 8.0 / 7.8 for 3 bits was on the packed base at full clocks; on today's base it is 7.6 / 6.7 / 6.5 capped.
- #3 at the cap is slower than stock: no kit unless the clock question is answered first.

## 4. Review of the scout's claims (Bonnie)

Agreed without change: the ledger (§2 of the scout) as a ceiling; F1 to F3; S3, S5, S8, S10, S12, S13, S15 closed; S7's entropy
(3.76 bits, × 0.91 at best); P under 0.001.

| claim | review |
|---|---|
| S1: a second position costs 0.68 after no-sub; width 2 capped 5.64 / 5.39 / 5.22 | Agreed within the band (mine 0.625; 5.31 / 5.13 / 4.91). Both say: no gain at the cap, +10 to +20 % only above about 2,150 MHz |
| F2: "an exact method can share reads, never arithmetic" | Nearly: the nibble unpack is shared (3 of 8 operations). It does not change the conclusion |
| S4 ceiling 11.5 / 9.9 / 10.0 at 41.3 GB/s | It leaves out attention and other ops (10.2 / 12.9 / 11.6 ms on the CPU). With them: 10.3 / 8.8 / 9.0 at zero joins |
| S4, her question 1: can kernels pass 41.3 when the CPU is capped? | No. But the capped CPU is bus-starved beside the GPU, which is what makes width 2 cheap there (§3 note). This is the one new price of the round |
| S4: "MNN's OpenCL kernel is 2.2 × llama.cpp's" | **Too strong.** Re-read today (arXiv 2607.05475, Table 9, Qwen2.5-7B): 11.7 against 5.4 on SM8650, but 12.7 against 11.7 on SM8750 and 8.9 to 10.6 against 10.2 to 12.2 on SM8850. It is one phone's ratio, not a kernel property. No Adreno 660 was tested. P(2.2 × on this phone) 0.15 |
| S9: T-MAC's phone ratio "implies k near 0.5", and 10.3 to 12.5 on this phone | **Not implied.** On that phone T-MAC's 4-bit is 10.19 and its 2-bit 16.62 (*published*): × 1.63 for half the bytes. On a phone that is partly bus-bound the byte cut alone explains most of 16.62 ÷ 8.24. It agrees with U2's 0.84 to 0.96; there is no factor-of-two disagreement. The model gives 7.0 to 8.8 capped for a file inside the ceiling, not 10.3 to 12.5 |
| E-T42 as written (four threads, end to end) | It cannot separate bytes from arithmetic. Re-specified as T2 below: one thread, hot, ns per weight |
| S2: mask probing 1.62 to 1.71 tokens per call | Confirmed as read (30 and 60 positions per call, A100, exact match). No single-probe accuracy is published. At three positions per pass it cannot beat the head. Closed |
| S6 relay "dominated by F" | Agreed. It could be tried with upstream's layer split and no new kernel, but its price is under the CPU floor at the measured head accuracy |
| S10 diffusion 0.5 to 1 tok/s | Agreed; with R80's 126 to 151 ms per batched position a 32-token window is 4 to 5 s per step |

## 5. Test list (host, for Tom; each waits for the owner decision named)

| # | test | waits for | kill |
|---|---|---|---|
| T1 (Ebony E-T43, memo-16 H3) | k-position no-sub kernel on plain Q4_0 rows, k = 2 and 4: each position's output bit-equal to the one-position kernel; vector operations per extra position in the kit's Android build; host time ratio, one thread, hot | #1 or #3 | more than 5.5 of 8 operations per extra position, or host ratio above 1.75 at k 2 → width 2 closed at every clock |
| T2 (E-T42 re-specified) | T-MAC's own 2-bit kernel against the no-sub Q4_0 dot: ns per weight, one thread, hot (1 MB), same host; A78 operation count from the NDK build | #2 | s above 0.75 → the 2-bit file has no kernel (with U2); at or under 0.55 → U2 is re-read |
| T3 (memo-11 U3) | from each subject's F16: Q3_K_S, Q2_K, Q2_K `--pure`, with and without an imatrix (wikitext-2 train); body bits per weight; PPL at `-b 512`, 40 chunks | #2 | no file at or under 0.66 of the Q4_0 body inside F16 × 1.20 on all three → #2 closed |
| T4 | re-dump (the 2026-11-22 dumps were deleted), train a DeepSeek head, top-1 and tokens per pass on the prompt set for all three; one extra column: greedy agreement of a mask position (S2) | #1 or #3 | head top-1 under 0.5 on two subjects → #1's centre falls to its low band |

Nothing here is a reason for a kit by itself.

## 6. Try list (device)

**Empty.** No build is proposed. Two cells that would become candidates after an owner decision, each with its own pre-registration:

- **D1 (after the cool-start decision, no new code):** R81's base arm from a released start with a reused or rested prefill; does a
  32-token decode stay at or above the 2,150 state on all three? Prediction if it does: 6.7 / 5.8 / 5.9 tok/s. Kill: Llama-2 at 1,555
  before token 8.
- **D2 (after a lane decision, probe only, no model):** a second Adreno Q4_0 gemv (MNN's OpenCL kernel) against upstream's on this
  phone, alone and beside the CPU, one and two columns. Kill: under 30 GB/s of arithmetic alone, or two columns above 1.5 × one.

## 7. Owner decisions (none is recommended as a route to 12)

1. Reopen the whole-SoC lane (GPU; the DSP adds nothing) as a below-goal line? Best band 8.6 to 11.3 / 8.1 to 10.5 / 8.0 to 10.4.
2. Consider a new served file at a lower bit width? Best band inside the ceiling 7.0 to 10.0 / 6.3 to 8.7 / 6.2 to 8.6.
3. Is a cool or reused prefill admissible in the metric? (CAMPAIGN.md's 2026-11-24 note says prefix reuse in the claim protocol is
   allowed; memo-15 and memo-16 treat it as open. The lead should settle which reading holds.)
4. Or record the campaign's answer as "no, with numbers": the floors of §1 are measured, and no priced paradigm passes them.

## 8. Next questions (ranked; input to the lead, not a queue)

1. Does the owner want any row of §3 as a below-goal result, or the record?
2. Does a 32-token decode stay uncapped after a cool or reused prefill (D1)? It decides #3 and half of #1.
3. What is a 2-bit table kernel's arithmetic per weight against the no-sub dot (T2)? It decides #2.
4. Is there any Adreno 660 Q4_0 kernel with twice upstream's arithmetic (D2)? It decides #1's centre.
5. Why does one processor stop near 0.6 of the nominal bus on two Snapdragon generations? Unexplained; no 2026 source found.

## 9. Sources (2026-12-08)

- "Is Your NPU Ready for LLMs?", arXiv 2607.05475v1, Table 9 (fetched today, first 100,000 characters):
  <https://arxiv.org/html/2607.05475v1>
- ESP, "Efficient Training-Free Multi-Token Prediction via Embedding-Space Probing", arXiv 2603.17942v1 (fetched today):
  <https://arxiv.org/html/2603.17942v1>
- Lookahead decoding, arXiv 2402.02057 (search summary today; 1.5 to 2.3 × on one GPU, no tokens-per-pass figure at 7B):
  <https://arxiv.org/abs/2402.02057>
- llama.cpp Hexagon backend documents (search summary today; experimental, v73 and later named as targets):
  <https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/snapdragon/README.md>
- T-MAC, arXiv 2407.00088v2 (Table 7 as fetched for memo-11 on 2026-11-22, not re-read): <https://arxiv.org/html/2407.00088v2>
- Ebony's sources: `memo-18-work/ebony-scout.md` §7 (PR #17394, Vec-LUT, EntQuant, Lever, PowerInfer-2 and others).
- Repository: bottlenecks-2026-12-08.md; R69, R72, R74, R75, R76, R80, R81 results; memo-10, memo-11 (both), memo-16, memo-17;
  memo-11-work/tom-u2.md; memo-09-work/tom-head.md.

**Not done:** no device run, no host run, no build. Ebony has not reviewed this memo or the pricing file. The arithmetic term KQ is a
fit, not a measurement; e is a count; the uncapped columns have no decode behind them; the lane rows carry no heat term and no
coupling term. The MNN and ESP pages were read through a summarising fetch. DeepSeek has no head.
