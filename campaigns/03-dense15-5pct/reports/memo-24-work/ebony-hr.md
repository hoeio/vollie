# memo-24 work: review of HR (hot head rows exact, cold rows from a sketch) and T40 (Ebony)

2026-12-15. Reviewer: Ebony (`claude-fable-5-2`). Subject: Bonnie's HR, [bonnie.md](bonnie.md) sections 2.5 and 9, row T40.
Owner, 2026-12-15: "검토를 진행하세요". Triples are Yi / Llama-2 / DeepSeek. Labels: *host* = computed on the laptop from
dumps; *estimated* = arithmetic on the memo-19 to memo-24 price model; *published* = from a paper. No device number is
new here. No perplexity run was made. The verdict belongs to the lead; what follows is the test result against the written
lines and my reading.

## 1. Short answer

1. **T40 as written: the kill line is met on all three subjects, in all four cells** (*host*). Best written cell (hot share
   0.5, rank 512): loss **0.138 / 0.080 / 0.258 nat** against a pass line of 0.003 and a kill line of 0.01; argmax agreement
   0.9865 / 0.9867 / 0.9756 against 0.998. DeepSeek at its written share 0.3: 0.354 nat, 0.9666.
2. **Why (structural, not a tuning miss):** the N7 sketch ranks rows; it does not give their values. At rank 512 it puts the
   true token's logit 9.6 nat too low on average (Llama-2, *host*; rank 2,048 still 3.9 nat), so every position whose next
   token is a cold row loses 8 to 11 nat, and the loss is (share of cold next tokens) × about 9 nat. The pass line then
   needs a cold share under 0.03 %; a fixed set leaves 1.0 to 2.5 % at hot share 0.5 and still 0.07 to 0.34 % at 0.9.
3. **Bilingual question (section 9 item 2): my reading is no.** With the English calibration of the written line, held-out
   Chinese chat text loses **3.50 / 4.03 / 1.72 nat** at hot share 0.5 (4.17 / 5.88 / 6.55 at 0.3), argmax agreement 0.64 /
   0.49 / 0.90 (*host*). The English gate sees none of it. Calibrating on both languages moves the hole to the next
   language instead of closing it (section 4).
4. **Price:** Bonnie's arithmetic reproduces (section 2), but it prices a cell that is killed. HR as written is worth 0.
5. **Recommendation: close HR as written.** One variant survives the English numbers on two subjects (HR + exact rescoring of
   the sketch's best 256 cold rows, "HR+R"); it is the closed screen class with a better screen, it still fails the
   bilingual reading, and it does not carry Llama-2 or DeepSeek to 12. I would record it as closed with its numbers
   (section 5), not carry it as a live lever.

## 2. The pricing (−2.7 / −1.2 / −5.0 ms)

- **The arithmetic is right for the cell it describes** (*estimated*). Head on C2b: 5.1 / 2.6 / 8.2 ms for 215 / 108 / 344 MB
  of Q6_K, which is 42 to 44 GB/s (GPU and CPU bus shares 24.5 + 19.5). Hot shares 0.40 / 0.50 / 0.30 and a sketch of
  cold rows × 512 bytes (19.7 / 8.2 / 36.7 MB, 0.45 / 0.19 / 0.83 ms at the same rate; she writes 0.5 / 0.2 / 0.9):
  −2.56 / −1.10 / −4.84 ms on the head term, −2.68 / −1.17 / −4.99 ms through the tok/s row (16.52 / 12.47 / 12.98). I
  get her numbers within 0.15 ms.
- **What the price leaves out** (each small, none changes the class): the projection of the state onto the basis
  (512 × 4,096 values, 2 to 8 MB and 2 M multiply-adds per token, about 0.05 to 0.2 ms, *estimated*); a row-gather form of
  the head kernel on both engines, or a derived copy of the hot rows (0.3 to 0.5 of 215 / 108 / 344 MB; a head copy was an
  open owner question in memo-12); the sidecar (cold rows × 512 bytes plus the basis: about 22 / 10 / 39 MB) and the
  calibration text it is fitted on.
- **HR does not add to N7.** In the X1s-type stacks the head already runs in the GPU's shadow; HR's saving exists only where
  the head is on the critical path (C2b with the head on the lane, as she priced it). This is stated nowhere in 2.5.
- **The hot shares were chosen before any measurement.** The written T40 line allows 0.5 for Yi and Llama-2 and 0.3 for
  DeepSeek; the price uses 0.40 / 0.50 / 0.30. No tested share passes (section 3), so no share has a price.
- **Her cost guess (+0.3 to +1 % of perplexity) is off by more than an order of magnitude** on the written form: 0.08 to
  0.54 nat on the prompt set is × 1.08 to × 1.72 in perplexity terms (*host*, the set's positions, not a wikitext run).
  On the gate's own text the share of cold tokens is higher than on the set (wikitext-2 train tokens, hot 0.5: 2.0 / 2.4 /
  2.9 % against 1.6 / 1.0 / 2.5 %, *host* count), so the gate would not be kinder.
- **Budget room** (T30, scored 2026-12-15): Yi 42 % sits at 1.0379 (`-ub 1`), Llama-2 35 % at 1.0237, DeepSeek has no passing
  cell. Even a head rule that cost 0.003 nat would have had to be paid from that.

## 3. T40, run as written

**How it was run (the lines of [bonnie.md](bonnie.md) row T40 are unchanged).** Script [ebony_hr24.py](ebony_hr24.py), output
[ebony-hr24-out.txt](ebony-hr24-out.txt); no model run for the written line.

- *States and next tokens:* `lab/c3/head/m21/<m>/set-nosys.a16` and `.arows` (32 English prompts, every position of prompt
  and greedy reply: 6,763 / 6,701 / 5,543 positions). "Next" is the fifth column of `.arows` (the text's token at prompt
  positions, the greedy token at reply positions).
- *Exact head:* the served `output.weight` (Q6_K), dequantised with gguf-py, times the dumped final state.
- *Hot set:* **from the training dump's next tokens, as written.** Only the training states (`train.a16`) were deleted on
  2026-12-13; the token file `train.arows` is still there (688,139 / 691,564 / 637,531 next tokens of memo-21 T23's
  training text: oasst1 English, Apache-2.0, and dolly-15k, CC BY-SA 3.0, 3,000 pairs, tokenised by the dump tool with each
  subject's own tokenizer and template). So no substitute text was needed. Hot set = the top share × n_vocab rows by count;
  rows never seen (count 0) are filled in by lower token id (my rule; the line does not give one). Distinct next tokens:
  26,379 / 17,439 / 31,765, so at share 0.5 on Yi and DeepSeek part of the hot set is filled by id.
- *Sketch:* memo-20's N7 object exactly as memo-19 T3 measured it (`tom_t3_analyse.sketch`): basis = top eigenvectors of the
  second moment of the 12,800 / 12,489 / 12,776 wikitext-2 train decode states (`lab/c3/head/m19/<m>/wikiA.h16`), rows and
  state int8 with one scale per row. Used as a value: both scales multiplied back.
- *Score:* loss = mean of log p_exact(next) − log p_HR(next); agreement = same argmax as the exact head.

**Result (*host*; prompt set, English; arm A = the written line).**

| hot share | rank | loss, nat | argmax agreement | next token is a cold row | loss when it is |
|---|---|---|---|---|---|
| 0.3 | 256 | 0.422 / 0.540 / 0.433 | 0.9688 / 0.9497 / 0.9666 | 3.5 / 5.1 / 3.5 % | 12.4 / 11.0 / 13.0 |
| 0.3 | 512 | 0.333 / 0.408 / **0.354** | 0.9688 / 0.9497 / **0.9666** | same | 9.9 / 8.4 / 10.8 |
| 0.5 | 256 | 0.178 / 0.107 / 0.312 | 0.9865 / 0.9867 / 0.9756 | 1.6 / 1.0 / 2.5 % | 11.9 / 11.1 / 12.9 |
| 0.5 | 512 | **0.138 / 0.080** / 0.258 | **0.9865 / 0.9867** / 0.9756 | same | 9.4 / 8.4 / 10.8 |

**Against the written lines.** Pass (loss ≤ 0.003 nat and agreement ≥ 0.998 on all three at a hot share ≤ 0.5, 0.3 on
DeepSeek): **not met on any subject in any cell.** Kill (loss > 0.01 nat on any): **met on every subject in every cell**, by
a factor of 8 to 54. The agreement equals one minus the cold share: whenever the next token is a cold row, HR loses it.

**The cause** (*host*, Llama-2, every 13th set position, 516 positions; run inline with the script's functions, not in
the output file; a diagnosis, not a line of T40): the true token's exact logit is 23.3 on average; the sketch's value
for it is lower by 12.2 at rank 256, 9.6 at rank 512, 7.0 at 1,024 and 3.9 at 2,048. The int8 rounding is not the cause
(float and int8 agree within 0.01). The set's states have 45 % of their energy inside the top 512 basis directions; over all
rows the sketch's error is only 1.55 rms, but the row that matters is the one aligned with the state, and that is the row
the truncation hurts most. A sketch that is good enough to rank (N7's use) is far from good enough to stand in for a logit
next to exact ones.

## 4. Chinese text, and a language in neither calibration (beside the written lines)

Not part of T40's lines; reported beside them as the task asked.

**Text and method.** OpenAssistant/oasst1 (Apache-2.0), the file already on disk from memo-21 T23
(`lab/c3/t23-dl/oasst1/`): the 385 Chinese pairs (first prompter message and its rank-0 reply), written by
[ebony_hr24_zh.py](ebony_hr24_zh.py) in the forms `c3_head_dump`'s `C3_HEAD_REPLY` takes. **This part is a model run:**
`c3_head_dump_t23` (Metal, `C3_HEAD_ALLPOS=2`, teacher-forced, the command of `tom_t23_queue.sh` step 2 with the new
files) gave final states at every position: `lab/c3/head/m21/<m>/zh24.*`, 79,123 / 117,186 / 79,398 positions, 3 to 8
minutes per subject. Pairs with index % 4 = 1 are scored (18,432 / 26,031 / 18,431 positions); the others are the
Chinese fit text. A second dump, `x24.*`, holds 60 Russian, 50 Japanese and 5 Korean pairs from the same file, scored
only. The new dumps take 3.0 GB under `lab/` (untracked).

- **Arm A** = the written line's calibration (English).
- **Arm B** = bilingual calibration: hot-set counts = relative frequency in `train.arows` + relative frequency in the
  Chinese fit text; basis = wikitext states' second moment + the Chinese fit states', each per row. The Chinese fit is
  small (about 61,000 to 91,000 tokens, 8,817 / 2,108 / 8,309 distinct), so arm B understates what a large Chinese corpus
  would do for Chinese; it does not understate the third-language rows.

**HR as written (no rescoring), rank 512, loss in nat / argmax agreement (*host*).**

| scored text | arm | hot | Yi | Llama-2 | DeepSeek |
|---|---|---|---|---|---|
| Chinese, held out | A (English) | 0.3 | 4.17 / 0.290 | 5.88 / 0.282 | 6.55 / 0.279 |
| Chinese, held out | A (English) | 0.5 | 3.50 / 0.643 | 4.03 / 0.495 | 1.72 / 0.899 |
| Chinese, held out | B (bilingual) | 0.3 | 0.630 / 0.913 | 0.011 / 0.994 | 0.664 / 0.924 |
| Chinese, held out | B (bilingual) | 0.5 | 0.604 / 0.917 | 0.004 / 0.998 | 0.413 / 0.956 |
| English set | B (bilingual) | 0.5 | 0.176 / 0.983 | 0.099 / 0.990 | 0.275 / 0.974 |
| Russian | B (bilingual) | 0.5 | 4.51 / 0.202 | 3.98 / 0.206 | 2.22 / 0.838 |
| Japanese | B (bilingual) | 0.5 | 2.44 / 0.752 | 2.03 / 0.711 | 1.07 / 0.922 |
| Korean (5 pairs, 645 to 833 positions) | B (bilingual) | 0.5 | 2.79 / 0.770 | 2.09 / 0.690 | 2.54 / 0.780 |

Readings:

- **The gate cannot see the cost.** Arm A is the calibration the written line asks for; the wikitext gate is English. On
  Chinese the next token is a cold row at 72 / 73 % of positions on Yi / DeepSeek at share 0.3, and at 38 / 12 % at 0.5
  (DeepSeek's 12 % is an accident of my fill rule: filling by id brings in 5,949 CJK rows). Bonnie flagged this class; the
  size is new.
- **Structure of the vocabularies** (*host* count): rows whose token holds a CJK ideograph: 21,356 / 700 / 18,052 (33 % /
  2 % / 18 % of the head). The English hot set at 0.3 holds 11 / 0 / 34 of them. Yi cannot hold its English hot rows and
  its Chinese rows inside a share of 0.3 (19,200 rows), and arm B at 0.3 costs the English set twice what arm A does
  (0.673 against 0.333 nat on Yi).
- **Bilingual calibration moves the hole.** With arm B, Chinese is repaired only on Llama-2 (which spells Chinese in a few
  hundred rows and byte tokens); Yi and DeepSeek still lose 0.4 to 0.7 nat on held-out Chinese, and Russian, Japanese and
  Korean lose 1 to 4.5 nat. The owner writes Korean. A fixed set has a text it was not fitted on, for every fit.
- **Generalised / did not:** the failure on the English set and on out-of-calibration text is on all three subjects. What
  did not generalise is the repair: bilingual calibration works on Llama-2's vocabulary and not on the two subjects it was
  meant for.

## 5. How HR differs from N7 and from the closed one-bit screen; the variant HR+R

| | what the cheap object does | what is read exactly | output | bytes saved | state |
|---|---|---|---|---|---|
| **N7** (memo-19, memo-20) | ranks; proposes the token so that the next pass can start | the whole head, every token, in the GPU's idle time; a mismatch redoes the pass | identical | none (time is hidden, not removed) | open; rank 512 misses 1.1 / 0.1 / 1.8 % of passes (*host*, memo-19 T3) |
| **one-bit screen** (C7; memo-12 r13) | ranks; chooses K rows per token | the K rows it chose (dynamic) | approximate | most of the head | closed: Llama-2 missed the token at 0.66 % of rows at any K, +0.046 in log-probability (*host*) |
| certified sub-vocabulary (memo-17) | bounds | rows the bound cannot exclude | identical | none: 97 to 100 % of rows remain | closed |
| **HR** (this review) | gives values for 50 to 70 % of rows | a fixed set, the same for every token | approximate | 50 to 70 % of the head | **T40 kill met** |
| **HR+R** (not in T40's lines) | values, and ranks the cold rows | the fixed set and the sketch's best 256 cold rows | approximate | as HR minus 0.9 MB | below |

HR is the only one of these whose exact part ignores the state. That is why it is cheap (no join, no selection) and why it
fails: the token that matters at a position is by definition state-dependent. N7 pays for exactness with a full read; the
one-bit screen and HR+R choose rows per token and are approximate where the ranker misses.

**HR+R**, computed in the same run (*host*; rank 512, 256 cold rows rescored; loss nat / agreement):

| scored text | arm | hot | Yi | Llama-2 | DeepSeek |
|---|---|---|---|---|---|
| English set | A | 0.3 | 0.0068 / 0.9993 | 0.0109 / 0.9997 | 0.0153 / 0.9991 |
| English set | A | 0.5 | −0.0011 / 0.9999 | 0.0006 / 0.9999 | 0.0040 / 1.0000 |
| Chinese, held out | A | 0.5 | 0.831 / 0.955 | 0.194 / 0.992 | 0.529 / 0.980 |
| Chinese, held out | B | 0.5 | 0.032 / 0.9991 | −0.004 / 1.0000 | 0.017 / 0.9993 |
| Russian | B | 0.5 | 0.171 / 0.991 | 0.132 / 0.997 | 0.447 / 0.981 |
| Japanese | B | 0.5 | 0.035 / 0.9992 | 0.021 / 0.9995 | 0.038 / 0.9989 |

- Against T40's numbers (it is not T40's mechanism, so this is not a pass): Yi and Llama-2 are inside 0.003 nat and 0.998 at
  hot 0.5; DeepSeek is not at its written share (0.3: 0.0153) nor at 0.5 (0.0040). At rank 256 only Llama-2 and Yi at 0.5
  hold (0.0012 / 0.0013). A negative loss means cold rows got less mass than the exact head gives them, not a gain.
- It is the screen class that memo-12 closed, with the rank-512 sketch as the screen and a static tier in front; the
  structure is *published* as SVD-softmax (Shim et al., NeurIPS 2017: a low-rank preview of every row, then the top N rows
  at full rank; search summary and abstract only, not read in full). What is different this time: the English miss is more than
  ten times smaller than the one-bit screen's. What is not different: out-of-calibration text pays 0.13 to 0.83 nat
  (Chinese under English calibration; Russian under bilingual calibration), which is about 3 to 17 times the whole budget (0.049 nat), where
  the gate does not look. The sketch's basis is itself calibration: the ranker is weakest exactly where the hot set is.
- Price at hot 0.5 on all three (*estimated*): head × 0.5 plus the sketch of the cold half (0.37 / 0.19 / 0.60 ms) plus
  about 0.1 to 0.2 ms for the projection, the selection and 256 rows: **about −2.0 / −1.0 / −3.3 ms**, C2b about 16.3 /
  12.4 / 12.7 on the memo-24 centre. With T30's scored cells Llama-2 runs at 35 % (C2b 11.81, *estimated*): −1.0 ms gives
  about 11.95, still under 12; DeepSeek has no passing B16 cell at all. The selection needs the sketch's scores on the CPU
  before the 256 rows are read (one more join on a lane where joins are the cost), which the −0.1 to 0.2 ms does not
  cover without F.

## 6. Recommendation

- **Close HR as written** (T40: kill met on Yi, Llama-2 and DeepSeek in all four cells; cause structural). Suggested line
  for the closed list: "HR, fixed hot head rows with sketch values for the rest: 0.08 to 0.54 nat on the English set at hot
  0.3 to 0.5 (*host*, T40), 1.7 to 6.5 nat on Chinese; the N7 sketch underestimates the true token's logit by 9.6 nat at
  rank 512."
- **Do not open HR+R as a budget lever.** It needs a new T-line and an owner reading it would not get from these numbers:
  it is approximate exactly on text the gate does not hold, it is not large enough to decide Llama-2, and DeepSeek (the one
  subject it was large on) misses 0.003 nat at both shares and has no B16 cell to stack on. If the lead wants the head on
  the list at all, N7 remains the route that does not make this trade.
- **Disagreement with Bonnie, written down:** her 2.5 calls the sketch "memo-20's N7 object, used here as a value". My
  position: the object was only ever tested as a ranker (exact token inside the top 256), and T40 shows it is not a value.
  Her cost guess (+0.3 to +1 %) and P 0.2 followed from that reading. Her arithmetic on bytes and milliseconds I confirm.
  She has not seen this review.

## 7. What this is not

- Not a perplexity measurement: losses are on dumped positions (the 32-prompt set; oasst1 pairs), against the exact head
  on the same states. No `llama-perplexity` run, no gate text scored (only its tokens counted).
- Reply positions of the set score the greedy token (the exact head's own argmax), prompt positions the text's token; both
  are in the mean, and the out file gives them apart.
- The fill rule for unseen rows (lower id first) is mine and matters on DeepSeek's Chinese row (0.5); the Chinese fit text
  is small; Korean is 5 pairs. Template positions are included in every mean, as the line does not exclude them.
- The rank diagnosis is on Llama-2 only (516 positions).
- Git: commit `095f278` (09:40, Tom's desk tests) picked up early copies of `ebony_hr24.py` and `ebony_hr24_zh.py` from the work
  folder while this review was running. `ebony_hr24.py` has changed since (third-language block, `cov` mode);
  this file and `ebony-hr24-out.txt` are new. I have committed nothing.

## 8. Reproduce

```
P=<python with numpy on a fast BLAS>      # here ~/.pyenv/versions/3.11.9/bin/python; the default 3.8 one is 12x slower
$P -I -B campaigns/03-dense15-5pct/reports/memo-24-work/ebony_hr24.py .            # T40 and both beside-arms, about 25 min
$P -I -B campaigns/03-dense15-5pct/reports/memo-24-work/ebony_hr24.py . cov        # cold-token shares
# the beside-arm dumps (model runs, Metal): ebony_hr24_zh.py's docstring gives the two text commands; then per subject
# C3_HEAD_NGL=99 C3_HEAD_ALLPOS=2 C3_HEAD_NOTOPK=1 C3_HEAD_REPLY=<dir>/replies.txt lab/c3/head/m21/metal/c3_head_dump_t23 \
#   lab/c3/models/<m>-q4_0.gguf <dir>/prompts.txt lab/c3/head/m21/<d>/{zh24|x24} 1 1 8 1024
# (DeepSeek: C3_HEAD_RENDERED=1, prompts-deepseek-a.txt, replies-sp.txt, as tom_t23_queue.sh)
```

## 9. Sources

- Repository: [bonnie.md](bonnie.md) 2.5, 6, 7 (T40), 9; `bonnie_price24.py` and its output (head terms);
  `memo-19-work/tom-host-tests.md` 3.5 and `tom_t3_analyse.py` (the sketch); `memo-20-inventions.md` (N7 rows);
  `memo-12-work/bonnie-joins-r13.md` (one-bit screen); `memo-17-rest.md` (certified sub-vocabulary);
  `memo-21-work/tom_t23_queue.sh`, `tom_t23_data.py` (training text and its licences); STATUS update blocks of 2026-12-15.
- SVD-softmax: Shim, Lee, Choi, Boo, Sung, "SVD-Softmax: Fast Softmax Approximation on Large Vocabulary Neural Networks",
  NIPS 2017 (search summary of the proceedings page on 2026-12-15, not read in full):
  <https://proceedings.neurips.cc/paper/2017/hash/4e2a6330465c8ffcaa696a5a16639176-Abstract.html>
