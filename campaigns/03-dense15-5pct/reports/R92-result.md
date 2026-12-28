# R92 result (kit r58; scored against prereg/R92-share-and-kv.md, tag `prereg-R92` = `0c5cc0e`)

Sources: `device/vollie-c3probe-r58-2026-12-27T210002.json` (sha256 `53d859aa…f49f`) and `device/vollie-research-r58-2026-12-27T211957.json` (sha256 `4df995ee…e921`), parser output beside them.
Run 2026-12-27, from 21:00. Charger out, power saving off, deep-sleeping list on; both libraries have the registered hashes. Battery 92 % to 5 %.
Measured numbers are *device*. Triples are Yi / Llama-2 / DeepSeek.

## 1. Verdicts

| line | verdict | numbers | pass / kill |
|---|---|---|---|
| **S** moving share | **not measured** | no usable F or G run on Llama-2, none at all on DeepSeek | ≥ 1.04 on all / < 1.01 on two |
| **K** first token | **not measured** | same | ≤ 200 faults in 5 of 6 / stalls |
| **L** lane decode, G ÷ T | **not measured** | same | ≥ 1.10 on all / < 1.00 on two |
| **U** skipping kernel, K1s ÷ K1 | **KILL** | G 64: 0.858 / 0.853; G 16: 0.800 / 0.800 (tall / wide) | ≥ 1.20 in both shapes / anything less |
| **U2** two positions, union ÷ dense | **KILL** | 1.145 / 1.506 | ≥ 1.20 in both shapes / anything less |

**In plain words: the kernel question is answered, the lane question is not.** The decode broke down near the end of the first model and never recovered.

- **The parser also reports Yi as "not measured",** because the end-of-round file hash is missing (the round never reached its end). The pre-registration's text does not name that check. Without it the three verdicts are the same: each needs a second subject.
- **Correctness held** on all F and G runs with a working GPU: F repeats its tokens, no sampled product differs. All 116 probe cells are valid.

## 2. What went wrong in the decode

1. **The phone was hot from the start.** The probe ran first and took 10 % of the battery. Right after it the headroom reading was 1.46; the 10-minute cooling wait ended by timeout at 0.80 (gate 0.65), and the kit went on. The battery was at 34 °C (R90: 27 to 29 °C), the thermal status reached "severe" within the first five minutes, and the A78 cores ran at 1,075 to 1,555 MHz.
2. **One slow GPU submission switched the GPU off for good.** In the prompt of Yi's sixth F run one batch submission took 21.6 ms, over the lane's own 16 ms cap. The rule is: one overrun, GPU off for the whole process.
   Why that one was slow is **not known**: the submissions of that prompt averaged 4.2 ms, the same as in the runs before.
3. **The GPU's copies were never freed.** Every path that frees them first asks whether the GPU is up. So 1,415 MB of Yi's copies stayed in memory, also while Llama-2 was loaded (`copy_mb=1415.3` in its runs).
4. **Without that memory the model no longer fits** (our reading; free memory in today's decode fell from about 3.7 GB to 2.0 to 2.8 GB). Every later run, today's decode included, read about 2.4 to 3.5 GB from flash per token and ran at about 0.1 tok/s for over two hours, until the battery was at 5 %.

Points 2 and 3 are faults of our code (patches 0041 and 0043), not of the phone. Point 1 is a fault of the kit's order: probe first, and a cooling wait that gives up.

## 3. What Yi's 16 good runs show (reported, no line)

Median ms per token, tokens 2 to 32, before the collapse, GPU mostly at 443 MHz ([lead_r92.py](r92-work/lead_r92.py)):

| A78 clock | T (today) | F (lane) | G (lane + moving share + KV lock) | T ÷ F | F ÷ G |
|---|---|---|---|---|---|
| 1,440 MHz | 154.9 (4 runs) | 135.4 (3) | 140.7 (4) | 1.14 | **0.96** |
| 1,075 MHz | none | 156.5 (2) | 174.4 (2) | | **0.90** |

- **The lane beats today's decode again,** by 1.14 at equal clock (R90: 1.09). Median tok/s of these runs: T 6.24, F 6.80, G 6.39; best single run 6.92.
- **The moving share looks worse, not better, on Yi.** It did cut the CPU's wait, from about 18 to 10 to 13 ms per token at 1,440 MHz, but the products did not get faster. Two things grew at the same time: missed joins (62 to 88 against 24 to 31 per run) and page faults (183 to 406 against 18 to 28). Which of the two costs the time cannot be separated here.
- **The band does not stay in memory.** All 11 lane runs ended with only 0.88 to 0.91 of the CPU's pages resident; in R90, without the band, Yi had 1.00. The band's 0.3 GB is the likely cause, but free memory was also lower than in R90, and no arm without the band ran. No G run passes the residency gate.
- **First token:** at most 9 faults in all six G runs. Yi's KV is small and Yi had no such problem in R90, so this says nothing about the lock.

## 4. What the probe shows

Beside the GPU, median whole-matrix GB/s, tall / wide:

| kernel | rate | ÷ K1 |
|---|---|---|
| K1 (skips columns) | 18.18 / 16.49 | 1 |
| K1s, G 16 | 14.55 / 13.19 | 0.80 / 0.80 |
| K1s, G 64 | 15.59 / 14.07 | 0.86 / 0.85 |
| b1s (today, no skipping) | 15.60 / 13.63 | 0.93 / 0.83 |
| only reading the kept lines | 21.04 / 19.79 | 1.16 / 1.20 |

- **The repair made the kernel slower.** Even a loop that only reads the kept lines and computes nothing is just 1.16 / 1.20 times K1, so a kernel that also computes had almost no room to reach 1.20.
- **State:** GPU at 379 MHz, A78 at about 1.0 to 1.3 GHz, cooling wait timed out. The ratios compare neighbouring cells in the same state. The pre-registration has no heat rule for the probe, so the kill stands as written.
- **U2** passes in the wide shape (1.506) and misses in the tall one (1.145). The line asks for both.

## 5. Predictions

| # | predicted (80 % band) | measured | band | P | Brier |
|---|---|---|---|---|---|
| U | 1.10 (0.85 to 1.35) | 0.858 / 0.853 (G 64) | hit, at the lower edge | pass 0.20, kill 0.80 | 0.040, 0.040 |
| U2 | 1.00 (0.75 to 1.25) | 1.145 / 1.506 | hit / miss | pass 0.10, kill 0.90 | 0.010, 0.010 |
| S, K, L | | not measured | | | not scored |

## 6. Decisions

- **CPU column skipping is closed for good** (section 5 of the pre-registration), and so is this kernel at two positions. memo-34's test 3b is not opened.
- **The moving share, the KV lock and the lane line stay open.** The full quality gate is not run.
- **Kit r58 is not run again:** the same single overrun can ruin any later round.
- **Proposed, not started: repeat the decode part only, with a repaired kit** and its own dated pre-registration:
  1. One slow submission that still finished with correct rows is counted, and the GPU stays on. Only a real error or a repeated overrun switches it off.
  2. When the GPU is switched off, its copies are freed once its queue is idle.
  3. The kit stops the round when the GPU is off or a run falls below 1 tok/s, instead of draining the battery.
  4. No probe before the decode; the round starts only on a cool phone (battery temperature at most 30 °C) and waits instead of giving up.
  5. The lane without the band is one of the arms, so that the band's cost is seen.
- **Distance to 12:** unchanged. No new best number, and one road less.
