# R87 result (kit r54; scored against prereg/R87-lane-residency-joins-skipping.md, tag `prereg-R87` at `59dcbe1`)

Source: `device/vollie-c3probe-r54-2026-12-25T124053.json` (sha256 `c856fe46152779da50110a79ddc713f759852016272a9f95a020a07bda21803f`; the owner sent three identical copies).
Run 2026-12-25 12:40:53 to 13:07:51, all six blocks finished, no error, hang or cap trip. Power saving off, charger out, deep-sleeping list on, battery 60 to 25 %.
The r16 gate timed out (180 s) before every block except the first; thermal status 4 at the end. Parser `tools/c3_probe_parse.py`, output beside the JSON.
Measured numbers are *device*; tok/s are *estimated*. The report cannot show the APK's hash. Triples are Yi / Llama-2 / DeepSeek.

## 1. Verdicts

| line | verdict | numbers | lines (pass / kill) |
|---|---|---|---|
| **D1** residency | **PASS** on all three | copies complete (1,737 / 1,902 / 1,991 MB); CPU ranges resident 1.0000 throughout; major faults in 30 s 41 / 16 / 142; kgsl memory unreadable | ≥ 0.99, ≤ 200 faults / < 0.95 |
| **D2** joins in one submission | **KILL** as written | misses 100 / 100 / 100 / 73.5 % at pads 0 / 30 / 60 / 100 us; no wrong output | mean ≤ 100 us and misses ≤ 5 % / misses > 20 % at 100 us |
| **D3** dense CPU rows beside the GPU | **between / pass / pass** | 19.94 / 21.51 / 20.89 GB/s | ≥ 20.0 / < 17.0 |
| **D4** K1g | **KILL**, both shapes | best K1g ÷ K1 beside the GPU 0.545 tall, 0.584 wide; alone 0.536, 0.501; identity 60 of 60, control caught 30 of 30 | ≥ 1.30 / < 1.08 |
| **Z** zigzag GPU column kernel | **KILL** | kg of the better variant 1.56 tall (zz1), 1.39 wide (zz4) | ≤ 1.15 both / > 1.40 either |
| **id** (no line) | equals **mode 2** (separate rounding) on every configuration without subnormal scales | 8 of 12 per subject and build; section 3 | |

By section 4 of the pre-registration: D1 allows stage 2 of the lane; Z closes GPU column skipping on this phone, S2's form included; D2 and D4 are both killed.

## 2. What the numbers support, and what they do not

- **D1 is necessary, not sufficient.** No KV cache, app model or long decode was in the cell. MemAvailable stayed near 2.4 to 2.5 GB. The GPU's served pages stayed cold (0.0005 to 0.0008 resident).
- **D2: the gap inside a submission was not measured.** All 159 joins that were tried inside a submission missed, even at the 100 us pad, so no hit gap exists.
  In R86 J, where every join had its own flush, the same pad missed 3.3 %. One reading fits both: the host sees a kernel's end only when its whole submission retires, so it wrote the next input too late.
  That is an **inference**. It would mean the probe's signal (an OpenCL event) fails, not that the GPU is slow between queued kernels. The verdict stays a kill for this method.
  A different method, a done flag written by the GPU into shared memory and polled by the host, is a new question that needs its own lines.
- **Launched joins:** mean 230 us (p50 188, p90 349) in the first cell at 840 MHz GPU; 440 us (p50 346, p90 813) in the last at 540 MHz. The pricing used about 200 us.
- **D4:** interleaving tiles so that skipped columns leave no holes made the kernel about half as fast, alone and beside the GPU. So prefetch into the holes is not K1's main cost, or the new layout adds a larger one. The cause is not known.
- **Z, clock condition:** GPU clocks changed between passes (840, 778, 676 MHz), so pairs more than 5 % apart are not used. The values above divide by row cells at the same clock.
  Per cell: tall zz1 1.55 to 1.57, zz4 1.58 to 1.59, S2 1.43 to 1.46; wide zz1 1.65 to 1.67, zz4 1.36 to 1.41, S2 1.78 to 1.81. The parser's unmatched means were 1.592 and 1.333; the verdict is the same.
- **One cell not used:** Llama-2's first `Cn` cell (2.63 GB/s, 2,387 major faults, pages still being read in). No line depends on it.

## 3. Bit identity on the Adreno

- Both builds (upstream's options, and contraction off) match emulation mode 2 with 0 mismatches on file-like scales (normal, tiny and large inputs) and on ±0 / ±8,188.
- `none` appears in 4 of 12 cells, only where scales can be subnormal half-floats: `subnormal_normal` (512 of 512 rows) and `finite8188_normal`. Likely cause: the GPU flushes subnormal scales (inferred).
- **Checked on the served files (*host*, every Q4_0 block):** subnormal scales exist only in `token_embd.weight` (Yi 1,152 blocks, Llama-2 14,208, DeepSeek 0). That tensor is a table lookup, not a GPU product.
  So the 0037 fallback (mode 2) is the right arithmetic for every tensor the lane splits. The lane must refuse a tensor with subnormal scales.

## 4. Predictions

| # | predicted, 80 % band | measured | band | P(pass) / P(kill) | outcome | Brier pass / kill |
|---|---|---|---|---|---|---|
| D1 | Llama-2 and DeepSeek resident | both | | 0.50 / 0.25 | pass | 0.250 / 0.063 |
| D2 | 110 us (45 to 230) | no hit inside a submission | not measured | 0.25 / 0.40 | kill | 0.063 / 0.360 |
| D3 | 18.4 (16.5 to 20.7) | 19.94 / 21.51 / 20.89 | hit / **miss** / **miss** | 0.20 / 0.20 | between / pass / pass | 0.440 / 0.040 (mean of three) |
| D4 | 1.22 (0.95 to 1.55) | 0.545, 0.584 | **miss** | 0.25 / 0.35 | kill | 0.063 / 0.423 |
| Z | worse shape 1.45 (1.10 to 2.10) | 1.56 | hit | 0.10 / 0.55 | kill | 0.010 / 0.203 |
| id | fma, P 0.60 | separate rounding | **miss** | | | 0.360 |

## 5. What it does to the price (*estimated*)

**Heat.** Within a block the GPU row kernel alone fell from 25.7 / 26.9 / 25.0 to 13.8 / 16.0 / 14.3 GB/s. Both engines together, against 45.2 GB/s in memo-31 and memo-32:

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| `Pb` cells, GPU + CPU | 37.2 | 42.1 | 38.0 |
| 30 s `res` cell | 32.4 | 37.5 | 33.4 |

**Lane (b), stage 2.** Arithmetic: body bytes ÷ the rate above + joins × 230 us + memo-32's other terms, times memo-32's own median-to-centre ratio. Perfect balance between engines is assumed.

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| memo-32's median | 7.73 | 6.80 | 6.88 |
| at the `Pb` rates | 7.2 | 6.8 | 6.4 |
| at the `res` rates | 6.5 | 6.3 | 5.9 |
| today on the CPU (*device*, R86) | 7.55 | 6.44 | 6.53 |

So stage 2 alone is not expected to beat today's CPU path on all three, and in heat it may lose. This is simpler than Bonnie's model and compares a hot probe with a gated decode; it is a warning, not a verdict.

**What is left for 12.** Column skipping gave its bytes back in none of the forms tried (CPU: k1zm, K1g; GPU: S2, M, zz1, zz4). Without draft-type methods the one priced byte lever left is C8, a 3-bit in-memory copy (bytes × 0.778, perplexity unmeasured).
Upper bounds with **joins at zero cost**, 3-bit kernels at full speed and perfect balance:

| bus rate | Q4_0 body | C8 body and head |
|---|---|---|
| 45.2 GB/s | 11.5 / 10.1 / 9.9 | 14.2 / 12.5 / 12.2 |
| R87 `Pb` | 9.8 / 9.5 / 8.6 | 12.2 / 11.8 / 10.7 |
| R87 `res` | 8.7 / 8.7 / 7.8 | 10.9 / 10.7 / 9.7 |

- **C8 is necessary on this road:** without it, not even free joins reach 12.
- **C8 with free joins reaches 12 on all three only near the full bus**, where DeepSeek allows about 9 us per join. At R87's rates it does not.
- memo-32's best stack without draft-type methods or a GPU attention kernel (8.9 / 7.5 / 7.9) used the rule on the GPU's rows. Z removes that lever, so that figure no longer stands. The successor is C8 + FF, 8.85 / 7.67 / 7.73 before R87's lower rates.

**No known combination reaches 12 on all three. The goal is the owner's and is unchanged.**

## 6. Next, in the lead's order

1. **E32-1 (H3), C8's perplexity on the host.** Lines already written: pass ≤ 1.025, kill > 1.040. It decides whether the last byte lever exists. About half a day of code and a day of laptop time (memo-32's estimate).
2. **Done-flag join cell**, new lines first, in the next kit: is the gap inside a submission small once the host can see it?
3. **Stage 2 of the lane** is allowed by D1. The lead suggests building it after 1 and 2, because alone it is priced at about today's speed; the owner decides.

*Added 2026-12-25 (lead): item 1 is done. C8 is **killed** on Yi, 1.432 / 1.433 × stock at `-b 512` / `-ub 1` (*host*, 40 chunks; [memo-32-work/lead-c8-screen.md](memo-32-work/lead-c8-screen.md)). The C8 columns and "C8 + FF" in section 5 no longer stand.
What remains is the Q4_0 column: with free joins and the full bus 11.5 / 10.1 / 9.9 tok/s (*estimated*). The nearest priced stack without draft-type methods is lane (b) + FF, and it is not near 12.*

*Correction 2026-12-25 (Bonnie, memo-33):* the `res` row of the lane table in section 5 (6.5 / 6.3 / 5.9) prices a hot state with the cool 230 us join. With the 440 us measured in the last, hot cell and hot serial terms it is **5.3 / 5.2 / 4.9**.
The upper-bound table carries no median factor; like for like its first cell row, Q4_0 at 45.2 GB/s, is 10.9 / 9.4 / 9.2. All *estimated*; the verdicts do not change.
