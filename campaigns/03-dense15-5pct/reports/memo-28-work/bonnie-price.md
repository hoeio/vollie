# memo-28 lane A (Bonnie): the best stack without the GPU strip kernel, at measured inputs

- **Date / author:** 2026-12-23, bonnie (`claude-fable-5-2`). Lead's brief of 2026-12-23 and its correction of the same day.
  Ebony has not read this. Not committed. No verdict here; the lead decides.
- **Labels:** *device* (quoted from R69 to R85), *host* (quoted), *estimated* (arithmetic). **Every tok/s and ms priced here is
  *estimated*.** Nothing ran on the phone; no model was loaded, nothing was built, no perplexity was run. Triples are
  Yi / Llama-2 / DeepSeek. No statement about upstream llama.cpp is made beyond what R84 measured on the phone, so no web search
  was made.
- **Work files:** `bonnie_price28.py`, output `bonnie-price28-out.txt` (about 100 s of one core at `nice`, tens of MB). It loads
  memo-25's `bonnie_z5_25.py` unchanged and asserts memo-25's 16.22 / 12.26 / 12.50, R84's 12.99 / 10.32 / 10.17 and R81's base arm.
- **The brief's "kg 1.67" (lead's correction):** nothing here uses 1.67 as a floor. kg enters only in the "for scale" Z5 row (3.162,
  *device*) and in the two hypothetical rows of section 3. In this memo's terms the dense row kernel on masked inputs (stack AS) *is*
  the kg 1 / keep point.

## 1. Answer

1. **No stack without the GPU strip kernel reaches 12 on Llama-2 or DeepSeek, with or without F.** Best without F:
   10.23 / 9.03 / 8.90 at 2,150 (9.83 / 8.74 / 8.48 at 1,555). Best with F: 12.53 / 10.67 / 10.43 at 2,150
   (11.93 / 10.27 / 9.85 at 1,555). Only Yi crosses 12, only with F, only at 2,150.
2. **The split by kind (whole tensors) is closed by price.** It is slower than the row split by 1.2 to 2 tok/s and slower than a
   plain dense lane (7.03 against 7.70 on Llama-2), because a whole-tensor share cannot balance the two engines.
3. **The column rule on the CPU alone buys nothing.** K1's measured body ties with dense b1s (122.5 / 143.5 / 135.4 ms against
   121.5 / 141.7 / 132.4) and costs 2 to 4 % of perplexity. CPU only, the best stack is exact: no-sub + b1s + H1 (+ KV1 on Yi).
4. **The GPU strip kernel as measured is not better than dense rows on the GPU.** Z5 at kg 3.162 is 12.99 / 10.32 / 10.17; the
   row split with dense GPU rows and F is 12.53 / 10.67 / 10.43, without B4 and without the strip kernel.
5. **Shippable today (CPU work only): 6.85 / 5.72 / 5.77 tok/s**, bit-identical, against R81's measured 5.92 / 5.13 / 5.12.

## 2. Inputs

| input | value | label | source |
|---|---|---|---|
| CPU-only terms at the 1,555 cap (Q4_0 body, head, attention, other, token 1) | memo-18's table | *device* | R81 base arm (no-sub) |
| b1s ÷ no-sub, cold mat-vec, c | 1.125 (pairs 1.091, 1.158); 1.130 on the other placement | *device* | R85 final; cores were two A78 + two A55, not cpus 4 to 7 |
| b1s ÷ no-sub, hot, one A78, h | 0.819 | *device* | R85 final |
| H1 head ratio; KV1 attention ratio on Yi | 0.731; 0.422 | *device* | R81 M2, M3 |
| K1 body, cpus 4 to 7 | 122.53 / 149.06 / 140.66 ms | *device* | R72 L4 (caps 1,555 to 1,785; k, v on the stock kernel) |
| K1 rate, touched bytes | 16.6 GB/s | *device* | R84 A2 16.61 (2,419 MHz, beside the GPU strip); R72 16.2 / 17.3 / 17.1 (1,555 to 1,785, alone) |
| GPU row kernel | 28.86 alone; 24.5 beside four CPU threads; bus sum 45.2 | *device* | R84; R76 x4s |
| joins | launch 34 µs warm, 206 µs cold; end-to-seen 111 µs; slack 50 µs; cold after 0.1 to 0.2 ms idle | *device* (slack: memo-19's judgement) | R76 x4sg, G2 |
| clock states and steps | 2,150 for 8 s then 1,785; 1,555; 1,420 with GPU 676 | *device* | R76 heat pass, R80, R81, R84 |
| start state with PD | no step below 2,150 in 8 of 8; token-1 excess 1.86 ms | *device*, a proxy load | R83 C |
| kept share of columns | 0.58 / 0.60 / 0.62 (k, v dense on Llama-2, DeepSeek) | *host* | P1, `tom-p1.md` |
| F: join 4.7 µs, one launch per token | memo-19's constants | *estimated*, never measured | hung in R83, R84, R85 |

Why c is used as measured: R85's cold no-sub ÷ stock is 1.169 and 1.181, i.e. 0.855 and 0.847 in time; R80's decode ops at 1,555
ran at 0.835 to 0.877 (*device*). The cold cell matched the decode ratio for no-sub, so it is the best proxy there is for b1s.

No gain is counted twice: b1s acts on dense Q4_0 rows only, K1 on strips only; no-sub is already in R81's base; H1 is the Q6_K
head; KV1 is attention.

Method: CPU-only rows are memo-18's terms. The lane rows AS and KD use a new event model of one layer (the engines read different
bytes, which the old model cannot express); it uses the old join formula, cold rule, engines, states and decode loop, and
reproduces the old dense lane to 0.04 tok/s (8.59 / 7.66 / 7.74 against 8.63 / 7.70 / 7.77). K1 enters as its measured rate, not as kc.

## 3. Stack table (tok/s, *estimated*)

CPU only, decode at the 1,555 cap after a CPU prefill, token-1 excess as measured:

| stack | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| R81 base, no-sub (*device*) | 5.92 | 5.13 | 5.12 |
| + H1 | 6.04 | 5.18 | 5.26 |
| + b1s at c 1.125 (1.091 to 1.158) | 6.67 (6.50 to 6.84) | 5.72 (5.57 to 5.86) | 5.77 (5.64 to 5.91) |
| **S1** = + KV1 on Yi | **6.85** | **5.72** | **5.77** |
| K1 column rule + b1s on k, v + H1 (+ KV1 on Yi) | 6.80 | 5.66 | 5.67 |

Twelve on S1 leaves the Q4_0 body 60.7 / 52.9 / 45.2 ms; reading its bytes once at 29.9 GB/s takes 104.1 / 121.8 / 114.2 ms. No c
reaches 12.

GPU row kernel + CPU, PD start (token-1 excess 0), head on the CPU with H1:

| stack | 2,150 | 1,555 held | 1,420, GPU 676 |
|---|---|---|---|
| L0 dense rows on both engines, measured joins | 8.63 / 7.70 / 7.77 | 8.20 / 7.35 / 7.33 | 7.84 / 7.03 / 7.00 |
| L0 + b1s on the CPU rows | 8.67 / 7.73 / 7.80 | 8.25 / 7.40 / 7.37 | 7.89 / 7.07 / 7.04 |
| KD by kind (whole tensors) + KS | 8.27 / 7.10 / 7.09 | 7.94 / 6.98 / 6.87 | 7.81 / 6.91 / 6.77 |
| AS row split: GPU dense, CPU strips | 9.48 / 8.40 / 8.34 | 9.04 / 8.05 / 7.89 | 8.88 / 7.87 / 7.72 |
| **AS + KS** | **10.23 / 9.03 / 8.90** | **9.83 / 8.74 / 8.48** | 9.66 / 8.60 / 8.31 |
| AS + KS + E6 scales on the CPU strips | 10.49 / 9.18 / 9.01 | 10.05 / 8.89 / 8.60 | 9.87 / 8.76 / 8.40 |
| L0 + F | 10.64 / 9.25 / 9.24 | 10.00 / 8.77 / 8.63 | 9.48 / 8.32 / 8.17 |
| KD + KS + F | 9.68 / 8.52 / 8.41 | 9.40 / 8.35 / 8.10 | 9.26 / 8.25 / 7.96 |
| **AS + KS + F** | **12.53 / 10.67 / 10.43** | **11.93 / 10.27 / 9.85** | 11.64 / 10.15 / 9.58 |
| AS + KS + F + E6 scales | 12.74 / 10.90 / 10.65 | 12.09 / 10.49 / 10.08 | 11.89 / 10.27 / 9.82 |
| for scale: Z5 at R84's kg 3.162 (F, B4) | 12.99 / 10.32 / 10.17 | | |

Hypothetical GPU column forms from lane B, **unbuilt**, on the same base (CPU strips at 16.6, KS, head CPU + H1):

| form | 2,150 | 1,555 held | 1,420, GPU 676 |
|---|---|---|---|
| S2, kg 1.5, reads kept bytes only, no F | 11.39 / 9.68 / 9.46 | 10.91 / 9.35 / 8.99 | 10.08 / 8.80 / 8.44 |
| S2, kg 1.5, + F | 14.37 / 11.77 / 11.32 | 13.62 / 11.29 / 10.65 | 12.22 / 10.41 / 9.76 |
| M, kg 1.4, masked rows, reads every byte, GPU bus share 24.5 (R76), no F | 10.23 / 9.03 / 8.90 | 9.83 / 8.74 / 8.48 | 9.66 / 8.60 / 8.31 |
| M, kg 1.4, + F | 12.53 / 10.67 / 10.43 | 11.93 / 10.27 / 9.85 | 11.64 / 10.15 / 9.58 |
| M, kg 1.4, GPU bus share 28.6 (not measured), no F | 10.72 / 9.49 / 9.34 | 10.28 / 9.17 / 8.91 | 9.66 / 8.60 / 8.31 |
| M, kg 1.4, GPU bus share 28.6, + F | 13.35 / 11.45 / 11.10 | 12.66 / 11.00 / 10.48 | 11.64 / 10.15 / 9.58 |

- **M at the measured bus share equals AS exactly.** Beside the CPU the row kernel is held at 24.5 GB/s by the bus, and M still
  reads every byte, so cheaper arithmetic changes nothing. M pays only if the GPU's share rises when the CPU reads strips (test 2).
- **S2 at kg 1.5 with F stays under 12 on Llama-2 and DeepSeek here** (11.77 / 11.32). The lead's kg lines 1.63 and 1.89 come from
  Z5, which also has B4 (closed in R84 C), E6 strip scales on the GPU (k6 killed) and K1 at kc 1.6 instead of the measured rate.
- b1s adds 0.03 to 0.05 tok/s on a lane: beside the GPU the CPU rows are bound by the bus, not by arithmetic.
- KS is worth 0.6 to 0.75 tok/s on AS: it keeps `o` warm (0.17 ms per layer) and hides part of attention.
- Measured joins cost 17 to 18 ms per token on AS + KS (128 joins); that is all of F's 1.5 to 2.3 tok/s.
- Sensitivities of AS + KS at 2,150: K1 rate following the clock 9.77 / 8.61 / 8.55 (8.48 / 7.51 / 7.38 at 1,555); no PD
  9.87 / 8.51 / 8.37; every launch cold 8.78 / 7.77 / 7.73; memo-20's B7 join (never measured) 11.38 / 9.82 / 9.67; the head on the
  lane where `q6k2` ran changes under 0.2.
- A lane runtime does not exist (probes only). Every row of the lane tables needs GPU work in the decode graph.

## 4. Lines for 12: one input moved, the others as measured

| input (now) | AS + KS, 2,150 | AS + KS, 1,555 | AS + KS + F, 2,150 | AS + KS + F, 1,555 |
|---|---|---|---|---|
| K1 rate, GB/s (16.6) | 30.0 / 46.6 / 51.0 | 32.5 / 51.4 / 60.8 | met / 37.0 / 40.0 | 17.4 / 40.0 / 45.8 |
| GPU row rate beside the CPU (24.5) | 40.9 / 54.6 / 60.7 | 47.3 / 61.5 / 73.9 | met / 31.9 / 34.0 | 25.6 / 34.6 / 39.7 |
| both engines × (1.0) | 1.37 / 1.85 / 2.01 | 1.57 / 2.03 / 2.38 | met / 1.16 / 1.26 | 1.01 / 1.24 / 1.46 |
| kept share (0.58 / 0.60 / 0.62) | 0.34 / 0.19 / 0.16 | 0.29 / 0.15 / 0.10 | met / 0.40 / 0.36 | 0.55 / 0.35 / 0.28 |
| join overhead × (1.0) | 0.28 / none / none | 0.09 / none / none | met / none / none | 0.78 / none / none |

Reading: a K1 rate above 29.9 GB/s is above the CPU's read rate, and a GPU row rate above 28.86 is above the row kernel alone;
both are out of reach. So on Llama-2 and DeepSeek **no single input reaches 12, even with F**; the nearest is both engines 16 % and
26 % faster together. Yi without F needs joins at 0.28 of the measured cost (about 58 µs per join).

What 10 % is worth at 2,150 (tok/s; no F | with F): K1 rate +0.39 / +0.24 / +0.27 | +0.44 / +0.41 / +0.27; GPU row rate
+0.32 / +0.27 / +0.26 | +0.43 / +0.42 / +0.46; kept share +0.34 / +0.22 / +0.24 | +0.44 / +0.36 / +0.25; joins
+0.22 / +0.15 / +0.13 | +0.04 / +0.03 / +0.02; head +0.07 / +0.03 / +0.09. CPU only: c +10 % gives +0.58 / +0.47 / +0.45.

**The number that moves each subject most:** the join cost on all three (taking it to F's value is +2.3 / +1.6 / +1.5); after
that the K1 rate on Yi and the GPU row rate on Llama-2 and DeepSeek. CPU only: c.

## 5. Best below-goal result we could ship

From pieces that exist or need only CPU work: **S1 = no-sub + b1s + H1, plus KV1 on Yi. 6.85 / 5.72 / 5.77 tok/s, bands
6.5 to 7.1 / 5.5 to 5.9 / 5.55 to 5.95**, at the 1,555 cap, output bit-identical to stock (no perplexity budget used). The band is
c's two pairs plus 0.1 for run spread. It is 48 to 57 % of the goal. The column rule adds nothing on this path.

## 6. Least certain inputs

1. **K1's rate beside the GPU row kernel.** 16.6 GB/s was measured beside a strip kernel drawing 8.6 GB/s, and alone. Beside a row
   kernel drawing 24.5 it is unmeasured, and so is the GPU's share there (24.5 to 28.6). Below 11.7 GB/s AS is no better than dense rows.
2. **KS and the join count in a real graph.** `o` warm rests on a 0.15 ms idle threshold read from one sweep (R76); joins were
   measured in a probe, never in a decode.
3. **c on cpus 4 to 7 at the 1,555 cap.** Both runs had A55 cores in the set; the old coupling model gives only 1.045.

## 7. Test list (ranked) and try list

| # | test | where | pass | kill |
|---|---|---|---|---|
| 1 | b1s decode arm against no-sub (ABBA, R81 protocol) | device, own pre-registration | decode time ratio ≤ 0.93 on each (predicted 0.907 / 0.906 / 0.913) | > 0.97 on two subjects |
| 2 | A2 with the row kernel: GPU rows beside four threads of K1, keep 0.6 | device, kit r50's cell with the row kernel | K1 ≥ 16 and GPU ≥ 24 GB/s (GPU ≥ 28 opens M) | K1 < 11.7 GB/s (AS falls to L0) |
| 3 | strip copy for a row subset equals masked stock rows | host, P1's path | 0 differing chunks at `-ub 1` | any difference |
| 4 | KS order: GPU idle before `o` after attention hides in the CPU's wait | host count, then one device cell | idle ≤ 0.15 ms on Llama-2 and DeepSeek | idle > 0.2 ms (KS loses 0.6 tok/s) |

Try list: none for the split by kind (closed by price); none for K1 on the CPU alone (ties with b1s at a quality cost); E6 scales
on the CPU strips only if test 2 shows K1 bound by the bus (+0.1 to +0.26).
