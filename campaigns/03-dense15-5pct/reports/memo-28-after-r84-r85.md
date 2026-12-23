# memo-28: where campaign 3 stands after R84 and R85

**Date:** 2026-12-23. **Joint memo by the lead** (`claude-opus-5-6`) from four desk lanes (Bonnie and Ebony, two instances each, `claude-fable-5-2`). Work files: `memo-28-work/`. Nothing was built, no model was loaded, nothing ran on the
phone. Every tok/s below is *estimated*; triples are Yi / Llama-2 / DeepSeek. Probabilities are judgement.

## 1. Answer

1. **From measured parts, no stack reaches 12 on all three.** CPU only, about 5.6 to 6.9 tok/s. With the GPU (lane runtime unbuilt): 10.23 / 9.03 / 8.90 at 2,150 MHz, 9.83 / 8.74 / 8.48 at 1,555.
2. **On paper 12 on all three needs three unbuilt parts to succeed together,** and then only in the cool 2,150 state (section 3). The lead puts P(12 on all three) at about 0.01, as lane D does.
3. **10 on all three is a different question.** The same parts at middling values give 10 to 12, so cheap host checks of them are worth doing whatever the owner decides about the goal.

## 2. What each lane found

- **A, prices** (`bonnie-price.md`). Best lane without a GPU column kernel is AS + KS: rows of every tensor split, dense rows on the GPU, column strips on the CPU, attention in the CPU's wait. Splitting by whole tensors is slower than
  even the dense lane. The column rule on the CPU alone ties with dense b1s and costs perplexity, so **P1's rule is only worth having on a lane**. Exact CPU-only stack S1 (no-sub, b1s, H1, KV1 on Yi): 6.85 / 5.72 / 5.77.
- **B, GPU forms** (`ebony-gpu-strip.md`). R84's strip kernel loses on its load path (*inferred*). S2 (image weights, broadcast) kg 1.5, band 1.1 to 2.2; M (masked row kernel) kg 1.4. Corrected: equal bytes per second is kg 1.074, not 1.67.
- **C, pins and joins** (`bonnie-placement-joins.md`). Core control isolates one A78 at rest and refuses its pin (*device*). Decode recovers at the next graph; probes that pin once do not. A fix is worth 1 to 4 % in decode. "Padded chain" joins
  34 to 68 µs without a persistent kernel. No device round for patch 0034 alone.
- **D, scouting** (`ebony-scout.md`). No published route past the read rate on this class of phone. New item k1zm: SDOT K1 with b1s's float step, bit-identical, 20.8 to 28.5 GB/s of touched bytes against K1's 16.6 (*device*).

## 3. The new parts together (lead, `lead_combo28.py`, on lane A's model unchanged)

| GPU part | K1 rate, GB/s | joins | 2,150 | 1,555 |
|---|---|---|---|---|
| dense rows | 16.6 (measured) | measured | 10.23 / 9.03 / 8.90 | 9.83 / 8.74 / 8.48 |
| dense rows | 20.8 | chain 68 µs | 12.36 / 10.60 / 10.34 | 11.75 / 10.21 / 9.78 |
| S2 kg 1.5 | 20.8 | measured | 11.97 / 10.15 / 9.89 | 11.42 / 9.78 / 9.37 |
| S2 kg 1.5 | 20.8 | chain 68 µs | 13.87 / 11.50 / 11.10 | 13.14 / 11.04 / 10.46 |
| S2 kg 1.5 | 25.0 | F, bus share rebalanced | 15.84 / 12.68 / **12.16** | 14.86 / 12.15 / 11.34 |
| S2 kg 1.1 | 20.8 | chain 34 µs | 15.60 / 12.60 / **12.06** | 14.68 / 12.05 / 11.31 |

- DeepSeek binds. It passes 12 only in the last two rows, and in no row at 1,555.
- The chain rows use lane C's flat per-join costs; the model does not know its miss rate. PD start is assumed (token-1 excess 0, R83's proxy), and no lane runtime exists in decode.

## 4. Disagreements and weak points

- **b1s in decode.** A uses c = 1.125 on every Q4_0 op; D would carry a 0.92 time ratio. At A's low pair (c 1.091, without KV1) the CPU stack is 6.50 / 5.57 / 5.64. No c on cpus 4 to 7 has been measured. Only a decode arm settles it.
- **S1 contains H1 and KV1**, which rode in R81's m17 set. That set was not adopted: decode time was worse on Llama-2 and DeepSeek (1.130, 1.155), blamed on stalls. S1 is a price, not a result.
- **B's P(kg ≤ 1.63) 0.6 is not a P(12).** The 1.63 line belongs to Z5, whose head kernel (B4), GPU E6 and CPU cost are dead or not met.
- R84's band for the strip kernel missed badly; S2's band comes from the same kind of reasoning.

## 5. Tests

| # | what | where | pass | kill |
|---|---|---|---|---|
| T43 | k1zm kernel | host | 0 `memcmp` mismatches and A78 count ≤ 0.15 cycles per weight | any mismatch unfixed, or > 0.165 |
| T44 | S2 and M in T32's harness | host | 0 differing elements in 12 of 12 each; S2 ≤ 1.25 per-lane loads per 8 kept weights | S2 > 2 loads (M goes on alone) |
| T45 | probe holds, verifies, voids on a refused pin | host | knob unset: lines equal r51's | any line differs |
| T46 | b1s against no-sub in decode, three subjects | device, own pre-registration, owner's word | time ratio ≤ 0.93 on each | > 0.97 on two |
| T47 | GPU block: row, `r83m`, S2, M, load-only and arithmetic-only cells, row kernel beside K1 | device, only after T44 | best kg ≤ 1.30 | best kg > 1.67: GPU column sparsity closed |

T43 and T44 start now (host, light). T45 goes with the next kit. T46 and T47 could share one kit; neither is pre-registered. Not pursued: split by kind, CPU-only column rule, 0034 alone, dense-prefix gate (small, needs an owner reading).

## 6. For the owner

1. **Goal:** keep 12 on all three as a research target at P about 0.01; or lower it (8 on each looks realistic with a lane, 10 needs the new parts); or close with a below-goal result per model.
2. **Next device kit:** b1s in real decode (T46), with the GPU block (T47) added if T44 passes.
