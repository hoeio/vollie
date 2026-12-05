# Memo 16: arithmetic per weight and the clock cap (joint round 16)

- **Date / author:** 2026-12-05, clyde (lead), merging `memo-16-work/bonnie-compute.md` (bonnie, `claude-fable-5-2`) and
  `memo-16-work/ebony-compute.md` (ebony, `claude-fable-5-2`). Nothing was measured on the phone this round; Ebony's kernel times are
  *host* (M4, one thread). Ebony finished before Bonnie's memo existed, so there is no cross-review this round.
- **Question (owner, 2026-12-05, option 2):** at the 1,555 MHz A78 cap the decode is compute-bound; what cuts arithmetic per weight on
  choice A's plain Q4_0 path, and what avoids or raises the cap from the runtime?
- **Base:** choice A stock, R73b 6.24 / 4.67 / 4.75 tok/s (*device*); UD line closed (R79).

## 1. Answer

- **Both researchers found the same lever independently: a "no-sub" (bias-form) plain Q4_0 dot.** ggml subtracts 8 from every nibble;
  starting the accumulator at −8 × Σy (one sum per activation block, computed once per mat-vec) gives the same integers, so it is
  bit-identical by construction. Choice A, no copy, a few KB of scratch.
  - Ebony (*host*): every output row identical; time ÷ stock 0.87 one row at a time, 0.74 four rows at a time.
  - Bonnie (*estimated*, NDK asm count): stock 12 vector-pipe ops per 32 weights, K 8; compute factor 0.72 (0.62 to 0.85).
  - Price at the 1,555 cap (*estimated*): Bonnie −23.6 / −27.5 / −27.0 ms per token (about 6.2 / 5.4 / 5.3 tok/s from a capped base);
    Ebony −16 to −27 ms. Uncapped only −7 to −8 ms (bus-bound above about 1,830 MHz).
  - Risk (Ebony): R79's 70 % of `gate` rows cost 94 % of the time, which a purely arithmetic-bound loop would not do. Ebony's P
    (at least −8 ms on all three on the phone) 0.45.
- **The cap:** no runtime call raises it (Bonnie: read-only API; Ebony: general Android knowledge, not checked on this phone). The cap is
  made by the prefill (78 to 83 % of the run's load, Bonnie *device* from R78 / R73b / R79). Levers that bring less heat into the decode
  (a faster in-place prefill, Bonnie C2; a cool prefill on fewer cores, Ebony C) change what a 32-token metric measures and need the
  owner's view first.
- **Ceiling:** a compute cut and a higher clock are substitutes; every compute lever at the cap ends near 6.2 to 6.5 / 5.4 to 5.6 /
  5.3 to 5.5 tok/s. Zero arithmetic: 7.5 / 6.6 / 6.4 capped, 8.3 / 7.3 / 7.2 uncapped (*estimated*). Best reachable about
  6.9 / 6.0 / 6.0 (Bonnie). **P(12 tok/s on all three) under 0.001** (both, judgement).
- Closed as priced: fused gate/up (under −1 ms), multi-row kernels for vector-op count, i8mm (absent on the A78), GPU/DSP (out of scope),
  upstream / LUT work (nothing to adopt, Ebony §4).

## 2. Test list for Tom (host; decides whether a kit is built)

| # | test | kill |
|---|---|---|
| E-T33 (= Bonnie H1) | no-sub dot behind an env switch on the plain Q4_0 path (`--no-repack`), one row; per-chunk PPL vs the freeze build at `-ub 1`, `-ub 32`, `-b 512`, three subjects; greedy tokens on the official prompts | any chunk differs → closed |
| E-T34 (= H2, H4) | vector ops per 32 weights of `vec_dot_q4_0_q8_0` in the kit's own Android build, stock and no-sub (`llvm-objdump`; `llvm-mca -mcpu=cortex-a78` if available); host decode ratio one and four threads, switch on/off, three subjects | stock ≤ 10 ops or no-sub ≥ 9, or host one-thread decode ratio above 0.95 → re-price / closed |
| E-T35 | why 70 % of rows cost 94 % (R79): plain loop over all rows, a contiguous 70 %, and R77's real 70 % row list, cold, one and four threads | scattered ≈ contiguous per row on host → phone-side cause, the no-sub P falls to about 0.25 |

## 3. Try list (device; one kit, one pre-registration, only after §2 passes)

- D1 (= E-T36): no-sub vs stock as decode arms, R79's ABBA design inside ggml's pool, with the per-op profile. Kill: decode ratio above
  0.95 on two subjects.
- E-T37 / D3 / D4: thread sets at the cap (4-7, 4-6, 4-7 + A55s) with no-sub on; chunks per thread in `gate`. Reported in the same kit.
- C2 (batched in-place prefill) and a cool prefill: owner decision first (they change the heat the decode starts from).

## 4. Next questions (ranked; input to the lead, not a queue)

1. Does the no-sub count hold in the kit's build and move a real host decode (E-T33, E-T34)?
2. Is R79's row puzzle phone-side (E-T35)?
3. Owner: is a faster or cooler prefill an admissible way to start the decode at a higher clock?
