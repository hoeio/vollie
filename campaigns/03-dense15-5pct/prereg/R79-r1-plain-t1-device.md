# Pre-registration R79: R1 on the plain path (real decode) and T1 K1 `down` cell (kit r43)

This file is committed and pushed **before** the APK is uploaded, and it is not edited afterwards. Changes go into
`R79-amendment-1.md`. The tag `prereg-R79` is the owner's to create.

- **Date / author:** 2026-12-04, clyde (lead).
- **Why:** memo-15 §4 (E-T29, T1); host tests passed R1 alone (E-T30) and R3 alone (T3) inside the budget (`memo-15-work/tom-host-tests.md`,
  *host*). Owner approved (2026-12-04, "좋습니다").
- **Research method:** pre-2026-11-23. Bands from memo-15 (Bonnie / Ebony) and R73b.
- **Agent models:** lead `claude-opus-5-5`; bonnie `claude-fable-5-2`; ebony `claude-fable-5-2`; tom `claude-opus-5-5` (kit r43,
  `memo-15-work/tom-r43-build.md`); annie `claude-sonnet-5-5`.
- **Subjects / arms:** Yi, Llama-2, DeepSeek (frozen files). Decode arms: **stock** and **R1** (`VOLLIE_UD=1 VOLLIE_UD_MODE=up`, the
  up-first `gate` row skip at 30 %, choice A, no copy; a numerics change inside the budget on host: full set 1.0142 / 1.0167 / 1.0113).
  T1 is a kernel cell (K1 `down` keep 0.5 against ggml plain); no R3 decode arm exists (a load-time `down` copy is not built).

## 0. Build under test

| item | sha256 |
|---|---|
| `vollie-c3-decode-r43.apk` (16,752,246 B, 1.43.0+43, same package and certificate) | `44ff821c092ceb2f62c8e05edec4bc1f74f8256b9b06513339c83acdc533e7e7` |
| `BUILD-r43.txt` / `SHA256SUMS` | `19f788697b28c1a933ffe0e22812e7dda5149cf2e6df2b39da32c8094a1e1dbb` / `4ebadf3a15215f1d05e2060b68405b82808b1c9e2a31da73529990abf29e2a7a` |
| CPU module `libggml-cpu-android_armv8.2_2.so` (**changed**, 0015) | `cf5fbfd44e2fa553efa85cb95b3e34e595e021ff8a00e83349c21b21a1e0a43d` |
| `libllama.so` (changed: 0010, 0014, 0015, 0016) | `22402f6db0cd6e1c544ae8fe3f315432b0c91ba99ffae63315bfe1fb53d64bfc` |
| `patches/llama.cpp-c3/0015-r1-gate-skip.patch` / `0016-r43-t1-cell.patch` | `eb6fc4e8ca13fdac70401b5315cffcd2af339f18e29917866ed2ddca3e9807ea` / `faeb34d10d9e9b969f996d4396f7831f87f47a757b3c36703c6ec6b4438fdfdf` |
| `patches/app-c3/0013-kit-r43-r79.patch` | `a81f2c433ce9d72396e0683d0a1576c59ef669635ce8a6d26d2c1ded29999a39` |
| `tools/c3_decode_parse.py` (self-test r73 / r42 / r43 / t1 ok) | `18aa34d6841959763329151913ea9a27f92329d5cac25335c55790feac06a563` |

Identity (*host*, Llama-2, short): knobs unset = the kit series at `-b 512`, `-ub 32`, `-ub 1`, with and without `--no-repack`; R1 mode =
patch 0014's `up` mode at all three. The CPU module is not byte-reproducible against r42's (`46e0735d…`), so the stock arm here runs on a
new binary; **the comparison is stock vs R1 within this session**, and R73b's 6.24 / 4.67 / 4.75 is a reference only.

## 1. Device state and run list

Phone restarted, 60 min rest, screen off, charger out, power saving off. Then, in order:
1. **"Run c3 probe R79 T1"** (first, cool; 2 to 6 min): block `t1`, K1 `down` keep 0.5 on R77's 12 real masks vs ggml plain, on 4-7 twice
   and on cpu 4. Save the c3 probe JSON.
2. **"Run c3 decode R79"** (about 61 min): per model (Yi, Llama-2, DeepSeek): 2 warm-ups, then 12 runs in ABBA quads stock / R1 (three
   quads), R73b's rest, touch, chunked hold and touch pass, fixed 60 s rest; both arms profiled per token (`gate`, `up`, `down`, UD op,
   threshold search). Save the report JSON.

## 2. Predictions (*estimated*; P = lead's probability)

| # | quantity | band | P |
|---|---|---|---|
| R1a | E-T29: R1 `gate` time ÷ stock `gate` time (median over profiled tokens, per model), median over models | 0.80 (0.65 to 0.95) | 0.55 |
| R1b | R1 ÷ stock `decodeTokensPerSec`, median of the per-quad ratios, per model | 1.05 (0.98 to 1.10) on each | 0.45 |
| R1c | stock arm medians within ±10 % of R73b (6.24 / 4.67 / 4.75) | yes on all three | 0.7 |
| R1d | threshold search ≤ 3 ms per token (median, per model) | yes on all three | 0.6 |
| T1a | K1 ÷ plain `down` on 4-7, median over trips | 1.00 (0.70 to 1.35) | 0.55 |
| T1b | K1 ÷ plain on cpu 4 | 0.60 (0.45 to 0.80) | 0.6 |

## 3. Decision rules (scored as written)

- **E-T29 / R1:** R1 is **killed** if the median `gate` ratio (R1a) is above 0.85 on two or more models, or if R1b is below 1.00 on two or
  more models. R1 goes to the **choice-A build list** if R1a ≤ 0.85 on two or more models **and** R1b ≥ 1.02 on two or more models.
  Otherwise it is reported and parked.
- **T1 / R3 (A′):** K1 ÷ plain on 4-7 ≤ 0.85 → R3's kernel pays at four threads; the lead prices the A′ `down` copy build for the owner.
  ≥ 1.00 → **R3 dead** at four threads. Between → reported, parked. Off-core labels are reported per trip with the per-thread rate, not voided.
- Prices after the round are recomputed on the R79 stock arm (*estimated* from *device*).

### 3.1 Void

APK hash differs from §0: round void. A served file's end sha differs: that model void. Power saving on or charger in: those runs void.
A killed or errored run: void. A model with fewer than 2 complete quads: "not measured". A T1 trip with `stock_diff` > 0.10: that trip void.
Not voids: heat, caps, placement (reported).

## 4. Meaning

No goal claim. Even with R1 and R3 at their best prices, 12 tok/s on all three stays out of reach (memo-15: P under 0.001, judgement).

## 5. The run, for the owner

1. Create tag `prereg-R79` on this file's commit.
2. Download `r43/vollie-c3-decode-r43.apk` from `HoeioUser/vollie-kits`, check sha256
   `44ff821c092ceb2f62c8e05edec4bc1f74f8256b9b06513339c83acdc533e7e7`, install over r42 (models stay).
3. Restart the phone, then 60 min rest (screen off, charger out, power saving off).
4. Run **c3 probe R79 T1** first, save the c3 probe JSON; then run **c3 decode R79** (about 65 min in all); do not use the phone.
5. Send both JSONs.
