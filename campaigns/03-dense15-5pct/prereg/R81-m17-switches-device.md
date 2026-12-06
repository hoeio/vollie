# Pre-registration R81: the memo-17 switches (H1, K1, KV1) on top of no-sub (kit r45)

This file is committed and pushed **before** the APK is uploaded, and it is not edited afterwards. Changes go into
`R81-amendment-1.md`. The tag `prereg-R81` is the owner's to create.

- **Date / author:** 2026-12-06, clyde (lead).
- **Why:** memo-17 (joint round 17, non-FFN time); Tom's host tests (`memo-17-work/tom-host-tests.md`, *host*) passed H1, K1 and KV1,
  each bit-identical with `-fa on -ctk q8_0 -ctv q8_0`. Owner approved R81 (2026-12-06, "1").
- **Research method:** pre-2026-11-23. Bands from memo-17 (Bonnie, Ebony), Tom's host ratios and R80.
- **Agent models:** lead `claude-opus-5-5`; bonnie `claude-fable-5-2`; ebony `claude-fable-5-2`; tom `claude-opus-5-5` (patches
  0019 to 0022, app 0015, kit r45, `memo-17-work/tom-r45-build.md`); annie `claude-sonnet-5-5`.
- **Subjects / arms:** Yi, Llama-2, DeepSeek (frozen files). **base** = `VOLLIE_Q4_NOSUB=1` (adopted in R80); **m17** = base +
  `VOLLIE_Q6_H1` (0019, Q6_K head dot) + `VOLLIE_KV_LOCK` (0020, `mlock` of the used KV) + `VOLLIE_KV1` (0021, q8_0 flash-attention
  loop). All bit-identical (host); choice A, no copy.

## 0. Build under test

| item | sha256 |
|---|---|
| `vollie-c3-decode-r45.apk` (16,750,750 B, 1.45.0+45, same certificate `c49dde85…1716`) | `0bc6ef4310e33942443627f261350e258ebba737fdbbf80ff434a853b1b19dd8` |
| `BUILD-r45.txt` / `SHA256SUMS` | `2748891acce3fd85858362d8a893a944816f829207f8d811f2bd102aaf30dddf` / `172104c95906eb0b0a17910ce6d6318cce9e18bdf76ef94e035b030e50d538a1` |
| CPU module `libggml-cpu-android_armv8.2_2.so` (0017 to 0022) | `3955a35288abc2bbecbb8b5eecf3a290474a8b3f680fb331967e8b3823aa2b98` |
| `libllama.so` (adds 0020) / `libapp.so` | `ba83e3f85d5609d589a28e4b8511a79d8f4bcf04d871475176c73fef7b4009fa` / `6648153ea5ff287d1a5da5f220396cab3126db6c7c4d4f9438d182e0d2aa23cc` |
| `patches/llama.cpp-c3/0019-q6k-h1` / `0020-kv-lock` | `16b50476de643fb4c34f16f709b6af73eaec1026eb6f59bc019ba3767abadf62` / `d76e124d474d11f96dc908f7281ccb7670c8a27d27dcc47a51e5155016a98690` |
| `0021-fa-q8-kv1` / `0022-r45-prof-markers` | `750a546df83cdf068f927fe2e69ba4c0b2708c86725449f61608432be990303f` / `ebd7c5a4b9e55216177991dbb056ce9f58810ea2ba488c5f12bdd1f59fbf302f` |
| `patches/app-c3/0015-kit-r45-r81.patch` | `5fb1b9e4c234343b4b3227d3c139d2fee44943be536848ef3197c26c13abdd1e` |
| `tools/c3_decode_parse.py` (self-test r73 / r42 / r43 / t1 / r80 / r81 ok) | `b495e39cf51e9fa1a19c851ddb5cdf89d351ece8676eee5c3df0ad46d1d81f70` |

Identity (*host*): switches off and m17 both equal memo-17's off logs on every chunk, three subjects, `-b 512` / `-ub 32` / `-ub 1`
(18 of 18); 81 lock lines fails=0 rc=0 unlock_rc=0; unset switches print `h1=0 kv1=0` and no lock line. Not run on the NDK build: the
kit's token check (M5) covers it. **The comparison is base vs m17 within this session**; R80 is a reference only.

## 1. Device state and run list

Phone restarted, 60 min rest, screen off, charger out, power saving off. Then **"Run c3 decode R81"** (about 62 min, *estimated*): per
model (Yi, Llama-2, DeepSeek): 2 warm-ups, then 12 runs in ABBA quads base / m17 (three quads), R80's touch, hold, fixed 60 s rest; every
gated run profiled per token with the markers `q4ns`, `h1`, `kv1`, `fa`; one `c3-kvlock` line per m17 run.

## 2. Predictions (*estimated*; P = lead's probability)

Per-op ratios are read **at the 1,555 MHz A78 state** (`clk_1hz[5]`, per-token `mhz`), the state with the most tokens in R80.

| # | quantity | band | P |
|---|---|---|---|
| M1 | m17 ÷ base decode time, median of the per-quad ratios, per model | 0.95 (0.88 to 1.00) on each | 0.5 |
| M2 | m17 ÷ base `head` op time at 1,555, median over models | 0.80 (0.70 to 0.92) | 0.6 |
| M3 | m17 ÷ base flash-attention (`fa`) time at 1,555 | Yi 0.45 (0.30 to 0.65); Llama-2 and DeepSeek 0.80 (0.65 to 0.95) on each | 0.55 |
| M4 | token-1 excess (token-1 graph − median graph), m17 ÷ base, Llama-2 and DeepSeek | ≤ 0.5 on both | 0.4 |
| M5 | generated tokens of every m17 run equal base's on the same model | yes on all three | 0.95 |
| M6 | every m17 lock line reads fails=0 | yes on all three | 0.6 |

## 3. Decision rules (scored as written)

- **Set:** M1 ≤ 0.98 on two or more models **and** M5 holds → the switches go onto choice A's build list (on by default in a later build,
  after the owner's word). M1 ≥ 1.00 on two or more models → the set is closed. Otherwise reported and parked.
- **Per switch** (only if the set goes onto the list): a switch is left out if its own reading at 1,555 is ≥ 0.97 on two or more models
  (H1: `head` ratio; KV1: `fa` ratio; K1: token-1 excess ratio).
- **Bug:** M5 fails on any model → nothing is adopted; Tom finds the difference first.
- A model whose base and m17 fast-clock shares differ by more than 0.15 is flagged (parser); its M1 is scored as written and the per-clock
  readings are reported beside it.

### 3.1 Void

APK hash differs from §0: round void. A served file's end sha differs: that model void. Power saving on or charger in: those runs void.
A killed or errored run: void. A run whose markers do not match its arm: that run void. A model with fewer than 2 complete quads: "not
measured". Not voids: heat, caps, placement, a lock line with fails > 0 or missing (reported).

## 4. Meaning

No goal claim. At its centre the set gives about 6.4 / 5.4 / 5.6 tok/s (memo-17, *estimated*); 12 tok/s on all three stays out of reach
(P under 0.001, judgement).

## 5. The run, for the owner

1. Create tag `prereg-R81` on this file's commit.
2. Download `r45/vollie-c3-decode-r45.apk` from `HoeioUser/vollie-kits`, check sha256
   `0bc6ef4310e33942443627f261350e258ebba737fdbbf80ff434a853b1b19dd8`, install over r44 (models stay).
3. Restart the phone, then 60 min rest (screen off, charger out, power saving off).
4. Run **c3 decode R81** (about 62 min); do not use the phone.
5. Save the report and send the JSON (`vollie-research-r45-….json`).
