# Pre-registration R80: the no-sub plain Q4_0 dot as a real decode arm (kit r44)

This file is committed and pushed **before** the APK is uploaded, and it is not edited afterwards. Changes go into
`R80-amendment-1.md`. The tag `prereg-R80` is the owner's to create.

- **Date / author:** 2026-12-05, clyde (lead).
- **Why:** memo-16 (joint round 16): Bonnie and Ebony found the same lever, the no-sub (bias-form) plain Q4_0 dot. Tom's host tests
  (`memo-16-work/tom-host-tests.md`, *host*) passed E-T33 (bit-identical, three subjects, `-b 512` / `-ub 32` / `-ub 1`) and E-T34 (12 → 8
  vector ops per 32 weights in the shipped armv8.2_2 module; host decode on ÷ off 0.84 to 0.85 one thread, 0.89 to 0.90 four threads).
  Owner approved the kit and this round (2026-12-05, "1번으로 가죠").
- **Research method:** pre-2026-11-23. Bands from memo-16 (Bonnie, Ebony), Tom's host ratios and R79.
- **Agent models:** lead `claude-opus-5-5`; bonnie `claude-fable-5-2`; ebony `claude-fable-5-2`; tom `claude-opus-5-5` (patches 0017,
  0018, app 0014, kit r44, `memo-16-work/tom-r44-build.md`); annie `claude-sonnet-5-5`.
- **Subjects / arms:** Yi, Llama-2, DeepSeek (frozen files). Decode arms: **stock** (`VOLLIE_Q4_NOSUB` unset) and **nosub**
  (`VOLLIE_Q4_NOSUB=1`), choice A, no copy. Not a numerics change: bit-identical by construction and on host. R1 off; no probe block.

## 0. Build under test

| item | sha256 |
|---|---|
| `vollie-c3-decode-r44.apk` (16,749,310 B, 1.44.0+44, same package and certificate `c49dde85…1716`) | `dc70d73cb6266778d83a443a2b4cac0509bfb7bf2a7fcd8592277ac8168e2124` |
| `BUILD-r44.txt` / `SHA256SUMS` | `9add6aeb53efadf74ab69fc9196fe27676db99ee33050273fda43a3476def2b8` / `e24bef7f66806ecd6fa6229acbeef2587944a9c8861cd4f2811272ceb8f326bf` |
| CPU module `libggml-cpu-android_armv8.2_2.so` (**changed**: 0017, 0018) | `647fa90cc3641a83f30c33403d81df63d387924b21c78380453b68365953ed4b` |
| `libllama.so` (= r43's file) / `libapp.so` | `22402f6db0cd6e1c544ae8fe3f315432b0c91ba99ffae63315bfe1fb53d64bfc` / `2025922cbb27e1b0b8f70e115ea5e224eda0551bb9830e52b893170f0495eee2` |
| `patches/llama.cpp-c3/0017-q4-nosub.patch` / `0018-r44-prof-q4ns.patch` | `7bab72dad65e639149ff00850c5c5995cab1a1b1525752db2d5b217df51f46e9` / `6ab2ea6d3ef08d4c859209abec47e9cecdd62729d9ea8f9fdc9cb99715ac97fd` |
| `patches/app-c3/0014-kit-r44-r80.patch` | `4dda73b99ee602a240be52fc3b15f05fa01415b4505e41538acba9e25ee303ed` |
| `tools/c3_decode_parse.py` (self-test r73 / r42 / r43 / t1 / r80 ok) | `7400237678a84bc731fa51b4609d905d701c157bb2401731d9f34f90c3771ecf` |

Identity (*host*): in the r44 tree switch on = switch off on every chunk, three subjects, `-b 512` / `-ub 32` / `-ub 1`; switch off =
memo-16 E-T33 logs and r43's Llama-2 values; the phone module's stock dot is instruction-for-instruction r43's. Not run: identity on the
NDK build itself, so the kit's own token check (N4) is part of this round. The CPU module is a new binary; **the comparison is stock vs
nosub within this session**; R79's stock (5.27 / 4.43 / 4.61) and R73b's (6.24 / 4.67 / 4.75) are references only.

## 1. Device state and run list

Phone restarted, 60 min rest, screen off, charger out, power saving off. Then **"Run c3 decode R80"** (about 65 min, *estimated*;
R79's identical list took 65.1 min): per model (Yi, Llama-2, DeepSeek): 2 warm-ups, then 12 runs in ABBA quads stock / nosub (three
quads), R73b's touch, chunked hold and touch pass, fixed 60 s rest; every gated run profiled per token (`gate`, `up`, `down`), with the
`q4ns=` marker per run. Official prompt, 32 tokens, greedy, chat template, nCtx 512, cpus 4-7, `VOLLIE_POOL=1`, `VOLLIE_EXEC_MAP=1`.

## 2. Predictions (*estimated*; P = lead's probability)

| # | quantity | band | P |
|---|---|---|---|
| N1 | nosub ÷ stock decode time, median of the per-quad ratios, per model | 0.88 (0.78 to 0.95) on each | 0.45 |
| N2 | nosub ÷ stock `gate` op time (median over profiled tokens), median over models | 0.80 (0.68 to 0.92) | 0.55 |
| N3 | nosub ÷ stock TTFT, median over models | 0.80 (0.60 to 1.00) | 0.6 |
| N4 | generated tokens of every nosub run equal the stock arm's on the same model | yes on all three | 0.95 |
| N5 | stock arm medians within ±10 % of R79's stock (5.27 / 4.43 / 4.61) | yes on all three | 0.6 |

## 3. Decision rules (scored as written)

- **Adopt:** N1 ≤ 0.95 on two or more models **and** N4 holds on all three → the no-sub dot goes onto choice A's build list (on by default
  in a later build, after the owner's word).
- **Closed:** N1 above 0.95 on two or more models → the lever is closed (no gain worth a runtime change at four threads).
- **Bug:** N4 fails on any model → the lever is not adopted whatever N1 reads; Tom finds the difference on the NDK build first.
- Prices after the round are recomputed on the R80 stock arm (*estimated* from *device*).

### 3.1 Void

APK hash differs from §0: round void. A served file's end sha differs: that model void. Power saving on or charger in: those runs void.
A killed or errored run: void. A run whose `q4ns=` marker does not match its arm: that run void. A model with fewer than 2 complete quads:
"not measured". Not voids: heat, caps, placement (reported).

## 4. Meaning

No goal claim. At its best price the lever gives about 6.2 / 5.4 / 5.3 tok/s at the 1,555 cap (memo-16, *estimated*); 12 tok/s on all
three stays out of reach (P under 0.001, judgement).

## 5. The run, for the owner

1. Create tag `prereg-R80` on this file's commit.
2. Download `r44/vollie-c3-decode-r44.apk` from `HoeioUser/vollie-kits`, check sha256
   `dc70d73cb6266778d83a443a2b4cac0509bfb7bf2a7fcd8592277ac8168e2124`, install over r43 (models stay).
3. Restart the phone, then 60 min rest (screen off, charger out, power saving off).
4. Run **c3 decode R80** (about 65 min); do not use the phone.
5. Save the report and send the JSON (`vollie-research-r44-….json`).
