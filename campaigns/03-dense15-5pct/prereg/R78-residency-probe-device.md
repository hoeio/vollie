# Pre-registration R78: residency probe under choice A (kit r41; unscored for speed)

This file is committed and pushed **before** the APK is uploaded, and it is not edited afterwards. Changes go into
`R78-amendment-1.md`. The tag `prereg-R78` is the owner's to create.

- **Date / author:** 2026-12-02, clyde (lead).
- **Why:** R73 runs 1 and 2 were void (gate) and showed residency loss (`R73-result.md` §4, §6). Owner chose residency first
  (2026-12-01) and approved memo-14's plan (2026-12-02, "좋습니다"): kit r41 and this probe, then R73 amendment 2.
- **Research method:** pre-2026-11-23. Bands from `reports/memo-14-residency.md` and its work files.
- **Agent models:** lead `claude-opus-5-5`; bonnie `claude-fable-5-2` and ebony `claude-fable-5-2` (memo-14 work); tom `claude-opus-5-5`
  (kit r41, `memo-14-work/tom-r41-build.md`); annie `claude-sonnet-5-5`.
- **Subjects / arm:** Yi, Llama-2, DeepSeek (frozen files, sha as R73 §0); choice A, same env as R73. No speed claim; no lever is adopted
  for a claim here. Results decide which residency knobs and which gate go into R73 amendment 2.

## 0. Build under test

| item | sha256 |
|---|---|
| `vollie-c3-residency-r41.apk` (16,728,942 B, 1.41.0+41, certificate `c49dde85…1716`) | `b71e58a39489b70179e88d047ef253003e555f6e3cab29ac2f165a57ff1cfa5d` |
| `BUILD-r41.txt` | `1bb66256d6f859169d397cdcacb1acaab6b3067fed2439921d01febf29107576` |
| `SHA256SUMS` | `d91364df5ab5f6ededccaaaaac408e4679a14c892f9369223fa2486451e5c743` |
| `patches/app-c3/0011-kit-r41-residency.patch` (on 0010) | `cd59a34629f8691cbcc56c7552b8445924d09a772f8cc1d8e55e46e1e7a870a9` |
| `tools/c3_residency_parse.py` (self-test passes) | `f581dea10fd37ba7f914235a3c2e6cbcac42627fe2221b71d83c6b95c83b7d5b` |

All 14 native libraries byte-identical to r40 / r39 (`libllama` `db62e5cf…`, CPU module `46e0735d…`): no numerics change.

## 1. Device state and run list

As R73 §1 (power saving off, charger out, deep-sleeping label recorded, screen off, no other use), plus: **phone restarted, then at least
60 min rest** before the start. Run list per model (Yi, Llama-2, DeepSeek), as `tom-r41-build.md`: 30 s idle baseline (once); load;
1 warm-up; Yi only: B4 mlock probe (64 MiB, 90 s); B2 two quads touch off/on (ABBA, BAAB), 60 s rests, the touch-off waits rotating B3
arms (hold / chunk ≤ 128 KB / touch pass); a profiled run after a 60 s rest and one with no wait; one run each after 15 s and 30 s rests.
About 68 min (58 to 80, *estimated*). Nothing gates or voids on heat; both gates are computed (B5).

## 2. Predictions (*estimated*; P = lead's probability)

| # | quantity (parser `c3_residency_parse.py`) | band | P |
|---|---|---|---|
| P1 | B2 touch on: median `wait_lost_mb` ≤ 300 MB, Yi | yes | 0.6 |
| P2 | same, Llama-2 | yes | 0.35 |
| P3 | same, DeepSeek | yes | 0.35 |
| P4 | B3: median `mb_per_s` of the chunk arm ≥ 2 × the hold arm (pooled over models) | yes | 0.6 |
| P5 | B4: `mlock` of 64 MiB succeeds (RLIMIT_MEMLOCK read 64 MiB in R73) and the slice's `mincore` share after 90 s ≥ 0.99 | yes | 0.6 |
| P6 | B5: Bonnie's gate valid in ≥ 8 of the 60 s rests per model | yes on all three | 0.75 |
| P7 | B5: Ebony's class "ok" (truncated to 60 s) in ≥ 50 % of rests per model | yes on all three | 0.3 |
| P8 | B1: in touch-off waits the model's resident share falls as a slope (no single 5 s step holds more than half the loss), median over waits | slope | 0.6 |
| P9 | touch on vs off: median `decode_tps` ratio on ≥ 2 of 3 models ≥ 1.15 | yes | 0.5 |

## 3. Decision rules (written now)

- **Touch (L1), per model:** dies if, touch on, median `wait_lost_mb` > 300 MB with passes shown run, or the MB missing at run start falls
  by less than half against touch off. Otherwise it goes into R73 amendment 2's arm for that model, reported per model.
- **Chunked advice (L2):** the per-call cap is not the cause if chunk `mb_per_s` ≤ 1.0 × hold; then only the touch pass stays as recovery.
  If chunk ≥ 2 × hold, chunking replaces the hold in amendment 2.
- **mlock (L6):** dies if `mlock` fails below 64 MiB or the locked slice is lost like its neighbours.
- **Gate for amendment 2:** the gate with fewer failing rests, if it fails at most 2 of 10 per model; if neither does, amendment 2
  declares a fixed 60 s rest with no validity line and reports heat and cap per run.
- **Reclaim shape:** a step (P8 false) → touch is not expected to work on that model and the lead reports it as capacity-bound.

### 3.1 Void

APK hash differs from §0: round void. Power saving on or charger in: those runs void. A killed process: that model's blocks void.
Not voids: heat, caps, cool start (reported).

## 4. Meaning

No speed claim. The goal (12 tok/s on each) stays out of reach: the clean token is 4.7 to 6.3 tok/s (*device*, R73 profiled).

## 5. The run, for the owner

1. Create tag `prereg-R78` on this file's commit (and the open `prereg-R73`, `prereg-R76`, `prereg-R77`).
2. Download `r41/vollie-c3-residency-r41.apk` from `HoeioUser/vollie-kits`, check sha256
   `b71e58a39489b70179e88d047ef253003e555f6e3cab29ac2f165a57ff1cfa5d`, install over r40 (the models stay).
3. Restart the phone; screen off, charger out, power saving off, 60 min rest.
4. Run **c3 residency R78** (about 68 min); do not use the phone. Save the report and send the JSON.
