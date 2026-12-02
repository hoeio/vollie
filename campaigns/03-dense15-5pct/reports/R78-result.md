# R78 result: residency probe under choice A (kit r41)

Scored by clyde (lead, `claude-opus-5-5`) on 2026-12-02 against `prereg/R78-residency-probe-device.md` (`1c79524`). Numbers *device*
unless labelled.

- **JSON:** `reports/device/vollie-residency-r41-2026-12-02T2124.json`, sha256
  `3b71bd849ac21cfc59b19560305b5e3a281c3b8d89c1aa54fadf6733dcb46d08`; kit r41, app 1.41.0+41, 21:24:19 to 22:21:45, not stopped early.
- **Parser:** `tools/c3_residency_parse.py` (`f581dea1…`, prereg §0), unchanged. P4 pooled by the lead with own code over `recover`.

## 1. Conditions and voids

Power saving off, charger out, deep-sleeping list on; file sha at end equal on all three; no process killed. **No void.** Memory at
start `avail` 2,874 MB (R73: 2,008 and 1,900), swap in use 584 MB; idle headroom 0.963 → 0.84, battery 30.9 °C.

## 2. Scores

| # | prediction | P | result | inside |
|---|---|---|---|---|
| P1 | touch on, median `wait_lost_mb` ≤ 300, Yi | 0.6 | 0 | hit |
| P2 | same, Llama-2 | 0.35 | 0 | hit |
| P3 | same, DeepSeek | 0.35 | 0 | hit |
| P4 | chunk `mb_per_s` ≥ 2 × hold, pooled median | 0.6 | 40.5 vs 5.7 MB/s (7.1 ×) | hit |
| P5 | `mlock` 64 MiB succeeds, slice share ≥ 0.99 after 90 s | 0.6 | rc 0, `VmLck` 65,536 kB, 67 of 67 MB | hit |
| P6 | Bonnie's gate valid ≥ 8 of the rests per model | 0.75 | 9 / 9 / **7** of 9 | miss |
| P7 | Ebony's class ok ≥ 50 % per model | 0.3 | 0 of 27 (all "capped") | miss |
| P8 | slope (median max 5 s drop share ≤ 0.5 over touch-off waits with a loss) | 0.6 | pooled 0.61 (Llama-2 0.32, DeepSeek 0.77) | miss |
| P9 | touch on / off decode ratio ≥ 1.15 on ≥ 2 models | 0.5 | 1.00 / 0.99 / 1.06 | miss |

Five hits, four misses; Brier 0.32 (*estimated*, arithmetic).

## 3. Decision rules as written

- **Touch (L1):** no kill line met on any model (parser) → **touch goes into R73 amendment 2** on all three.
- **Chunked advice (L2):** chunk ≥ 2 × hold (pooled) → **chunking replaces the hold** in amendment 2. Caveat (descriptive): restricted to
  waits with a deficit above 100 MB, hold and chunk both recovered 38 to 90 MB/s; the synchronous touch pass recovered 150 to 226 MB/s
  and reached a start share of 1.000. The pooled ratio is driven by hold waits with nothing to recover.
- **mlock (L6):** alive (64 MiB). Not needed while touch holds; worth at most 0.1 tok/s (Bonnie, *estimated*).
- **Gate:** Bonnie's fails 2 of 9 on DeepSeek (above 2 of 10 scaled), Ebony's fails all → **amendment 2 declares a fixed 60 s rest with
  no validity line**, heat and cap reported per run.
- **Reclaim shape:** P8 false (pooled step) → the rule says the lead reports touch as not expected to work. B2 contradicts it: with touch
  on, every model lost 0 MB in every wait, DeepSeek included. Reported as written and as contradicted.

## 4. Descriptive readings

| | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| B2 decode tok/s, touch on / off (4 runs each, not a claim) | 5.38 / 5.38 | 4.63 / 4.70 | 4.61 / 4.35 |
| touch off: median `wait_lost_mb`; MB missing at start | 0; 0 | 320; 195 | 250; 12 |
| decode read MB (median) | 0 | 0 | 0 / 1 |
| r15 / r30 rest, decode tok/s | 5.31 / 5.21 | 4.34 / 4.43 | 4.37 / 4.40 |
| TTFT ms, B2 | 23,200 | 32,900 | 25,500 to 27,200 |
| touch passes per 60 s rest; time | 13; 3.0 to 3.4 s in all | 13; 3.4 s | 13; 3.4 s |

- In this session (restarted phone, 2.9 GB available at start) the model stayed almost fully resident even with touch off, and decode ran
  at 4.3 to 5.4 tok/s: close to R73's clean token (4.7 to 6.3). R73's 1.2 to 5.1 came mostly from the phone's memory state.
- Touch made the waits lossless on all three; on Llama-2 and DeepSeek it removed 250 to 320 MB of loss per wait; the decode effect is
  small here because the losses were refilled in the prefill (TTFT), not in decode.
- These are the first non-void decode readings of choice A with residency held, but the round is unscored for speed; R73 amendment 2 is
  the claim-shaped run.

## 5. Next (for the owner)

R73 amendment 2, written before its run: kit with the R73 action using touch (two-speed) and the chunked hold, a fixed 60 s rest
instead of the r16 gate (no gate void), phone restarted and rested 60 min, the same bands and S-rules otherwise. The R73 action in r41 still
uses the r16 gate, so Tom builds r42 (app only) first.
