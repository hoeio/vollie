# R73 amendment 2: kit r42, action "c3 decode R73b" (touch, chunked hold + touch pass, fixed 60 s rest)

- **Date / author:** 2026-12-02, clyde (lead). Written after R73 runs 1 and 2 (void) and R78, before any R73b data.
- **Why:** R73's r16 gate cannot pass on this phone (60 of 60 timeouts; idle floor above 0.65), and R73's runs lost residency.
  R78 (`reports/R78-result.md` §3) decided by its written rules: touch on, chunked hold, fixed 60 s rest. Owner approved
  (2026-12-02, "좋습니다, 진행하세요").
- **Honesty note:** R78 gave descriptive decode readings with residency held (5.38 / 4.63-4.70 / 4.35-4.61 tok/s, not a claim). The
  bands below are **not moved**; they are R73's, written 2026-11-28, and are scored as written.

## 1. What replaces what

| R73 prereg item | now |
|---|---|
| §0 APK | `vollie-c3-decode-r42.apk` (16,731,866 B, 1.42.0+42, certificate `c49dde85…1716`), sha256 `fe8957d9a26330fcd2e1f9c1ce0cea3a78804871694481dd2fc78c0f58f89c95`; `BUILD-r42.txt` `e8460f0a5ba425fb6ca3300a8e435ef9bcd1716fffe97742c668fbcd5e4f5463`; `SHA256SUMS` `45ee026cbe634487b8450685c31694c64d3a2e5611b6d4eb97c469cf0d5285af`; app patch `0012-kit-r42-r73b.patch` `d73327acd07bdedafaf8a35dd935ce3b5d5c013ef5f00752c5eedf09a4b70817`; parser `tools/c3_decode_parse.py` `17c1439c4b0f124a9f146302f0ab08b8ab858fcf1b1f7cd062a7314e9645356a`. All 14 native libraries byte-identical to r41 / r40 / r39: no numerics change |
| §1 run list | unchanged (39 runs, same ids, order, env, threads, prompt), run by the action **"c3 decode R73b"** |
| §1 gate | **fixed 60 s rest** before each gated run; no gate wait. Headroom, caps, battery recorded every 5 s; Bonnie's validity flag (any poll ≤ 0.90, charger out) recorded, **not applied** |
| residency | app-side only, bit-identical: touch in the rest (`VOLLIE_TOUCH`, 3 s for 30 s then 12 s); chunked advice (≤ 128 KB calls) then a synchronous touch pass before the timed window; `tok_embd` left out of the wanted set (`VOLLIE_WANT_NO_EMBD=1`) |
| §1 device state | plus: phone **restarted**, then at least 60 min rest, screen off, charger out, power saving off |
| §3.1 void "gate timed out" | **removed** (no gate). Voids kept: APK hash differs from this table; a served file's end sha256 differs; power saving on or charger in (those runs); a killed or errored run. Fewer than 6 valid claim runs = "not measured" |
| §2 bands S1 to S7, §3 rules (re-base, path-A check, placement) | **unchanged** |

## 2. Also reported (not scored)

Per run: `wait_lost_mb`, MB missing at start, decode read MB, Bonnie's flag, min cap in the run; per model: `avail` and process count at
session start. A median over the flag-valid runs is printed beside the all-valid median if at least 6 runs are flag-valid.

## 3. The run, for the owner

1. Create tag `prereg-R73` on `81ca591` (open, with `prereg-R76`, `prereg-R77`, `prereg-R78`); this amendment needs no tag.
2. Download `r42/vollie-c3-decode-r42.apk` from `HoeioUser/vollie-kits`, check sha256 above, install over r41.
3. Restart the phone; screen off, charger out, power saving off; 60 min rest.
4. Run **c3 decode R73b** (about 70 min, 64 to 80, *estimated*); do not use the phone. Save the report and send the JSON.
