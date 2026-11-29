# R73 amendment 1: kit r40 replaces kit r39 (mobile-data download only)

- **Date / author:** 2026-11-29, clyde (lead). Written before any R73 device data exists; the owner had not started the run.
- **Why:** the r39 download button refuses on mobile data; the owner asked (2026-11-29) to download the three served files over
  mobile data. Kit r40 (`reports/memo-13-work/tom-r40-build.md`) changes only that: the kit-model download button asks first on a
  metered network and then downloads; the session's storage step still refuses to download on a metered network.
- **What is replaced:** prereg §0's APK row and §5 step 2. Everything else in `R73-choice-a-stock-decode-device.md` stands as written
  (bands, rules, voids, run list, served files, parser).

| item | sha256 |
|---|---|
| `vollie-c3-decode-r40.apk` (16,709,454 B, versionCode 40, versionName 1.40.0, same certificate `c49dde85…1716`) | `72d41333e0c722629192c09e99609ea4637b2a698e4b9251da3778d29bd7ab87` |
| `BUILD-r40.txt` | `30439748b308a427465a125623f8863b9d886699a5150d76e263485fec3f69b5` |
| `SHA256SUMS` | `a5a042082a04813743b1e3468a518b8bc01a64a391085b62062e3ab70b26d755` |
| `patches/app-c3/0010-kit-r40-metered-download.patch` (on 0009) | `5eeaecbbe0c8e1429a00b5fe645a85cff273eefc690f4ed7640d4170d9ee7ea4` |

- **Identity with r39:** all 14 native libraries byte-identical to r39 (including `libllama.so` `db62e5cf…cbe4` and the CPU module
  `46e0735d…9694`); only `libapp.so` differs. Run list, env, measurement and report fields unchanged. The report records `kit: r40`;
  `tools/c3_decode_parse.py` does not check the kit id.
- **Void rule read with this amendment:** "APK hash differs from §0" means differs from the r40 hash above. An r39 run is also
  accepted (same libraries, same run list) and is reported with its kit id.
- **§5 step 2 now:** download `r40/vollie-c3-decode-r40.apk` from `HoeioUser/vollie-kits`, check sha256
  `72d41333e0c722629192c09e99609ea4637b2a698e4b9251da3778d29bd7ab87`, install over r39.
