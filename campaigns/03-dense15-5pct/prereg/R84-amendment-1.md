# R84 amendment 1: kit r49 (kit r48 + automatic result upload)

**Date:** 2026-12-21, before any R84 device data exists. **Author:** lead. **Owner:** asked whether the report uploads itself, then gave a fine-grained token for it (2026-12-20).

**What changes.** The owner runs R84 with kit r49 instead of kit r48. Kit r49 is kit r48 built with the upload token (as kit r47 was for R83) plus one app-layer patch (`patches/app-c3/0019-kit-r49.patch`: version 1.49.0+49, kit labels r48 -> r49, report `kit` field `r49`, self-test dir `r84`). After the last block the app uploads the saved report to the private HF repo `HoeioUser/vollie-results` at `r84/<file name>`. No network is used during measurement. The token is fine-grained (write to `HoeioUser/vollie-results` only; checked by the lead with `whoami-v2`), injected at build time, in no tracked file.

**What does not change.** All native libraries of kit r49 are byte-identical to kit r48's (`cmp` of the unpacked APKs: only `libapp.so`, `AndroidManifest.xml` and `kit_build.json` differ), so §0's kernel and build-line hashes stand. Cells, run order, predictions, pass lines, kill lines, cap, phone state and the scoring of `R84-probe-lane-v2.md` (tag `prereg-R84`) are unchanged. `tools/c3_probe_parse.py` selects the R84 report from its `a_v2`/`b_v2` blocks, so the `kit` field `r49` needs no parser change.

**Host checks (lead, 2026-12-21).** Build: r48's command (`tom-kit-r48.md` §5) with `HF_RESULTS_TOKEN` set; app copy = r48's + 0019. `flutter test`: 47 passed. `dart run tool/hf_selftest.dart`: upload `r84/selftest-2026-12-21T1320.json` ok, delete HTTP 200. Token string present in r49's `libapp.so`, absent from r48's.

**Build under test.** `vollie-c3-probe-r49.apk`, versionCode 49, sha256 `30b552b57f8d8a20f4f9f860aca9a9980234a5b3b70a8d1cf0cf3c066b26db83`; `BUILD-r49.txt` sha256 `b52e2a367b07b4a7a40d22ab96254de9b3fd81f8c87897e8032a0a53b73a4750`; patch 0019 sha256 `8269b42873e70518f50cb46892df35cd1d7657b9d0885da9ea0df4abdaa4467e`.

**Run (replaces §8 steps 2, 4, 6 of the pre-registration).**
2. Download `r49/vollie-c3-probe-r49.apk` from `HoeioUser/vollie-kits`; `shasum -a 256` must print the APK sha256 above. Install over r48 or r47 without uninstalling.
4. Research kit page: **Run c3 probe r49 (R84: strip v2, attribution, F under the cap)**. Do not use the phone until it finishes, but watch the screen (§8 step 5 unchanged).
6. The report uploads itself (the kit note says Uploaded … r84/<name>). If the app shows UPLOAD FAILED, press "Upload c3 probe to HF" on Wi-Fi. The local file `vollie-c3probe-r49-<time>.json` stays in Downloads. Send the one-line note of §8 step 6 (screen faults, stop, deep-sleeping label).

Kit r48 stays valid: a run with r48 and a hand-returned JSON is scored the same way.
