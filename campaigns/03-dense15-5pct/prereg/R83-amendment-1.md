# R83 amendment 1: kit r47 (kit r46 + automatic result upload)

**Date:** 2026-12-15, before any R83 device data exists. **Author:** lead. **Owner:** "어차피 연구 키트인데 결과를 자동으로 huggingface에 올려도 상관 없습니다 … 어차피 지금 adb는 못 씁니다" (2026-12-15).

**What changes.** The owner runs R83 with kit r47 instead of kit r46. Kit r47 is kit r46 with one app-layer change (`patches/app-c3/0017-kit-r47-autoupload.patch`): after the last block has finished and the report is saved (same file name and content as r46), the app uploads the same bytes to the private HF repo `HoeioUser/vollie-results` at `r83/<file name>`. No network is used during measurement. The upload token is fine-grained (write to `HoeioUser/vollie-results` only, checked by the lead: write to `vollie-kits` blocked) and is injected at build time; it is in no tracked file.

**What does not change.** Every native library and kernel of kit r47 is byte-identical to kit r46's (proof in `reports/memo-24-work/tom-kit-r47.md`). Cells, run order, predictions, pass lines, kill lines, correctness rule, phone state and the scoring script of `R83-probe-lane.md` (tag `prereg-R83`) are unchanged.

**Build under test.** `vollie-c3-probe-r47.apk`, versionCode 47, sha256 `49110f9a87f019867cb2416885cc42a36142da830f75c34a486f1080dbacf983`; patch 0017 sha256 `33f20cc6cf64fc21530db80fc36abe4b7670da469f4e0a7b0bddc2334107fec2`.

**Run (replaces §8 steps 2, 4, 5 of the pre-registration).**
2. Download `r47/vollie-c3-probe-r47.apk` from `HoeioUser/vollie-kits`; `shasum -a 256` must print the APK sha256 above. Install over r46 or r45 without uninstalling.
4. Research kit page: **Run c3 probe r46 (R83: strip kernel, F, start state)** (the measurement entry keeps its r46 name). Do not use the phone until it finishes.
5. The report uploads itself (the kit note then says Uploaded … r83/<name>). If the app shows UPLOAD FAILED, press "Upload c3 probe to HF" on Wi-Fi; the local file in Downloads stays as before.

Kit r46 stays valid: a run with r46 and a hand-returned JSON is scored the same way.
