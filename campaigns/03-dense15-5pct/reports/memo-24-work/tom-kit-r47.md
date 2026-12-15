# Kit r47 for R83: kit r46 + automatic HF upload of the probe report (Tom, 2026-12-15)

Owner, 2026-12-15: research kits may upload results to Hugging Face automatically (no ADB on the owner's side). Kit r47 is
kit r46 with the measurement unchanged and one addition in the Dart app layer: after the last block, the c3 probe report
is saved to Downloads and the same bytes are uploaded to the private model repo `HoeioUser/vollie-results` as
`r83/<report name>`. Not uploaded to `vollie-kits`, not committed.

## Hashes (sha256)

| artifact | sha256 |
|---|---|
| `lab/dist-c3/r47/vollie-c3-probe-r47.apk` (versionCode 47, versionName 1.47.0, package `com.insaneutils.vollie.c2`, same debug certificate as r46: `c49dde85…1716`) | `49110f9a87f019867cb2416885cc42a36142da830f75c34a486f1080dbacf983` |
| `patches/app-c3/0017-kit-r47-autoupload.patch` (296 lines, on top of 0016) | `33f20cc6cf64fc21530db80fc36abe4b7670da469f4e0a7b0bddc2334107fec2` |
| `lab/dist-c3/r47/BUILD-r47.txt` | `4739421d1646ca162b91d2d68bc6652662a3503e86f433796e7f55d3206dddc1` |
| `lab/dist-c3/r47/SHA256SUMS` | `4472f12245674ccf6812b6d6e4e855bbb435fcbd5fb70476418e127525e8c818` |
| `tools/c2_build_kit.sh` (one change: optional `HF_RESULTS_TOKEN` -> `--dart-define`) | `82b2b6b71f1acd212fe6e72414d78209be45e37243c1c2d6d30605a011e05a65` |

## Identity of the native side (r46 APK vs r47 APK, unpacked, `cmp` of every entry)

Same file list. Every entry is byte-identical except four: `lib/arm64-v8a/libapp.so` (the Dart code), `AndroidManifest.xml`
(versionCode/versionName), `assets/flutter_assets/assets/kit_build.json` (kit r47, app 1.47.0+47, 0017 added to
`app_patches`; `series` and `libs` unchanged) and `MaterialIcons-Regular.otf` (icon tree-shaking: one new icon).
`classes.dex` is identical. All 14 native libraries are identical, among them:

| library | sha256 (r46 = r47) |
|---|---|
| `libllama.so` (runtime + 0027, the three R83 kernels embedded verbatim) | `9a4f25667ce38ba7a3b7417733be68d3a587d9e1eb047579e816f3d32f0013d5` |
| `libggml-cpu-android_armv8.2_2.so` | `d1fe2ed10f81d4b254e8575d96dc5541223c8ca9fdfe5382aa3a759904a30556` |
| `libggml-base.so` | `1fe237c6b68688c4a528fbc16a0e39067ae253d9fefa019a3df21b8581c10191` |
| `libvollie_clc.so` (row-kernel child compiler) | `e2c867f769cd854c4f96b475447a2791b55d1d9dbb693ab4e59b50c910e144d6` |
| `libvollie_x4c.so` | `fb61545acea9990c3bff418682f46970eba24fd92b56af2b256368302779315f` |

The kernels (strip, E6, persistent) are compiled from sources embedded in `libllama.so`, so identical `libllama.so` means
identical kernels; each `r46 build` line on the phone still prints their hashes (`4f83a0a9…`, `b356af4c…`, `8bd8b1b1…`).
Built with `LIBS_FROM=lab/c3/r46libs/c` and r46's command (BUILD-r47.txt holds the full record).

## Diff vs r46 (app 0017)

- `lib/hf_upload.dart` (new, pure Dart): `HfUpload.body` builds the NDJSON (header line, one `file` op with base64
  content, optional `deletedFile` ops); `post` sends it with `Authorization: Bearer` and `Content-Type: application/x-ndjson`;
  `upload` tries 4 times (waits 5, 15, 45 s), stops early on 400/401/403/404, returns null or the last error. Token:
  `String.fromEnvironment('VOLLIE_RESULTS_TOKEN')`; empty -> "this build has no upload token", no request.
- `lib/research.dart`: kit `r47`, app `1.47.0+47`; new `c3ProbeKit = 'r46'` keeps the report's `kit` field and both file
  names (`vollie-c3probe-r46-<time>.json` in Downloads, `c3probe-r46-<time>.json` next to the models) as r46's, so R83's
  parser and §8 stay valid; only `app` reads `1.47.0+47`. In `c3Probe`'s `finally`, after the last `save(done: true)`
  (after every block, the scratch file deleted, the screen-on released): save to Downloads, then `uploadC3Probe()`; the
  kit note says where it was saved and whether the upload worked. A stop (Stop button) runs the same `finally`, so a
  partial report is uploaded too; after an app kill the last saved (partial) report can be sent with the retry button.
  No network call happens while a block runs.
- `lib/settings_screen.dart`: button "Upload c3 probe to HF" (retry; the last report, complete or partial); kit labels
  r46 -> r47 except the probe button, which keeps "Run c3 probe r46 (R83: strip kernel, F, start state)" as §8 names it.
- `lib/assistant.dart`: imports `hf_upload.dart`. `pubspec.yaml`: 1.47.0+47.
- `test/hf_upload_test.dart`: body builder (three lines, base64 round-trip of the same bytes, delete op, endpoint,
  content type without charset) and the no-token path. `flutter test`: 47 passed (r46: 45). `flutter analyze lib`: the same
  5 warnings + 2 infos as r46.
- `tool/hf_selftest.dart`: host check with the app's own code (upload, then delete).

## Host upload test (*host*, 2026-12-15)

- First attempt failed with HTTP 400 (`expected string, received undefined at value.summary`): the header
  `application/x-ndjson; charset=utf-8` makes the commit API misread the body (reproduced with curl). Fixed: exact
  `application/x-ndjson`, now pinned by the test.
- `HF_RESULTS_TOKEN=... dart run tool/hf_selftest.dart`: `upload r83/selftest-2026-12-15T1159.json: ok`, `delete ...: HTTP 200`.
  A curl probe of the same format (`r83/t.json`) was also committed and deleted. Repo file list afterwards: `.gitattributes`
  only.

## Token handling

Injected at build time from the env var (`HF_RESULTS_TOKEN` -> `--dart-define=VOLLIE_RESULTS_TOKEN`), first 6 characters
`hf_rzb`; not in any tracked file, patch, BUILD file or log. It is in the APK's `libapp.so` as a plain string, so anyone
holding the APK can read it: the token's scope (write to `HoeioUser/vollie-results` only, per the lead) is the protection,
and the APK should stay in the private `vollie-kits` repo. A build without the env var has no token and says so in the app.

## For the lead

- §0 of the prereg names the r46 APK; running R83 with r47 needs a dated note (APK hash above; native libraries identical).
- §8 step 5 ("return the JSON") becomes "check that the kit note says Uploaded ... r83/<name>"; the Downloads file stays.
