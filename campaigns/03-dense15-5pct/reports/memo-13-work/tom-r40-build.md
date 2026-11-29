# Kit r40 for R73: kit r39 plus kit-model download over mobile data, build notes

Tom (`claude-opus-5-5`), 2026-11-29. Owner, 2026-11-29: r39's download button refuses on mobile data. The owner wants to download
the three models over mobile data. r40 is r39 ([tom-r39-build.md](tom-r39-build.md)) with that one change. Not committed, not
uploaded. Nothing ran on the phone. No speed numbers appear in this note.

## 1. What changed

App patch `patches/app-c3/0010-kit-r40-metered-download.patch` (119 lines, on 0009). It touches `lib/research.dart`,
`lib/settings_screen.dart` and `pubspec.yaml`.

- **`downloadKitModels({bool allowMetered = false})`** (`research.dart`). The metered refusal is skipped when `allowMetered` is
  true. The retry note "Check Wi-Fi" now reads "Check the connection". The doc comment no longer says "Wi-Fi only".
- **Download button** (`settings_screen.dart`, new top-level `_downloadKitModels`).
  - It reads `metered` from the existing `vollie/downloads` `status` channel.
  - Not metered: it calls `downloadKitModels()` as before.
  - Metered: it shows a confirm dialog in `setup_screen.dart`'s `startModelDownload` pattern. The dialog states the GB still to
    download and the file names, with the buttons "Use mobile data" and "Wait for Wi-Fi". Only "Use mobile data" starts the
    download, through `downloadKitModels(allowMetered: true)`.
  - The label now ends "(… GB; asks first on mobile data)" instead of "(… GB, Wi-Fi)".
- **`kitStorageStep` is unchanged.** It still refuses to download on mobile data, so nothing downloads during the measured
  session.
- **Kit name.** `Research.kit = 'r40'`, `Research.app = '1.40.0+40'` and `pubspec.yaml` `1.40.0+40`. The three button labels
  (cap probe, download, run) say r40. The report's `kit` and `app` fields, its header and its file name
  (`vollie-research-r40-<time>.json`) follow `Research.kit`.
- **Unchanged:** the run list, env, model table, measurement code, report fields, the unit test, and the `plan` string, which
  still cites `tom-r39-build.md`.

## 2. Parser kit-id check

`tools/c3_decode_parse.py` does not check the kit id.
- It prints `rep.get('kit')` and `rep.get('app')` in its first heading line (line 108-109).
- Its self-test builds a synthetic report with `'kit': 'r39'` (line 183).
- Its header comment names `vollie-research-r39-<time>.json`.
- It does not filter or void on the kit id or on the file name. An r40 report parses the same way. The parser is not changed.

## 3. Checks (*host*)

- `flutter analyze lib`: 7 issues, all from r39 (5 unused-field warnings, 2 doc-comment infos). No new issues.
- `flutter test`: all 40 tests pass.
- The patch applied to r39's three files reproduces r40's files (`cmp`).
- `tools/c2_build_kit.sh` passed its tree check, library check and kit_build.json check.
- `kit_build.json` differs from r39's only in `kit`, `app` and the added 0010 row.
- `apksigner verify`: v2 verified. Certificate SHA-256 `c49dde856ca5bb044caf878a39a03077a8f958d841c47510672f7d269fbb1716`
  (Android Debug, same as r39).
- `aapt2`: package `com.insaneutils.vollie.c2`, versionCode 40, versionName 1.40.0.
- `shasum -c SHA256SUMS`: OK.

## 4. Libraries against r39

Every library was unzipped from both APKs and hashed. Both APKs have the same 15 files. r40 was built with
`LIBS_FROM` = the r39 APK's `lib/arm64-v8a`.

| library | r40 sha256 | against r39 |
|---|---|---|
| `libapp.so` | `ad5e65ec7ba384a79fb11073c2d0f685de6290c9fc7c36433088701e565cf8c2` | changed (Dart, expected) |
| `libllama.so` | `db62e5cf233babfc19ae9cd4bd38f0dde21e90d7374d85ae51b92a1e4815cbe4` | identical |
| `libggml-cpu-android_armv8.2_2.so` | `46e0735d2824ba6f3a156e219e058a701f6024fdbecbb2ef937b3127115a9694` | identical |
| `libggml-cpu-android_armv8.0_1.so` | `0ab1eb99289bb6d5608aac897771c8ffd93d6785c492ac08ae3df6195497c972` | identical |
| `libggml-cpu-android_armv8.6_1.so` | `ba2f8945998c94789e0379873bd851978cbb3a023550c626a30ad948d21fb8d7` | identical |
| `libggml-cpu-android_armv9.2_1.so` | `a4ac978dd4cffafae1f01961c4f754ea4b219dff2e9f7d5e9518b1b84b92f6b9` | identical |
| `libggml-base.so` | `1fe237c6b68688c4a528fbc16a0e39067ae253d9fefa019a3df21b8581c10191` | identical |
| `libggml.so` | `2fecc73469675aec0c79611a6546e50e7e9ec0c24a9854914b02af75a59ff122` | identical |
| `libllama-common.so` | `968caa9b67ebd6747a450ef395f9bacbc8b7a769529ece3bd7344894b1db8b01` | identical |
| `libllamadart.so` | `a2b5507464ac0c234b75260657a541fb0663c89c9d84707c61490674c87d4f4d` | identical |
| `libmtmd.so` | `8c5a7199ebdf03aac66eedb68d45fd44033979b3d0bca4d2342a7ad10f6d2d7b` | identical |
| `libflutter.so` | `3dc5e6f8e06de7dee3d85b584ccaa56114e7a831c78730a58d7ea15aed6a9042` | identical |
| `libdatastore_shared_counter.so` | `d3e48717c9aa147e0ab21063ba0e8e0211cabf8bf40b222640829519edbf58e1` | identical |
| `libvollie_clc.so` | `e2c867f769cd854c4f96b475447a2791b55d1d9dbb693ab4e59b50c910e144d6` | identical |
| `libvollie_x4c.so` | `fb61545acea9990c3bff418682f46970eba24fd92b56af2b256368302779315f` | identical |

The runtime is r39's, so r39's host identity checks carry over unchanged (tom-r39-build.md §5).

## 5. Hashes

| item | file | sha256 |
|---|---|---|
| app patch | `patches/app-c3/0010-kit-r40-metered-download.patch` (119 lines) | `5eeaecbbe0c8e1429a00b5fe645a85cff273eefc690f4ed7640d4170d9ee7ea4` |
| app source | `lab/app-c3/lib/research.dart` after 0010 | `7ed73a1604d514e6cd39ec53480d883a56d8093aa97724aad916ca4b89778042` |
| app source | `lab/app-c3/lib/settings_screen.dart` after 0010 | `027e3c8a6b62263b9d4169d483f3e2f635939937ce5c81a0d2a98dee90ffb1eb` |
| kit_build.json in the APK | `lab/app-c3/assets/kit_build.json` | `645deb677357e07f8a6221e96f4a937a78188be2021192ce17019de8d349486b` |
| APK | `lab/dist-c3/r40/vollie-c3-decode-r40.apk`, 16,709,454 B, 1.40.0+40 | `72d41333e0c722629192c09e99609ea4637b2a698e4b9251da3778d29bd7ab87` |
| build record | `lab/dist-c3/r40/BUILD-r40.txt` | `30439748b308a427465a125623f8863b9d886699a5150d76e263485fec3f69b5` |
| sums | `lab/dist-c3/r40/SHA256SUMS` (APK and BUILD) | `a5a042082a04813743b1e3468a518b8bc01a64a391085b62062e3ab70b26d755` |

## 6. Build command

```
unzip lab/dist-c3/r39/vollie-c3-decode-r39.apk 'lib/*' -d <r39libs>
LIBS_FROM=<r39libs>/lib/arm64-v8a APP_SERIES="<app-c2 0001-0012 by name> patches/app-c3" sh tools/c2_build_kit.sh \
  lab/llama.cpp-c3r39 lab/app-c3 patches/llama.cpp patches/llama.cpp-c1-olmoe <dir with c3 0001 0002 0003 0005 0007 0008 0009 0012 0013>
```

The build-time copy is `lab/dist-c2/vollie-c2-1.40.0+40-research-r40.apk`. BUILD-r40.txt carries r39's clc and x4c notes, plus a
series note and a change note.

## 7. Limits

- The dialog and the mobile-data download path have not run on a phone. A drop in the mobile connection is handled by the same
  resume and retry path as on Wi-Fi.
- `patches/app-c3/README.md` has no 0009 or 0010 row yet (housekeeping).
