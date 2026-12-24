# R86 amendment 2: kit r53 for part 2 (app fix)

**Written 2026-12-24, before any part 2 data exists.** No line, prediction, arm or void rule changes.

- **Fault in kit r52 (app patch 0022):** the cool-down gate between the parts left its status text set, and the decode returns without a message while that
  text is set. Unless the first gate reading was already below 0.65, part 2 never started. The owner saw it on 2026-12-24 at 21:07 (screen frozen at "150 s"). The
  unit tests covered the press plan and the run list, not the hand-over from the gate to the decode.
- **The first attempt:** the app resumed with "that attempt ended before part 2", so that attempt left no part 2 report. Amendment 1's cut part 2 file does not
  exist. The likely cause is this fault, not the battery (a reading, not proven).
- **Fix (app patch 0023, kit r53):** the text is cleared after the gate; a part 2 that leaves no report now says so on the screen; r52's kept part 1 still exports.
- **Unchanged:** the native libraries are byte-identical to r52's; the APKs differ only in the manifest, `kit_build.json` and `libapp.so`.
- **Scoring:** part 1 stays scored from the r52 report of 18:00:32. Part 2 is scored from kit r53's reports by section 8 and amendment 1. A part 1 run again by r53 is descriptive.
- The APK rule in section 2 ("a wrong APK hash: round void") now means the hash below for part 2.

| file | sha256 |
|---|---|
| `vollie-c3-probe-r53.apk` (1.53.0+53, 16,930,722 B) | `f5d385635bd29edccb13450ded558c4af5750e7b2cb95ed560c05c2f989f994a` |
| `BUILD-r53.txt` | `056a6edd55b95985ded589e6266313487bbd4f9ae050ce48fdd79fb8a1997b57` |
| `libllama.so` (as r52) | `448054f1884440e04a6d9a73c896e7516a25516efd6e5e39083d07eb20b6410f` |
| `libggml-cpu-android_armv8.2_2.so` (as r52) | `e8271f67937c4e81559937027b4a0c3632c0dac788acee6f61d2abe0769c429f` |
| app patch 0023 | `f1d16994393ff36db41736ad171e9e4bdcaaf9d128637f115db405cf055077d5` |

Host checks: `kit_lines_test.dart` 21 of 21 pass, and the new test fails when the fix is removed; same signing certificate as r52. Not checked: the resume on a phone.
Built by the lead's session. **Run:** install over r52 without uninstalling, then section 5 from step 3.
