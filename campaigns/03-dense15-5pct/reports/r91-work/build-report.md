# R91 build report: the comparison app (stock llama.cpp against campaign 1's Vollie)

Design: `campaigns/03-dense15-5pct/prereg/R91-c1-stock-vs-vollie-same-session.md`. Agent model: `claude-opus-5-6`.
**There is no phone data yet.** Everything below ran on the laptop or on an Android emulator (API 35, arm64, 6 GB). Emulator
speeds are left out on purpose: they say nothing about the phone.

## 1. What was built

| item | value |
|---|---|
| APK | `lab/dist-cmp/vollie-vs-stock-1.0.0+1-r91.apk`, 19,622,276 B |
| APK sha256 | `a99a6bfed75fa8287d5176f831cca78d81e99c6a4b1cf6d0e0bd7c759cfad751` |
| package, name on the phone | `com.insaneutils.vollie.cmp`, "Vollie vs stock"; same debug key as the kits; installs beside the Play app and the kits |
| app patch | `patches/app-cmp/0001-r91-comparison.patch` on kit r31, sha256 `481ab0a3e281da9dc009580e14422d8b8692f617415195dd5eda1c0eab6146e3` |
| build script, parser | `tools/cmp_build_app.sh`, `tools/r91_parse.py` |

- One start button, one save button; Stop while a round runs. Nothing from older rounds.
- Order V S S V S V V S. **Every block starts in a new process**, also when the arm does not change (2-3, 6-7), so all blocks
  begin alike.
- Per block: the whole model file is hashed (proves the hash and gives every block the same page-cache history, as in R71),
  load, 2 warm-ups, 3 scored runs, each after the app's gate (headroom below 0.65, or 90 s).
- The result is written after every run. A killed round goes on by itself at the block it was in when the app is opened again. A
  stopped one offers "Go on at block N" or "Start again" (the old round is saved to Downloads first).

## 2. What differs between the arms

Only these:

1. **The two libraries**, libllama and the CPU module, with everything compiled into them. V's contain campaign 1's series
   `patches/llama.cpp/0001` to `0003` on `620d2225c`, including kernels that are on by default. S's have no patch.
2. **Six variables, set in V only:** `GGML_TINY_OP=262144`, `GGML_EXPERT_IO=1`, `GGML_EXPERT_SKIP=117`, `GGML_HEAD2=2048`,
   `GGML_HEAD2_Q=q4_0`, `VOLLIE_SAMPLER_BYPASS=1`. This is what 2.3.0+45 sets and what R49 ran. The last one is also read by the
   shared app code: at temperature 0 it leaves out samplers that cannot change the result.
3. **`VOLLIE_CPU_MODULE`**, the file name of the CPU module. It is set in both arms for the load only, and removed before the
   first token.

S sees no Vollie variable: the app clears every `VOLLIE`/`GGML`/`LLAMA`/`OMP`/`KMP` variable, then reads the process
environment back before each run and records it. The parser voids a run whose environment is not exactly its arm's.
Threads (3), pinning, context 4096, KV cache type, mmap, repack, prompt, 32 tokens and gate come from the same code in both
arms. The other native libraries are shared and are byte-identical to 2.3.0+45's.

**V's libraries against kit r28-c1's:** same patch series, another build. The hashes differ. The instruction sequences differ in
4 lines (CPU module) and 12 lines (libllama) out of about 285,000 and 651,000; the strings differ in build paths and one random
string. R91 uses the shipped files.

## 3. Checks

| check | where | result |
|---|---|---|
| unit tests: order, resume, refusals, environment, library check | laptop | 38 pass |
| `r91_parse.py --self-test` | laptop | pass |
| patch applied to a clean kit r31 copy gives the app's source tree | laptop | pass |
| four runtime libraries in the APK byte-identical to their sources | laptop | pass |
| download: pause, resume, resume after the app was killed, sha256 | emulator | pass |
| refuses with charger, with power saving, at 59 %; starts at 60 % | emulator | pass, reason shown |
| both libraries load with this app's llamadart; only the arm's two are mapped | emulator | pass, all blocks |
| three rounds of 8 blocks: right order, own process per finished block, environment exact, 32 tokens | emulator | pass |
| killed in block 3; charger in during block 4; Stop and partial save in block 5; continued | emulator | pass: the block was repeated, the charger run marked |
| screen switched off during block 2 (final APK) | emulator | pass: woke at the restart, round finished |

Two of the three rounds used a test build with a 6 s gate; the third used the final APK.

**Fault found and fixed:** the first version recognised the repacked weight copy only by the buffer name `CPU_REPACK`.
llama.cpp puts this file's Q4_0 weights in `CPU_KLEIDIAI` (541 MiB on the emulator, the same in both arms), and campaign 3's
probe logs show the same buffer type in use on the phone (*device*). Every phone run would have been voided. Both names count
now, and the size of each buffer kind is recorded.

## 4. Not tested; only the phone can show it

- Any speed, and with it every line of section 3 of the design.
- Loading on the Snapdragon 888: core pinning (the emulator reports no core speeds, so no cores were pinned), clocks, page-cache
  pressure and the memory limit with repack on.
- The gate's 90 s wait: the emulator always reads as cool.
- Samsung's own battery management during about 45 minutes of restarts.
- Download on mobile data, too little free space, a damaged file: the kits' existing code, not run again here.

## 5. How the parser scores

Section 3 exactly. It also voids a run for: an error, a wrong environment, no speed, a charger or power-saving state that was not
recorded, and `repack_loaded` not true ("NOT COMPARABLE", lead's ruling). It refuses reports from a test build or an emulator.
If a block was cut off and repeated, only the last attempt counts; earlier ones stay in the file.

Repack is on in both arms. Whether it was on in R25 is unknown: its raw file does not record it.

## 6. Run steps

1. Install the APK, open "Vollie vs stock", download the model (3.16 GB, Wi-Fi; about 3.2 GB more storage than the other apps use).
2. Charge to 60 % or more. Unplug, turn power saving off, close other apps.
3. Press **Start R91** and leave the phone alone. The app restarts itself 8 times.
4. At the end it writes `vollie-r91-<date>.json` to Downloads. If it did not finish, press **Save result to Downloads**.
5. `python3 -I tools/r91_parse.py <file>`

**Duration: about 45 minutes** (*estimated*), plus the download. Basis: R71 on the same phone (*device*): load 8.5 to 10.4 s, runs
of 5 to 12 s, most gate waits near 90 s. That gives 5 to 6 minutes per block. Battery: about 5 % per 30 minutes in R71.

## 7. To know before publishing the APK

- The four runtime libraries (and the standard-named copies of stock's) contain the build-folder paths of the laptop, as in the
  shipped app and the earlier kits. They cannot be removed without changing the files under test. The app's own code adds none.
- `lab/dist-cmp/test/` holds the test build. Do not upload it.
