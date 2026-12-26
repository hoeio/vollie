# The comparison app (R91): stock llama.cpp against campaign 1's Vollie

Design: `campaigns/03-dense15-5pct/prereg/R91-c1-stock-vs-vollie-same-session.md`. Build report:
`campaigns/03-dense15-5pct/reports/r91-work/build-report.md`.

**Base:** the private app copy at 2.3.0+45 with `patches/app-c2/0001` to `0014` applied (kit r31, app 1.31.0+31; file hashes of
2.3.0+45 in `patches/app-c2/README.md`). Package `com.insaneutils.vollie.cmp`, label "Vollie vs stock", version 1.0.0+1: it
installs beside the Play app and beside the kits.

```sh
cd <copy of the app at kit r31> && patch -p1 -E < <repo>/patches/app-cmp/0001-r91-comparison.patch
flutter pub get && flutter test
cd <repo> && tools/cmp_build_app.sh <app copy> <2.3.0+45 lib/arm64-v8a> <kit r28-stock APK>
```

The build script compiles no library. It takes the four runtime libraries as they are and refuses any other hash:

| file in the APK | source | sha256 |
|---|---|---|
| `libllama_rt_vollie1.so` | app 2.3.0+45 | `d2dfa639b8be98b02b8644eab2639c5ebea5c270300f70d71acafa87f5cd2508` |
| `libggml_cpu_rt_vollie1.so` | app 2.3.0+45 | `195bed88cd12d530de61696b79befcd824e9fcfe3bcd3bfe6021d5b4d71a7f54` |
| `libllama_rt_stock.so` | kit r28-stock | `de2ccec771c869b15f237e66112830fe43c2391eae807522ee58c0620c45cb8c` |
| `libggml_cpu_rt_stock.so` | kit r28-stock | `604e0f69c12b5972dd2ba46f1b24fd462f6cf9e4fefe6041afcff45b4d68cd0d` |

`0001-r91-comparison.patch` sha256: `481ab0a3e281da9dc009580e14422d8b8692f617415195dd5eda1c0eab6146e3`. Not in the patch: native libraries, `assets/kit_build.json` (written by the
build script) and generated files. `TEST=1` builds the emulator variant (cool-down gate 6 s instead of 90 s); the parser refuses
its reports.
