# E32-1: perplexity of a 3-bit body copy (C8), host screen

**Status: method and lines written 2026-12-25 before any C8 perplexity run.** Owner agreed to the run and to starting with Yi (2026-12-25). Everything here is *host*.

**Lines (memo-32, unchanged):** C8 body ÷ same-build stock at 40 chunks. Pass ≤ 1.025 on each subject at both `-b 512` and `-ub 1`. Kill > 1.040 on any subject at either setting. Between: open.

**Order.** Yi first. A kill on Yi ends the screen. Otherwise Llama-2 and DeepSeek. The control forms (U8, RTN8, half rows) run only if the result lies between the lines.

**Method (differs from memo-32's plan).** Patch 0026's knob writes Q4_0 blocks, which cannot hold C8's companded levels. So [lead_c8_file.py](lead_c8_file.py) writes a test GGUF from the served file:
body tensors in Q8_0 blocks holding what C8 would decode to (at most 8 int8 levels from one of 10 tables, one fp16 scale per 32 weights). Head and embedding stay as served. No runtime change; the served file is only read.
The test file is a host instrument, not a proposal to serve another file.

- **Pipeline check first:** an `id` file with the served integers in the same container must give the served file's per-chunk values.
- **Binary and settings:** `lab/llama.cpp-c3p1g/build-p1g`, no knobs set, `-c 512 -t 6 --no-repack`, `--chunks 40`, wikitext-2 test. Stock values come from the same binary and settings (E31-3, today): Yi 7.6862 (`-b 512`), 7.6897 (`-ub 1`).
- **Not covered:** the speed of a 3-bit kernel, and the full set.
