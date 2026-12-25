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

## Result (2026-12-25, *host*, lead from the raw logs): KILL on Yi, the screen ends

| Yi-1.5-6B-Chat, 40 chunks | stock | C8 body | ratio | line |
|---|---|---|---|---|
| `-b 512` | 7.6862 | 11.0082 | **1.4322** | kill > 1.040 |
| `-ub 1` | 7.6897 | 11.0177 | **1.4328** | kill > 1.040 |

By the lines, a kill on any subject ends it. Llama-2 and DeepSeek were **not measured**. Logs: `lab/c3/c8/`.

**The size was far from the expectation (+1.5 to +3 %), so the instrument was checked:**

- Pipeline: the `id` file gives the served file's values exactly on 3 chunks at both settings (5.0304 6.9692 7.4056; 5.0028 6.9202 7.3669). One of these ran while the laptop was heavily loaded, so other load does not change the value.
- Independent decode of the test file, 20,000 sampled blocks per tensor: error 1.98 to 2.24 % of the energy in every body tensor, worst block 4.5 %; the 67 other tensors are unchanged. Memo-32 counted 1.98 %.
- The same weights in F16 with another kernel, 5 chunks, `-b 512`: 13.94 against 14.04 for the Q8_0 container and 8.46 for stock. So it is the weights, not the kernel.
- Descriptive: the best-scale fit shrinks weights by 2 %; undoing that gives 14.39 on the same 5 chunks, no better.

**Reading.** 2 % of added weight error energy costs Yi 43 %. The memo's scaling from E5 and from the column rule was wrong by more than a factor of ten. The two are not comparable: the column rule drops the smallest inputs, while C8 disturbs every weight.
Forms with more error than C8 (U8, RTN8, 6 levels and below) are not worth a run on Yi.
