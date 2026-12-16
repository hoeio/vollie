# R83 result (kit r47 = r46 + upload; scored against prereg/R83-probe-lane.md as tagged)

Source: `reports/device/vollie-c3probe-r46-2026-12-16T1920.json` (handed over by the owner 2026-12-16; HF auto-upload
did not arrive). Run 19:20 to 19:59, not stopped early, power saving off, unplugged, battery 69 → 51 %.
Parser output: `reports/device/vollie-c3probe-r46-2026-12-16T1920.report.txt`. All numbers *device*.

| block | as written | numbers |
|---|---|---|
| A (D6 strip vs row, A2 bus sum) | **VOID** (block hung: did not return within 600 s) | row 881 µs, 28.8 GB/s; strip 160 ms at keep 1.0, 97 ms at keep 0.6 (kg about 183 at 0.6, 181 at 1.0); A2 sum 4.19 GB/s comes from the broken strip kernel; numerics all within the rule (max_err_hw_rms ≤ 3.3e-6) |
| A-E6 | **VOID** (follows A) | E6/strip 1.050 at keep 0.6 (k6 by the formula); E6 = strip element for element |
| B (F, persistent kernel) | **VOID** (child killed at the timeout, rc -1001, 152 s) | none |
| C token 1, arm P | **PASS** | median excess 1.86 ms, median major faults 4 (lines ≤ 50 ms, ≤ 1,000) |
| C clock | **PASS** | 8 runs scored (runs 0, 1 gate timed out); no step below 2,150 in 8 of 8; cap_p4_min 2,419 in every run |

Lead reading (not a score):
- The strip kernel as built is about 180× slower than the row kernel and runs at 0.15 GB/s. That is a kernel defect
  (a serial loop or a bad launch shape), not a measure of D6. The cells are correct numerically, so the fault is
  speed alone. kg 183 is far above the kill line (2.0), but the prereg voids a hung block, so D6 stays unmeasured.
- Each strip launch held the GPU for 100 to 160 ms, about 220 launches per cell. That matches the screen corruption and
  the "System UI not responding" dialogs the owner saw during A: the display compositor starved behind compute.
- B hung under its own watchdog setting, the R75 x4f class; F stays unmeasured, P 0.25 (memo-20) unchanged.
- Next: Tom finds the strip-kernel defect on the host (the OpenCL source by sha 4f83a0a9…) before any rerun of A/B;
  a rerun needs a new prereg (R84) and a per-launch time cap so a slow kernel cannot starve the UI.
