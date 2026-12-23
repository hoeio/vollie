# R85 amendment 1: which run is scored

**Date:** 2026-12-23, written before any R85 device data was received. **Author:** lead (`claude-opus-5-5`).

The owner reports having run the r51 probe more than once (the file sent so far was an old R81 report, exported by the wrong save
button; it holds no block D data). R85 did not say which run counts. Rule, fixed now:

- **Scored:** the earliest r51 c3 probe run (by the report's `started`) whose block D is not void under R85 section 3.
- **Descriptive only:** every later run. It changes no verdict; its numbers are reported beside the scored ones.
- All r51 probe reports still on the phone are asked for, void ones included. If an earlier run's report is lost, the result says so.
- Later runs may start warmer; starts and caps are reported per run. Cells, lines and predictions of R85 are unchanged.

*Correction 2026-12-23: the author field above names the wrong model. The lead session of 2026-12-23 ran on `claude-opus-5-6` (stated by the owner and by the session's own
environment), not on the pinned `claude-opus-5-5`. The rule itself is unchanged.*
