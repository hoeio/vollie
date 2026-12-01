# Memo-14 work file (Bonnie): residency of a plain-mapped 3.3 to 3.8 GiB file, priced from R73's two sessions

Agent model: claude-fable-5-2. Date 2026-12-01. Joint round 14; Ebony works in parallel. This is a work file, not a verdict.

**Nothing here ran on a phone or on the host as a benchmark.** It is short scripts over the two raw device reports
(`reports/device/vollie-research-r40-2026-12-01T1426.json` = "run 1", `...T1759.json` = "run 2"), reading of campaigns 1 and 2,
kernel source and arithmetic.

Labels: *device* = read from the two JSONs (or a campaign-2 report where named); *estimated* = arithmetic or a fit over *device*
numbers (in-sample, small n, no standard errors); "judgement" = a band I chose; "source" = a published text, not reproduced here.
Subjects in the order Yi / Llama-2 / DeepSeek.

Scripts (read only; `python3 -I`): `bonnie_runs.py` (per-run table → `bonnie_runs.tsv`), `bonnie_fit.py` (all fits and tables →
`bonnie_fit.out`; section numbers "fit §n" below refer to that output).

## 0. Summary

1. **The loss is a transient at the start of the decode, not a steady state.** In the six profiled runs the major faults sit in the
   first 1 to 7 generated tokens (0.6 to 6.7 s each); the later tokens are clean (medians 206 to 212 ms on Llama-2 and DeepSeek, 159 and 185 ms
   on Yi) and the whole file is resident at the run end (*device*). The transient is 2.8 / 18.4 / 16.0 s of the decode in
   run 1 and 0.1 / 3.7 / 14.8 s in run 2 (medians, *estimated* as decode time minus 32 clean tokens).
2. **Bytes read in the decode explain it:** `decode_ms = a + b × MB read in the decode`, r = 0.89 to 0.985 per subject and session,
   b = 2.0 to 3.0 ms per MB (333 to 509 MB/s) (*estimated* from *device*). Fault counts fit worse (r 0.73 to 0.98): many major
   faults read nothing from flash (zram swap-ins).
3. **The wait's loss is mostly paid in the prefill (TTFT), which the metric does not count.** The prefill re-reads 1.5 to 3.1 GB
   (medians, *device*). What reaches the decode is what the prefill failed to keep. On Llama-2 and DeepSeek the same transient
   appears in runs **without any wait** that started 100 % resident (1.2 to 6.7 GB read in the decode, *device*, n = 4). So the wait
   is the main cause on Yi only.
4. **Where the pages go (*estimated* from meminfo and zram deltas; `/proc/vmstat` was unreadable in all 78 runs):** zram is full at
   the end of every run, and a kernel without free swap reclaims file pages only (source). The model is then nearly all of the
   phone's whole page cache (median 96 %), so it is the only victim. In a 90 s wait, 0.3 to 0.6 GB of other processes' memory swaps back in and
   0.7 to 1.6 GB of other files are read back into the cache.
5. **The hold in kit r40 is cut short by the kernel.** One `posix_fadvise(WILLNEED)` call reads at most
   `max(io_pages, ra_pages)` pages on Linux 5.4 (source); the hold advised 0.2 to 13.5 MB per call and got 64 to 409 KB per call
   back (*device*). It stopped by `stall` in 44 of 66 waits and started the runs at a median 54 % of the wanted MB.
6. **Top levers (*estimated*, run 1 state / run 2 state, tok/s per subject):**
   - Touch through the exec mapping during the wait (choice A; campaign 2's patch 0012, already in kit r40, off in R73):
     5.4-6.3 / 1.6-3.8 / 1.4-2.2 and 5.4 / 3.4-4.5 / 1.5-2.3.
   - Settle passes before the first token (choice A; moves the transient into TTFT, which must be reported beside it):
     5.2-6.1 / 2.3-4.2 / 2.5-4.3 and 5.4 / 3.9-4.6 / 2.5-4.3.
   - Ring-aware eviction in the decode (choice A, exotic, untested idea): 4.1-4.9 / 1.6-3.4 / 1.8-3.6 and 5.3-5.4 / 3.4-4.4 / 1.9-3.6.
   - The ceiling of every residency lever is the clean token: 6.30 / 4.79 / 4.85 (run 1) and 5.41 / 4.71 / 4.74 tok/s (run 2)
     (*device*, median token of the profiled runs). No residency lever moves the campaign's 12 tok/s goal.
7. **Gate:** the 0.65 line is not reachable (lowest headroom in 66 waits 0.683). Proposal: a declared fixed rest of 60 s with the
   touch on, valid if any poll is at or below 0.90 and the charger is out; comparability is guarded by the clock cap inside the
   decode window (reported per run, claim read at the cap class the runs are in), not by the headroom before the run. Pass per run
   about 0.95 (*estimated*; 66 of 66 waits met the line within 60 s).

## 1. Decomposition of the loss

### 1.1 Shape: a start transient (*device*, profiled runs, one per subject and session)

| session, subject | ms per token, first tokens | ms per token, rest (range) | major faults: first tokens / rest | wait loss MB | resident at start MB |
|---|---|---|---|---|---|
| run 1 Yi | 338 | 155 to 182 | 1,585 / 23 | 1,563 | 2,538 |
| run 1 Llama-2 | 3,247 2,144 3,349 2,626 2,501 1,648 | 204 to 266 | 55,580 / 294 | 2,714 | 1,319 |
| run 1 DeepSeek | 2,017 648 853 2,444 3,912 3,500 1,349 | 203 to 212 | 61,535 / 174 | 2,579 | 1,708 |
| run 2 Yi | 192 198 | 179 to 193 | 104 / 40 | 1,508 | 1,953 |
| run 2 Llama-2 | 558 | 203 to 314 | 16,808 / 264 | 1,381 | 2,692 |
| run 2 DeepSeek | 6,728 6,661 2,397 | 204 to 249 | 56,745 / 1,225 | 2,996 | 838 |

- The transient lasts 14.7 to 15.8 s in three of the four Llama-2 and DeepSeek rows (15.5, 14.7, 15.8 s; the fourth 0.56 s),
  whatever the token count (6, 7, 3 tokens). That looks time-bound, not pass-bound (judgement, n = 3).
- After it, the file stays in: `res_after` is within 15 MB of the highest value of its block in 64 of 66 gated runs (*device*;
  the exceptions are Llama-2 3,282 MB, the 0.135 tok/s run, and DeepSeek 3,723 MB).
- Minor faults in the transient tokens are 19,000 to 107,000 per token (75 to 420 MB of pages that are cached but unmapped, *device*).

### 1.2 The fit (*estimated* from *device*; fit §2, §12; gated runs, 10 claim + 1 profiled per cell)

`decode_ms = a + b × dec_read_mb`, where `dec_read_mb` is the `c2-io-blk` inblock difference between first chunk and run end.

| | run 1 Yi | run 1 Llama-2 | run 1 DeepSeek | run 2 Yi | run 2 Llama-2 | run 2 DeepSeek |
|---|---|---|---|---|---|---|
| n | 11 | 10 (the 0.135 tok/s run left out) | 11 | 11 | 11 | 11 |
| b, ms per MB read (MB/s) | 2.96 (338) | 2.25 (444) | 1.96 (509) | 2.55 (393) | 3.00 (333) | 2.32 (432) |
| r | 0.966 | 0.979 | 0.945 | 0.985 | 0.887 | 0.912 |
| a, ms (tok/s at zero read) | 6,069 (5.27) | 10,085 (3.17) | 10,661 (3.00) | 5,792 (5.52) | 8,543 (3.75) | 9,968 (3.21) |
| same fit on major faults, r | 0.975 | 0.881 | 0.951 | 0.957 | 0.729 | 0.925 |
| median MB read in the decode | 398 | 6,685 | 5,199 | 21 | 576 | 5,349 |
| median MB read in the prefill | 1,463 | 3,134 | 2,827 | 1,627 | 1,525 | 2,456 |
| clean token, ms (tok/s) | 159 (6.30) | 209 (4.79) | 206 (4.85) | 185 (5.41) | 212 (4.71) | 211 (4.74) |
| transient, median ms (share of decode time) | 2,801 (0.34) | 18,388 (0.73) | 15,998 (0.71) | 123 (0.02) | 3,657 (0.35) | 14,774 (0.69) |
| transient per token over 32, ms | 88 | 575 | 500 | 4 | 114 | 462 |

- Yi's intercept equals its clean token (5.3 to 5.5 against 5.4 to 6.3 tok/s). On Llama-2 and DeepSeek the intercept is 1.5 to
  1.9 tok/s below the clean token: 2.3 to 3.9 s of the transient is not flash reads. Candidates: minor faults (remapping cached
  pages), zram swap-ins, lock waits. Not separable with these fields.
- **Major faults are a mixed count.** Run 2's profiled Llama-2 run took 17,167 major faults in the decode and read 3 MB (*device*);
  its per-token slope is 20 µs per fault against 176 to 274 µs in the read-bound profiled runs. That agrees with campaign 2's
  finding that zram swap-ins cost microseconds (memo-24, *device*). Bytes read is the regressor to use.
- Median KB read per major fault in the decode: 66 to 100 (run 1), 11 to 70 (run 2) (*estimated*). `read_ahead_kb` was not readable
  (empty for sda, sdb, sdc).

### 1.3 The wait is not the whole cause (*device*)

| second warm-up (no wait, 100 % resident at start) | MB read in prefill | MB read in decode | tok/s | KV buffer MiB |
|---|---|---|---|---|
| run 1 Yi | 855 | 369 | 4.31 | 17.0 |
| run 2 Yi | 98 | 4 | 4.95 | 17.0 |
| run 1 Llama-2 | 2,854 | 5,785 | 1.39 | 136.0 |
| run 2 Llama-2 | 1,863 | 5,886 | 1.19 | 136.0 |
| run 1 DeepSeek | 2,047 | 6,711 | 1.32 | 127.5 |
| run 2 DeepSeek | 340 | 1,230 | 2.22 | 127.5 |

- These runs started at headroom 0.92 to 1.05 and cap 1,420 to 1,555 MHz, directly after the first warm-up; they are the hottest
  runs of each block, so they may overstate the no-wait transient.
- Against that, pooled over both sessions, Llama-2's decode read follows the MB missing at run start: `dec_read = −1,891 + 2.94 ×
  missing`, r = 0.81, n = 21; runs missing at most 1,300 MB median 2.8 tok/s, the others 1.4 (*estimated*, session confounded).
  DeepSeek r = 0.45, Yi r = 0.51 (fit §13). Within a session the correlation with the wait loss is 0.48 to 0.78 on Yi and
  DeepSeek run 1, and −0.25 to −0.07 on Llama-2 and DeepSeek run 2 (fit §4).
- Reading (judgement): Yi (3,318 MiB) has slack on this phone and loses only through the wait. Llama-2 (3,649 MiB) is at the edge:
  it nearly fits in run 2's state and not in run 1's. DeepSeek (3,815 MiB) does not fit at the start of a run in either session
  and has to squeeze the rest of the system during each run.

### 1.4 Why a small shortfall costs gigabytes (hypothesis, not measured)

- A decode reads the whole file once per token in a fixed order: a cyclic scan. Least-recently-used eviction is the worst policy
  for a cyclic scan: the page it evicts is the one needed soonest. With a shortfall of S MB the best possible policy re-reads S MB
  per token (evict what was just used); strict LRU re-reads the whole file per token.
- Observed in the transient tokens: about 720 MB per token on Llama-2 run 1 (4,326 MB over 6 tokens), 20 % of the file per token
  (*device*), while the file is fully resident a few seconds later. So the hole "travels ahead" of the compute.
- The trigger inside a run, without a wait, is unknown. Candidate: the run's own anonymous memory. The app's `RssAnon` grows from
  a median 98 to 112 MB before a run to 143 to 147 MB after it (*device*), and with `VOLLIE_KV_DONTNEED=1` the used part of the KV
  buffer is faulted in again at every run: about 7 / 58 / 54 MB for 218 of 512 positions (*estimated*). The two subjects with a
  large KV buffer are the two with the no-wait transient.
- The end of the transient after about 15 s fits lmkd's thrashing rule (kills when working-set refaults exceed a share of the file
  cache; source: AOSP lmkd page), or the kernel finding swap slots. No lmkd or vmstat line is in the reports; this is a guess.

### 1.5 Where the evicted pages went (*estimated* from *device* meminfo strings and `zram0/mm_stat`; fit §5, §11)

Medians per gated wait, previous run end to this run start (MB):

| | run 1 Yi | run 1 Llama-2 | run 1 DeepSeek | run 2 Yi | run 2 Llama-2 | run 2 DeepSeek |
|---|---|---|---|---|---|---|
| model pages lost in the wait (`wait_lost_mb`) | 1,563 | 3,044 | 2,632 | 1,193 | 1,219 | 1,875 |
| lost at the 45 s pass / at the 90 s pass | 0.54 | 0.94 | 0.88 | 0.51 | 0.75 | 0.79 |
| net loss after the hold | 1,155 | 2,751 | 2,339 | 1,275 | 1,060 | 1,580 |
| fall of `Cached` | 208 | 1,106 | 998 | 480 | 342 | 629 |
| other files grown in the cache (net loss − fall of `Cached`) | 778 | 1,616 | 1,168 | 826 | 706 | 1,032 |
| fall of `MemAvailable` | 223 | 1,225 | 1,252 | 382 | 406 | 652 |
| rise of `SwapFree` (memory swapped back in from zram) | 270 | 526 | 571 | 421 | 432 | 444 |
| pages of the model unmapped from the app (RssFile) | 2,599 | 3,241 | 3,380 | 1,680 | 2,611 | 2,989 |

- **zram is full at every run end:** `SwapFree` at first chunk has a median of 0 to 192 MB and zram's original data rises from
  3.43-3.82 GB before a run to 3.97-4.09 GB after it; zram itself holds 0.88-0.99 GB of RAM before and 1.04-1.17 GB after
  (*device*). So each run pushes 0.3 to 0.6 GB of other processes' anonymous memory into zram until no slot is free.
- **With no free swap, Linux 5.4 scans file pages only** (`get_scan_count`: no swap pages → `SCAN_FILE`; source: vmscan.c v5.4).
  At a run end `Cached` is 3.5 to 4.05 GB and the model is 3.3 to 3.76 GB of it (median share 0.96, range 0.86 to 1.0): other file cache is a median
  224 / 103 / 139 MB (*estimated*). The model is the only thing left to evict.
- **In the wait the rest of the system comes back:** 0.3 to 0.6 GB of anonymous memory out of zram, and 0.7 to 1.6 GB of other
  files into the cache (the code and data of processes that were squeezed during the run). Which processes: not in the data.
- "Page cache reclaim, zram pressure, or other apps": all three, as one loop. zram pressure makes the reclaim file-only; the
  reclaim takes the model; other apps' memory is what refills the space. The deep-sleeping list was on in both sessions.
- Phone ceiling (*device*): `Cached` never exceeded 4,074 MB and `MemAvailable` 4,147 MB in 78 runs. A 3,815 MiB file plus 128 MiB
  of KV plus the app's 0.2 to 0.3 GB of anonymous memory is at that ceiling.

### 1.6 The hold does not do what its rule says (*device*, source)

- Linux 5.4 `force_page_cache_readahead`: `max_pages = max(bdi->io_pages, ra->ra_pages); nr_to_read = min(nr_to_read, max_pages)`.
  `posix_fadvise(WILLNEED)`, `readahead()` and `madvise(MADV_WILLNEED)` on a file mapping all end there (sources: readahead.c and
  madvise.c at v5.4). The phone runs 5.4.274-qgki; the vendor tree was not read.
- Per pass (267 passes, fit §6): where the hold advised 8 MB or more per call it read a median 374 KB per call; 2 to 4 MB per
  call → 215 KB; the highest pass average is 1,001 KB per call. Passes with many small calls recovered the most (DeepSeek run 1
  rep 8: 45,471 calls, 2,329 MB back; Llama-2 rep 5: 800 calls, 488 MB back).
- Result: runs started with a median 54 % of the wanted MB (the wanted set is what was resident at the previous run end); stop reason `stall` 44 times, `rounds` 22 times; median 4.0 s spent
  after the gate.
- The same cap may explain campaign 1's "`GGML_DENSE_WILLNEED`: no window-1 effect" (R33: one advice over 562.5 MB), while
  `GGML_EXPERT_IO=1` worked (6.1 → 11.8 tok/s, *device*) because one expert's rows are below the cap. Not checked.

## 2. What campaigns 1 and 2 learned, and what transfers

| lesson (source) | state in R73 | transfers to a 3.3 to 3.8 GiB dense file? |
|---|---|---|
| Residency and heat decide speed, not kernels (c2 R55 to R58, *device*) | seen again | yes, more strongly: the transient is 34 to 73 % of decode time in run 1 |
| Hold: fadvise read-back in the wait, +4.7 / +5.3 tok/s on OLMoE / Granite (R60, *device*); cheap hold started runs at 93 to 94 % (R62) | on, r23's cheap rule | **partly.** Here it restores 54 % (median). Campaign 2's lost ranges were expert slices (small calls); a dense file loses long runs and each call is capped (§1.6) |
| Touch: a little-core helper reads one byte per page through the mapping every 12 s of the wait; MB missing at run start 0 against 1,756 (OLMoE) and 0 against 867 (Granite); +1.43 ± 0.94 and +0.76 ± 0.71 tok/s (R68 session B, *device*) | **off** (R73 was the stock arm; the knob is in kit r40) | **the first thing to test.** It held a 2.9 GB set. Here the set is 3.3 to 3.8 GB, 0.4 to 0.9 GB above anything it has held; campaign 2's set failed twice at 2,894 of 2,980 MB (R68 A6) |
| Exec mapping keeps referenced file pages on the active list (R67; vmscan.c: `VM_EXEC` pages are activated on first use and stay active while referenced) | on (`r-xs`) | yes, but it protects only pages referenced since the last scan: nothing references the model in a wait unless the touch runs |
| Internal model copy (exec mapping is refused on external storage, R67) | on | yes, done |
| Deep-sleeping list (R66, R68: 27.25 against 25.47 tok/s list on / off) | on | yes, as a bench condition; it did not prevent 0.7 to 1.6 GB of other file cache returning per wait |
| Warm start (R70's claim) | cool start not met either time | the first warm-up of each block is a load; the claim format must say which runs count |
| `mlock`: limit 64 MiB (*device*, r22 and r40), crumb (memo-21, memo-24) | not used | 64 MiB is 1.7 to 1.9 % of the file: no |
| `MAP_POPULATE` / pre-faulting a set larger than the cache: "0 to negative" (c1 05_compute_less §6) | not used | no: one ordered read is what the prefill already does, and the early part is evicted again |
| KV clear by `MADV_DONTNEED` (R66; OLMoE's KV was 285 MB, 15 MB used) | on | **differs.** Here n_ctx is 512 and 43 % of the KV is used: the clear releases and refaults 54 to 58 MB per run on Llama-2 and DeepSeek |
| Major faults of a gated run are mostly zram swap-ins, microseconds each (memo-23, memo-24) | seen again (17,167 faults, 3 MB read) | yes: count bytes read, not faults |
| Plateau gate: shorter wait, 153 to 232 MB less lost, speed not shown (R63) | r16 gate used | yes, the wait length matters more here: 13 to 61 MB lost per second in the first 45 s |
| Four threads lost to three (c1 R18, c2 R62) | R73 ran 4 threads on cpus 4-7 | not a residency item; noted for the lead |
| Read-ahead guess (`GGML_EXPERT_IO` 4): small (R55 7.51 against 7.20) | not applicable (no experts) | the dense analogue is §3 L7 |
| Page cache held by the phone: about 2.1 GB (c1), at most 2.39 GB (R56) | here up to 4.07 GB `Cached` | the ceiling is higher than campaign 1 assumed, because the run squeezes everything else into zram |

## 3. Levers, priced (*estimated*)

Model: `tok/s = 32,000 / (32 × clean + (1 − f) × transient)` with each session's clean token and median transient (§1.2);
f = the share of the transient a lever removes, a judgement band per lever and subject (fit §14). "Now" by this model: 4.06 / 1.28
/ 1.42 (run 1) and 5.30 / 3.06 / 1.49 (run 2); the measured medians of the void runs are 3.90 / 1.24 / 1.37 and 5.09 / 2.94 / 1.44.
The ms column is the change per token averaged over 32 tokens. No lever changes the clean token, and none adds model bytes
unless stated.

| # | lever | arm | bytes | f (Yi / Llama-2 / DeepSeek) | run 1 state, tok/s | run 2 state, tok/s | ms per token (run 1) |
|---|---|---|---|---|---|---|---|
| L1 | Touch through the exec mapping in the wait (patch 0012 as built; period 12 s, then try 4 s) | A | 0 | 0.7-1.0 / 0.3-0.9 / 0-0.5 | 5.4-6.3 / 1.6-3.8 / 1.4-2.2 | 5.4 / 3.4-4.5 / 1.5-2.3 | −61..−88 / −172..−517 / 0..−250 |
| L2 | Settle passes: after the prefill, touch the file in layer order on the pool threads until one pass takes fewer than N major faults or B seconds, then emit token 1 | A | 0 | 0.6-0.95 each | 5.2-6.1 / 2.3-4.2 / 2.5-4.3 | 5.4 / 3.9-4.6 / 2.5-4.3 | −53..−83 / −345..−546 / −300..−475 |
| L3 | Hold with advice in chunks at or below the per-call cap (128 KB per call) | A | 0 | 0.2-0.6 / 0.1-0.5 / 0-0.2 | 4.4-5.2 / 1.4-2.0 / 1.4-1.7 | 5.3-5.4 / 3.2-3.7 / 1.5-1.7 | −18..−53 / −57..−287 / 0..−100 |
| L4 | `mlock` within 64 MiB (67,108,864 B, *device*) | A | 0 (pins 64 MiB) | 0-0.02 | 4.1 / 1.3 / 1.4 | 5.3 / 3.1 / 1.5 | 0..−2 / 0..−11 / 0..−10 |
| L5 | Smaller and steadier app footprint: KV kept (metadata-only clear) instead of released and refaulted | A | −7 / −58 / −54 MB of faults per run | 0 / 0-0.5 / 0-0.5 | 4.1 / 1.3-2.0 / 1.4-2.2 | 5.3 / 3.1-3.7 / 1.5-2.3 | 0 / 0..−287 / 0..−250 |
| L6 | Shorter rest (45 s instead of 90 s) | protocol (lead and owner) | 0 | 0.2-0.5 / 0.05-0.25 / 0-0.2 | 4.4-4.9 / 1.3-1.6 / 1.4-1.7 | 5.3-5.4 / 3.1-3.4 / 1.5-1.7 | −18..−44 / −29..−144 / 0..−100 |
| L7 | Layer-ahead read in the decode: a little-core helper advises layer L+1 (chunked) while L computes, only while the token is faulting | A | 0 | 0-0.3 each | 4.1-4.5 / 1.3-1.6 / 1.4-1.8 | 5.3 / 3.1-3.4 / 1.5-1.9 | 0..−26 / 0..−172 / 0..−150 |
| L8 | Ring-aware eviction: while a token is faulting, `MADV_PAGEOUT` (or `MADV_COLD`) the layer just finished, so the kernel frees pages behind the compute and not ahead of it; with L7 | A | 0 | 0-0.5 / 0.3-0.85 / 0.3-0.85 | 4.1-4.9 / 1.6-3.4 / 1.8-3.6 | 5.3-5.4 / 3.4-4.4 / 1.9-3.6 | 0..−44 / −172..−488 / −150..−425 |
| L9 | A′ copies as a residency effect: head and `down` become anonymous memory (1.03 / 0.92 / 1.10 GB), their mapped source released | A′ | +1.03 / +0.92 / +1.10 GB anonymous, −same mapped | not priced | not priced | not priced | not priced |
| L10 | The whole body in anonymous or pinned memory (`use_mmap` off, or a pinned buffer) | **neither: owner decision** | +3.3 / +3.6 / +3.8 GB anonymous, −same cache | 0.9-1.0 each | 6.0-6.3 / 3.8-4.8 / 3.9-4.9 | 5.4 / 4.5-4.7 / 3.9-4.7 | −79..−88 / −517..−575 / −450..−500 |

Notes per lever:

- **L1 touch.** Evidence: campaign 2, 0 MB missing at run start on a 2.9 GB set (*device*, R68). Cost: one byte per page of 850,000
  to 975,000 pages per pass; a pass over resident pages is about 0.1 to 0.3 s of one A55 (*estimated*, not measured here), under
  3 % of one little core at 12 s. Decode cost 0 (the helper stops before the run). Why the band is wide on Llama-2 and DeepSeek:
  §1.3; if the no-wait transient is real, the touch removes only the wait's share. Side effect to record: holding 3.3 to 3.8 GB
  hot for 60 to 90 s keeps the rest of the phone squeezed (zram full, other apps' file pages gone) for that time.
- **L2 settle.** It does not make the reply arrive sooner; it moves the transient from the counted decode into TTFT. TTFT today:
  20 to 32 s (Yi), 36 to 43 s (Llama-2), 25 to 34 s (DeepSeek) (*device*); expect +0 to +3 / +3 to +15 / +3 to +15 s
  (*estimated*: the transient may be time-bound at about 15 s, §1.1). A touch pass over a resident file is about 0.1 s on four
  threads (*estimated*), so the passes cost little once the file is in. **The lead should decide whether a number obtained this
  way is reported as the decode rate, and TTFT must be printed beside it.** Campaign 2's hold and touch in the gate wait were the
  same kind of move.
- **L3 hold fix.** Read rate seen in hold passes: about 0.4 GB/s (1,293 MB between the 92 s and 95 s passes, *device*), so 8 s
  restores at most about 3.2 GB (*estimated*). It shortens the prefill's re-read (1.5 to 3.1 GB at 2 to 3 ms per MB = 3 to 9 s of
  TTFT), and helps the decode only as far as the start shortfall drives it (§1.3). With L1 on it has little left to do; it is the
  fallback if the touch cannot hold the set.
- **L4 `mlock`.** Upper bound: 64 MiB × 2.5 ms per MB = 160 ms per run = 5 ms per token over 32. Better target than the model: the
  used KV rows (7 / 58 / 54 MB), so that the wait cannot swap them out; priced inside L5.
- **L5 footprint.** The app's anonymous memory is about 175 to 310 MB (RSS + swap, *device* smaps and meminfo). Reserves at load
  (*device*, load lines): KV 17.0 / 136.0 / 127.5 MiB; compute buffer 165.6 / 105.1 / 240.6 MiB. The compute reserve is about
  n_batch × n_vocab × 4 B plus 31 to 40 MiB (512 × 64,000 / 32,000 / 102,400 × 4 B = 131 / 66 / 210 MB, *estimated*); most of it
  is never touched, so a smaller n_batch saves address space, not RAM. The item with a mechanism is the KV: do not release and
  refault it per run. Upstream has `llama_memory_clear(mem, false)` (metadata only); llamadart passes `true` (memo-24). Whether
  the clear can be skipped bit-identically is Tom's check. The band's upper end assumes §1.4's trigger hypothesis.
- **L6 shorter rest.** 45 s loses 51 to 94 % of what 90 s loses (§1.5). Below 45 s there is no measurement; at the first-45-s rates
  (13 to 61 MB/s) a 15 s rest would lose 0.2 to 0.9 GB (*estimated*, linear). Cost in heat: headroom at 15 s is 0.91 to 0.94
  (median) against 0.75 to 0.82 at 90 s; the decode clock is at 1,555 MHz for 61 to 100 % of decode seconds anyway (§4).
- **L7 layer-ahead read.** Flash is the limit in both cases: compute threads fault at 333 to 509 MB/s (§1.2); the hold's
  background reads ran at about 0.4 GB/s. A gain needs the flash to give more at higher queue depth, which is not measured on
  this phone (test T4). Campaign 2's read-ahead guess was worth 0.3 tok/s (R55).
- **L8 ring-aware eviction.** New idea, no evidence yet. If §1.4 is right, the cost per transient token falls from about 720 MB to
  about one layer (104 to 127 MB, the file over 32 or 30 layers): 0.25 to 0.4 s instead of 1.6 to 6.7 s. If the kernel ignores
  the hint, or the hole is not what travels, the effect is 0 or negative. Linux 5.4 has both advices (source: madvise.c v5.4);
  campaign 1's `GGML_REPACK_RELEASE` already calls `MADV_PAGEOUT` on this phone. Bit-identical by construction.
- **L9 A′.** With zram full, anonymous memory is not reclaimed (§1.5), so 28 to 31 % of the bytes read per token would be immune
  to the wait, and the mapped rest (2.3 / 2.7 / 2.7 GB) is the size campaign 2's touch held. Conditions: the mapped source of
  the copies must be released (else demand grows by about 1 GB and nothing fits), and when zram has room the copies are swapped
  out (quantized weights do not compress; swap-in 3.5 to 6 µs per page, memo-24). CAMPAIGN.md's rule applies: A′ is compared with
  a stock measured with the same copies resident.
- **L10** is listed because it is the direct fix and because Ebony's campaign-2 note has a pinned-buffer route. It copies the
  body, so it is outside A and A′.
- **Not levers:** `MADV_SEQUENTIAL` on the mapping (Linux does not count references through a sequential-read mapping, so pages
  would be reclaimed sooner; from memory of rmap.c, not fetched in this round); `MADV_RANDOM` (lost in campaign 1); `MAP_POPULATE`
  (§2).

## 4. The gate

### 4.1 What the data say (*device*; fit §7, §8)

- Idle baseline, 30 s before any load: 0.903 → 0.768 (run 1), 0.910 → 0.747 (run 2), still falling at 30 s.
- 66 gated waits: no poll below 0.65. Lowest poll of a wait: 0.683 to 0.849 (median 0.735) in run 1; 0.739 to 0.888 (median 0.804)
  in run 2.
- Median headroom at 0 / 15 / 30 / 45 / 60 / 90 s: 0.94 / 0.91 / 0.83 / 0.78 / 0.76 / 0.75 (run 1); 0.96 / 0.94 / 0.86 / 0.83 / 0.82
  / 0.82 (run 2). The wait is within 0.03 of its minimum after a median 51 s (run 1) and 40 s (run 2); 90th percentile 71 and 51 s.
- Cap read at the end of the wait: uncapped (2,419 / 2,841) in 21 of 33 waits in run 1 and 6 of 33 in run 2. Headroom of the
  uncapped waits 0.68 to 0.79, of the 1,555 waits 0.75 to 0.89: the two overlap between 0.75 and 0.79.
- **The cap at the gate does not survive the prefill.** Inside the decode window the policy-4 cap is 1,555 MHz for 61 to 100 % of
  the seconds on Llama-2 and DeepSeek in both sessions and on Yi in run 2 (73 %); only Yi in run 1 sat mostly at 1,785 (52 %).
  The prefill runs 20 to 43 s at four threads before the first counted token.
- Clean token against cap, Yi: 159 ms at 1,881 MHz (run 1), 185 ms at 1,555 (run 2) (*device*, one run each).

### 4.2 Proposal

**A declared fixed rest, with a validity line the phone can meet, and comparability guarded where the speed is set.**

1. **Rest:** 60 s after each run, fixed, with the touch (L1) running if it is in the arm. No early exit, so every run of every arm
   has the same wait and the same exposure to page loss.
2. **Valid run:** charger out before and after; at least one headroom poll at or below **0.90** during the rest; power saving off.
   A run that fails is void as now.
3. **Comparability guard:** the report gives, per run, the share of decode seconds at each policy-4 cap (from `clk_1hz`), and
   `dec_read_mb`, `wait_lost_mb`, MB resident at start. A claim is read on runs whose decode cap never falls below 1,555 MHz
   (65 of 66 gated runs here); the pre-registration predicts at the 1,555 state, and a session where more than half of the decode
   seconds are above 1,555 is reported as a different cap class, not pooled. Any A/B inside a session stays ABBA.
4. **Idle baseline:** recorded, not a condition; a session whose 30 s baseline ends above 0.85 is flagged warm.

Pass probability per run (*estimated* from *device* counts):

| rule | run 1 | run 2 | estimate per run |
|---|---|---|---|
| r16: below 0.65 within 90 s | 0 / 33 | 0 / 33 | about 0 |
| below 0.75 within 60 s | 15 / 33 | 1 / 33 | 0.03 to 0.45 |
| below 0.85 within 60 s | 30 / 33 | 30 / 33 | about 0.9 |
| **at or below 0.90 within 60 s (proposed)** | 33 / 33 | 33 / 33 | **about 0.95** (66 of 66; with the touch adding a little heat, judgement 0.9 to 0.97) |
| below 0.90 within 45 s | 30 / 33 | 31 / 33 | about 0.92 |
| decode cap never below 1,555 MHz | 32 / 33 | 33 / 33 | about 0.97 |

At 0.9 per run, at least 6 valid of 10 has probability above 0.99 (*estimated*, binomial).

How it guards comparability, and what it gives up:
- The r16 line's purpose was "same heat at the start". On these models the prefill resets the heat before the counted decode, so
  a start line cannot deliver that; the decode-window cap can, and it is measured.
- The 0.90 line only excludes an abnormally hot phone. It is weak by design; the cap class does the work.
- A fixed rest makes page loss equal across runs and arms, which the plateau rule (early exit) does not.
- Not guarded: the phone's memory state between sessions (run 1 against run 2 differ by a factor of 2.4 on Llama-2). The report
  must carry `avail`, `SwapFree` and zram at each run start; two sessions remain the minimum for a level.
- Alternative for the lead: 45 s (less loss, pass about 0.92) or 90 s as before (pass about 0.97 at the 0.90 line).

## 5. Limits of this file

- Two sessions on one day, one phone; every fit is in-sample with n = 10 or 11. Run 1 and run 2 differ in memory state, and I
  did not model that difference.
- `/proc/vmstat`, PSI and `read_ahead_kb` are unreadable from the app, so §1.4 and §1.5 rest on meminfo, zram and smaps only.
- The f bands in §3 are judgement. L8 and the KV trigger of L5 are hypotheses with no measurement behind them.
- The kernel quotes are from upstream v5.4; Samsung's 5.4.274-qgki tree was not read.
- I did not search for new work on Android page-cache behaviour beyond the sources below; Ebony covers the frontier.

## 6. Sources

- Linux v5.4 `mm/readahead.c` (`force_page_cache_readahead`, `ksys_readahead`): https://raw.githubusercontent.com/torvalds/linux/v5.4/mm/readahead.c
- Linux v5.4 `mm/madvise.c` (`madvise_willneed` calls `vfs_fadvise`; `MADV_COLD` and `MADV_PAGEOUT` exist): https://raw.githubusercontent.com/torvalds/linux/v5.4/mm/madvise.c
- Linux v5.4 `mm/vmscan.c` (`page_check_references` and `shrink_active_list` on `VM_EXEC`; `get_scan_count` → `SCAN_FILE` without swap): https://raw.githubusercontent.com/torvalds/linux/v5.4/mm/vmscan.c
- AOSP, the low memory killer daemon (`ro.lmk.thrashing_limit`: refaults as a percentage of the file cache): https://source.android.com/docs/core/perf/lmkd
- Repository: campaign 2 `reports/README.md` (R60, R62, R63, R66, R67, R68, R70), memo-21, memo-23, memo-24, memo-31;
  `docs/runtime-knobs.md`; campaign 1 `reports/05_compute_less.md`.

## 7. Test list (for Tom; each with its kill line)

| # | test | where | what it settles | kill line |
|---|---|---|---|---|
| T1 | **Touch on against off**, kit r40's existing factor (`VOLLIE_TOUCH=1`, `VOLLIE_TOUCH_S=12`), ABBA quads per subject, fixed rest | device | L1 on a 3.3 to 3.8 GB set | kill for a subject if MB missing at run start falls by less than half, or if `dec_read_mb` does not fall (median, 4 quads) |
| T2 | **Hold chunking**: advice in 128 KB calls; host unit check that the range list is covered; device rider in T1's off arm | host, then device | §1.6 and L3 | kill if MB read per pass does not at least double at equal advised MB, or the start share stays below 0.8 with 8 s |
| T3 | **Per-token residency trace** in the profiled run: per token, `getrusage` inblock and major faults (already there) plus one `mincore` count per 8 tokens and meminfo; and a profiled run with no wait | device (rider) | whether the transient is time-bound; the no-wait transient of §1.3 away from the hot warm-up | no kill; it is an instrument. Drop it if one `mincore` costs more than 100 ms inside the window (r40's `res_before` took up to 210 ms outside it) |
| T4 | **Flash rate probe**: read a cold 1 GB range by (a) page touches on 4 threads, (b) chunked advice from one thread, (c) `pread` on 2 threads; MB/s each | device (rider, before the block) | whether L7 can beat fault-driven reads | kill L7 if (b) and (c) are below 1.3 × (a) |
| T5 | **KV kept**: A/B `VOLLIE_KV_DONTNEED=1` against a metadata-only clear; host identity first (greedy text and per-chunk PPL at `-b 512` and `-ub 1`) | host, then device | L5 and the trigger hypothesis of §1.4 | kill on any identity difference; kill on device if `dec_read_mb` of no-wait runs does not fall on Llama-2 and DeepSeek |
| T6 | **Settle passes** behind a knob (N = 200 major faults per pass, B = 10 s), TTFT and pass count logged | host identity, then device | L2 | kill if the transient is not reduced by half on DeepSeek, or TTFT grows by more than 20 s |
| T7 | **Ring-aware eviction** behind a knob, only after T3 shows a travelling hole; `MADV_COLD` first, `MADV_PAGEOUT` second | device | L8 | kill if the read per transient token does not fall below 300 MB on either Llama-2 or DeepSeek, or if clean tokens slow by more than 2 ms |
| T8 | **Gate rehearsal**: the proposed rest and validity line in the same kit | device | §4.2 | the proposal is wrong if more than 2 of 10 runs per subject are void |

Bit-identity: T1 to T4 and T6 to T8 change no numerics (advice, touches and timing only); T5 needs the identity check. All knobs off
by default. Each device item needs its own pre-registration and the owner's permission (device rounds are held).

## 8. Try list (cheap)

1. Turn the existing touch on in R73's arm for one unscored block, period 12 s then 4 s, and read MB missing at run start.
2. Advise in 128 KB calls in the hold (a one-line loop change), same kit.
3. Leave `tok_embd` out of the hold's and the touch's wanted set (it is 2 rows per token at most; about 147 / 74 / 236 MB by
   n_vocab × n_embd × 4.5 bits, *estimated*, to be confirmed from the GGUF headers).
4. Log zram `mm_stat` and meminfo at first chunk and at 1 Hz in the rest (both are readable; vmstat is not).
5. Record at each run start which processes exist (count of `/proc/<pid>` readable, or `ActivityManager.getRunningAppProcesses`
   for the app's own view) to see whether an lmkd kill ends the transient.
6. One block with 3 threads on cpus 4 to 6: campaigns 1 and 2 found 3 better than 4; fewer faulting threads may also change the
   transient.
7. A 15 s and a 30 s rest in an unscored block, to measure the loss curve below 45 s.

## 9. Next questions (ranked; input to the lead's plan)

1. Does the touch hold 3.3 to 3.8 GB through a 60 s rest on this phone, and what does it do to the rest of the system (T1)?
2. Is the transient time-bound (about 15 s) or pass-bound, and does it occur without a wait away from the hot warm-up (T3)?
   This decides between L2 (settle) and L8 (ring-aware eviction).
3. Is the per-run anonymous growth (KV refault) the in-run trigger on Llama-2 and DeepSeek (T5)?
4. Does the owner accept a decode rate whose transient was moved into TTFT (L2), with TTFT printed beside it?
5. Is an anonymous or pinned body (L10) worth an owner decision, given that the best case is the clean token (4.7 to 6.3 tok/s)
   and the goal is 12?
6. What is A′'s residency balance (L9): do head and `down` as anonymous memory make the mapped rest holdable, or does the extra
   anonymous memory cost more than it saves?
7. Why did run 1 and run 2 differ by 2.4 times on Llama-2 with the same kit (memory state at session start: `SwapFree` 557
   against 820 MB, `avail` 2,008 against 1,900 MB)?
