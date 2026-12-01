# Memo-14 work: residency of a plain-mapped dense file, outside knowledge and new ideas (Ebony)

Agent model: claude-fable-5-2. Date 2026-12-01. Author: Ebony (research). **Nothing here ran on a phone.**
Labels: *device* = read by me from the two R73 JSONs (`reports/device/vollie-research-r40-2026-12-01T1426.json` = run 1,
`...T1759.json` = run 2) with my own short code; *host* = read on the laptop (kernel source text, no speed);
*estimated* = arithmetic; *judgement* = my opinion. Web sources carry their date and how deep I read them.
Arms: **A** = no copy of model bytes; **A′** = only head / `down` copies; **owner** = needs a new owner decision.

## 0. Summary

1. **The loss is a capacity seesaw, not a policy accident** (*device*, my reading; Bonnie decomposes it properly).
   At run end the model is fully resident (3,320 to 3,333 / 3,746 to 3,754, once 3,282 / 3,723 to 3,763 MB) only because every
   other file page on the phone was squeezed out: system `cached` at run end is 3.39 to 4.05 GB, so the non-model
   cache is about 0 to 0.5 GB, and zram is full (`swapfree` 0 to 0.2 GB in most runs). In the 90 s wait the rest
   of the system takes back 0.7 to 2.0 GB of file cache and 0.1 to 0.9 GB of swap. That is the 0.7 to 3.5 GB the
   model loses. Kernel 5.4 source (*host*): with no free swap, reclaim scans file pages only.
2. **The hold as built cannot recover what was lost.** Kernel 5.4 caps one `fadvise`/`madvise(WILLNEED)`/
   `readahead()` call at max(`io_pages`, `ra_pages`) and silently drops the rest (*host*, source). The kit sends one
   call per lost range (2 to 30 MB each); over 135 post-gate passes the I/O per call never exceeded 0.61 MB
   (*device*). Fix: chunk the advice or recover by touching. Arm A, bit-identical.
3. **Top levers** (all bit-identical): touch in the wait at a short period, on the exec mapping (A); chunked or
   touch-based recover before the timed decode (A); a prefetch thread one layer ahead in decode (A); the two A′
   copies placed in pinned buffers (A′); a helper-process `mlock` farm (A by the copy rule, owner should see it);
   whole-body pinned copy or anon copy (owner).
4. **Yi may be holdable; Llama-2 and DeepSeek are at the ceiling** (*judgement* from *device*): want 3.75 GB against
   a largest observed `cached` of 4.05 GB with zram full. A soft pin there only moves the thrash to the system.
5. **Gate:** replace the absolute 0.65 line with a state gate (cap restored + headroom plateau + residency),
   classes instead of voids, or a declared fixed rest. Section 5.
6. Bonnie's `bonnie-residency.md` did not exist when I finished; step 5 of the brief is skipped (section 6).

## 1. What the two JSONs say (my reading; all *device* unless labelled)

Session facts: kernel `5.4.274-qgki`, build `AP3A.240905.015.A2` (Android 15); `memlock_rlimit` soft = hard =
67,108,864 (64 MiB); `thp` and `read_ahead_kb` empty (not readable by the app); `/proc/vmstat`, `/proc/stat` and PSI
not readable (errno 13 or empty); the app's cgroup line shows `memory:/` (root memcg, so no per-app memory
protection) and `cpuset:/top-app`. `VOLLIE_TOUCH` was **not** set in R73 (`touch_begin.rc = -1`); `VOLLIE_EXEC_MAP=1`
was (mapping `r-xs`).

| quantity | Yi | Llama-2 | DeepSeek |
|---|---|---|---|
| `want_mb` (resident at previous run end) | 3,320 to 3,333 | 3,282 to 3,754 | 3,723 to 3,763 |
| system `cached` at run end, run 1 / run 2 (MB) | 3,386 to 3,643 / 3,474 to 3,859 | 3,742 to 4,053 / 3,736 to 3,971 | 3,698 to 4,036 / 3,723 to 3,980 |
| `cached` minus model resident, at run end (MB) | 56 to 527 | -16 to 497 | -63 to 274 |
| the same at the next run start, after the wait (MB) | 817 to 1,787 | 699 to 1,982 | 706 to 2,039 |
| model `Rss` (smaps) at run start (MB) | 0 to 2,371 | 0 to 2,099 | 0 to 2,108 |
| model in cache (mincore) at run start (MB) | 841 to 2,672 | 545 to 2,950 | 816 to 2,804 |

- zram: `orig_data` 3.3 to 4.3 GB held in 0.83 to 1.22 GB of RAM; it tops out near 4.29 GB with `swapfree` 0.
  After each wait `swapfree` is 0.08 to 0.96 GB: the system swapped some of its anon back in.
- `Rss` at run start is often far below mincore, several times exactly 0 to 5 MB with 1.3 to 2.1 GB still in
  cache. So nearly every page the model had mapped was unmapped in the wait; what mincore still sees is largely
  what the hold read back (unmapped, on the inactive list). Either plain LRU reclaim removed all of it, or a
  process-targeted reclaim did (see T1). One outside report of the same picture on another phone: "the app dropped
  from 3.5 GiB to 3.5 MiB within about 5 s of a reply" (BigMoeOnEdge `docs/android-memory.md`, Android 16, kernel
  6.12, one device, undated, newest measurement 2026-07-21; read through a fetch summary).
- Faults: 108 to 110 KB read per major fault (decode `inblock` bytes / decode `majflt`; *estimated* from *device*
  counters), so the read-around window is 128 KB. Cost: Yi run-1 position 4, 13,080 decode faults add about 5.7 s
  to a clean 5.3 s decode, 0.44 ms per fault; Llama-2 run-1 position 16, 825,818 faults in about 237 s, 0.29 ms per
  fault (*estimated*). That is 250 to 390 MB/s effective, against 1,399 MB/s (PCMark) and 1,658 MB/s (tool not
  named) published for this phone's UFS 3.1, nominal 2,100 MB/s (web search summaries, undated pages; not our
  measurement).
- Thrash inside the run: Llama-2 and DeepSeek read 1.6 to 10 GB during the 32-token decode in nearly every run-1 run
  (one run 89 GB), although the prefill had just touched every weight. Every model page is touched about five times
  per second there and is still evicted: the LRU cannot tell the model from the system's own live code when both are
  referenced and there is no third victim.
- Hold: `advised_mb` cumulative up to 11 GB per wait, `back_mb` about 0.5 to 0.9 GB, stop reason `stall` or `rounds`.

## 2. Android / kernel 5.4 facts (checked 2026-12-01)

Source text read from `android.googlesource.com/kernel/common`, branch `android11-5.4` (`mm/readahead.c`,
`mm/vmscan.c`) and `torvalds/linux` tag `v5.4` (`mm/madvise.c`, `mm/fadvise.c`, `mm/filemap.c`, `mm/mlock.c`,
`mm/khugepaged.c`, `mm/rmap.c`, `mman-common.h`). The phone's Samsung tree may differ; these are *host* readings.

| topic | fact | consequence |
|---|---|---|
| swap full | `get_scan_count()`: "If we have no swap space, do not bother scanning anon pages" → `SCAN_FILE` | with zram full, all reclaim falls on file pages, so on the model |
| exec mappings | `page_check_references()`: a referenced file page in a `VM_EXEC` mapping is activated on first use; `shrink_active_list()`: referenced exec file pages get "one more trip around the active list" | campaign 2's exec map works only together with a recent reference: an idle model in a 90 s wait has none. Touch supplies it |
| `MADV_SEQUENTIAL` | `page_referenced_one()` ignores the young bit for `VM_SEQ_READ` mappings | never set it on the model mapping |
| WILLNEED | `madvise(WILLNEED)` → `vfs_fadvise` → `force_page_cache_readahead()`: `nr_to_read = min(nr_to_read, max(bdi->io_pages, ra->ra_pages))` | one call reads at most about `max_sectors_kb` (unknown here; the data say ≤ about 0.6 MB); the rest of the range is dropped without an error. Pages arrive unmapped on the inactive list. Readahead allocations also fail fast under pressure |
| `MADV_POPULATE_READ` | not in 5.4 (`mman-common.h` ends at `MADV_PAGEOUT` = 21; the flag came in Linux 5.14) | `EINVAL` on this phone |
| `MAP_POPULATE`, `mlock`+`munlock` | fault every page synchronously and map it; no pin after `munlock` | a batch "populate" exists on 5.4; a touch loop does the same |
| mmap faults | read-around of `ra_pages` per major fault; stops entirely when `mmap_miss` > 100 | 128 KB per fault here, synchronous, on a compute thread |
| THP for files | 5.4 `hugepage_vma_check()` needs `VM_DENYWRITE` (set only by the exec loader) and `CONFIG_READ_ONLY_THP_FOR_FS` | `madvise(MADV_HUGEPAGE)` on the model mapping does nothing; `thp` is empty in the JSON |
| `mlock` | limit checked against `mm->locked_vm`, per process (`mm/mlock.c`); the phone's `RLIMIT_MEMLOCK` is 64 MiB hard (*device*) | 64 MiB per process, cannot be raised. AOSP's default is 64 KB and another phone reports 64 KB (BigMoeOnEdge), so 64 MiB is this build's value, not a rule |
| MGLRU | no `lru_gen` in `android11-5.4` `mm/vmscan.c` | classic two-list LRU on this phone |

Android side:
- **lmkd** only kills; it protects no pages. Defaults (AOSP README, version-dependent): PSI on, `thrashing_limit`
  100 on non-low-RAM devices, `swap_free_low_percentage` 20 (docs and README differ). Samsung's values are not
  readable by the app. Source: https://source.android.com/docs/core/perf/lmkd and the lmkd README on
  android.googlesource.com (search summary, read 2026-12-01).
- **Foreground service, `oom_score_adj`, `onTrimMemory`:** change kill order or notify only (same sources; the
  BigMoeOnEdge document says the same from a test). The kit already runs as top-app. No reclaim priority to gain.
- **App compaction** (`CachedAppOptimizer`, `process_madvise`): AOSP targets cached and system processes; nothing
  found for top apps or for Samsung's own reclaim (search summary). T1 looks for its signature in our data.
- **RAM Plus:** reported to set the zram target, storage swap disputed (SamMobile 2025-04-30, Android Authority;
  search summary). It is a user setting, so not a lever (COMMON_RULES 5); only a covariate to record.
- **Pinned buffers:** the BigMoeOnEdge document reports that pages of an `AHardwareBuffer` (dma-buf) are not
  reclaimed, need no capability, read at 1.00× the anon bandwidth, and are limited to 2,047 MiB per buffer
  (Android 16, kernel 6.12, one device, +17.9 % decode in one A/B, order effect not excluded). One unreviewed
  source; our phone uses ION on 5.4, so it must be probed (T5).
- **Phantom processes:** Android 12+ limits forked children to 32 over all apps and kills CPU-heavy ones
  (agnostic-apollo Android-Docs; search summary).

## 3. What other runtimes do (checked 2026-12-01)

| runtime / paper | what it does with weights | relevance for a dense file on 8 GB |
|---|---|---|
| llama.cpp upstream | mmap with `FADV_SEQUENTIAL`, `MAP_POPULATE` and one whole-file `MADV_WILLNEED` (mirrors of `llama-mmap.cpp`, search summary); `--mlock` fails silently at the rlimit. Direct I/O loading: PR #18012 (merged 2025-12-18), flag `--direct-io` PR #18166, off by default again PR #19109 (search summary; dates of the last two not confirmed) | the whole-file WILLNEED is capped by the kernel as in section 2. Direct I/O is a load path into anon buffers, so a full copy (owner) |
| FlexInfer (arXiv 2503.03777, 2025-03-04, EuroMLSys '25; read as HTML summary) | llama.cpp extension: I/O threads load tensors with direct I/O a window of 3 layers ahead, compute waits per layer; part of every layer kept in memory ("balanced locking"); FFN tensors kept first. Server with cgroup limits, storage not reported; mmap baseline 0.08 to 0.67 tok/s; 5.2 to 12.5× over mmap for 7B | closest published design to "prefetch the next layer during the current one". It targets memory far below the model; its numbers are not phone numbers |
| PowerInfer-2 (arXiv 2406.06282; search summary) | neuron-cluster pipeline, I/O thread overlapped with compute, cache with a fixed region for attention weights | needs activation sparsity, closed for our subjects (memo-11 bytes); the fixed region is the same idea as a pinned core |
| LLM in a Flash (arXiv 2312.11514, ACL 2024; search summary) | windowing and row-column bundling; "32 KiB or larger random reads across multiple threads" | sparsity-based, closed here; supports large parallel reads over small synchronous faults |
| MNN-LLM (arXiv 2506.10443, 2025-06-12; search summary) | DRAM-Flash hybrid: embeddings left on flash (about 15 % DRAM), KV overflow to flash with prefetch | our `want` already excludes the input embedding (file minus `want` = 146 / 72 / 238 MB, *device*), nothing more to take |
| ExecuTorch | `Module::LoadMode` `File`, `Mmap`, `MmapUseMlock`, `MmapUseMlockIgnoreErrors`; the Android LLM docs use `LOAD_MODE_MMAP` (source and docs via search summary) | "IgnoreErrors" exists because mlock fails on phones |
| MLC-LLM | weights in OpenCL buffers (about 3.9 GB for a 7B q4f16 build; search summary) | driver memory is not reclaimable: the pinned-copy route, on the GPU side |

Layer-ahead arithmetic (*estimated*): one token reads 3.3 to 3.8 GB of weights; flash gives at most about 1.4 to
1.7 GB/s. A model served from flash is below 0.5 tok/s whatever the prefetch does. Prefetch only pays for a
**deficit**: D GB missing per token costs D / 0.25 to 0.39 GB/s as synchronous faults today and about D / 1.0 to
1.4 GB/s with asynchronous large reads, three to four times less.

## 4. Ideas, with arms

Checked against `knowledge.md`, `docs/negative-results.md` and campaign 2's STATUS. Reopened items: **keep-warm**
was closed at R56 when the cache (2.39 GB) was below the working set (2.73 GB); **touch** then won in R68 and R70
with the exec map. For dense files the margin is again near zero, so R56's reason may return on Llama-2 and
DeepSeek; T2 is written to find that out, not assumed. `MMID_TOUCH` (R41, parked) touched ahead inside the decode;
E3 below differs by using asynchronous chunked advice on a helper thread, not synchronous touches.

| id | idea | arm | numerics | what it can give (*estimated* / *judgement*) |
|---|---|---|---|---|
| E1 | **Touch in the wait, short period** (`VOLLIE_TOUCH=1`, source = want, period 2 to 3 s for the first 20 s after a run, then 12 s). Keeps the young bit set so the exec rule keeps the pages active | A | bit-identical | removes the wait loss if the system gives way; cost about 0.1 to 0.3 s of one little core per pass (850 k to 960 k pages; Bonnie has campaign 2's *device* cost). Risk: the system's file pages thrash instead, or lmkd kills cached apps |
| E2 | **Recover that works:** replace the one-call-per-range `fadvise` by (a) calls of at most 128 KB, or (b) a synchronous touch pass in file order over the lost ranges (`src=all` of patch 0012), finished before the timed window | A | bit-identical | recovery limited by flash, about 1 GB/s, instead of about 0.1 GB/s seen (70 to 145 MB per 1.3 s pass, *device*); 2.6 GB in about 3 to 5 s. (b) also maps the pages, which (a) does not |
| E3 | **Layer-ahead prefetch in decode:** a helper thread on a little core issues chunked WILLNEED for layer L+1 while L computes; switched on per token only when the previous token had major faults | A | bit-identical | fault time ÷ 3 to 4 for a bounded deficit: Yi's 1.44 GB decode re-read, 2.76 → about 4.6 tok/s. Useless or harmful in full thrash (Llama-2 run 1) |
| E4 | **A′ copies in pinned buffers:** allocate the two allowed copies (head, `down`) in `AHardwareBuffer` blobs instead of anon | A′ | bit-identical for the placement | 1.03 / 0.92 / 1.10 GB cannot be taken; the mapped want falls to about 2.30 / 2.83 / 2.66 GB. Total memory unchanged, so it does not create capacity |
| E5 | **mlock farm:** helper processes each map a 64 MiB slice of the file and `mlock` it; locked page-cache pages are unevictable for every mapper. Children forked by the app are capped at 32 system-wide (2.0 GiB); declared service processes are not, but cost an app process each | A by the copy rule; owner should see it (it changes what the app is on the phone) | bit-identical | a hard pin with no copy. The phone must then find 2 to 3.8 GB elsewhere, by killing other apps |
| E6 | **In-process mlock of 64 MiB** | A | bit-identical | 1.7 to 1.9 % of the file; only useful as the probe of T4 |
| E7 | **Whole body in pinned buffers** (two blobs of at most 2,047 MiB) | owner | bit-identical | hard pin; this is `--no-mmap` with unreclaimable memory, the MLC / dma-buf route |
| E8 | **O_DIRECT (or plain read) into a private anon buffer** | owner (full copy) | bit-identical | soft pin: anon is unreclaimable only while zram is full; Q4 data barely compresses, so zram would fill and stop |
| E9 | **`killBackgroundProcesses` on cached apps** (normal permission) to free anon and zram | owner (COMMON_RULES 5: it acts on the user's other apps) | none | the only idea that raises the ceiling; up to about 1 GB (*judgement*: zram holds 0.83 to 1.22 GB) |
| E10 | **Shrink the app's own anon** | A | none | closed by arithmetic: app anon `Rss` 43 to 135 MB plus about 0.1 GB swapped (*device*) |
| E11 | `MADV_HUGEPAGE`, `MADV_POPULATE_READ`, foreground service, `MCL_ONFUTURE` | - | - | closed by section 2 |
| E12 | **Prefix reuse in the kit** (allowed by the owner 2026-11-24; off in r40 because llamadart re-ingests) | A | bit-identical if tokens are identical | removes the 20 to 43 s four-core prefill (*device* `ttft_ms`, gated runs) from every run: most of the heat per run, and the squeeze of the system during prefill. The decode then needs E2 before the timed window |

Order I would build: E2 (it is a defect), E1, E12, then E3. E4 only if an A′ lever is otherwise wanted.

## 5. A gate a dense session can pass

Facts (*device*): idle headroom before any load 0.903 → 0.768 and 0.91 → 0.747 over 30 s and still falling;
gate-wait minimum 0.68 to 0.85 (run 1) and 0.74 to 0.89 (run 2); the kit's plateau test (`gate.plateau`) becomes
true at 30 to 91 s, median about 56 s and 51 s; the big-core cap is still 1,555 MHz at run start in 11 of 33 (run
1) and 26 of 33 (run 2) gated runs after the full 90 s. So 0.65 is below this phone's idle floor in these
sessions, and heat builds over the session. `getThermalHeadroom` is a forecast normalised to 1.0 = severe
throttling (Android NDK thermal reference, read 2026-12-01 via search summary); its absolute level is not a
stable reference across sessions here.

**G-A, state gate (my recommendation).** Poll every 5 s, at least 30 s, at most 180 s. Start when all three hold:
1. cap restored: big-core `scaling_max_freq` equals `cpuinfo_max_freq` (the kit's `cap_before`);
2. headroom plateau: the existing `gate.plateau` test;
3. residency: model `Rss` (not only mincore) at least 0.98 of `want` after E1 / E2.

On timeout the run still runs and gets a class (`capped`, `no_plateau`, `not_resident`), not a void. The
pre-registration fixes beforehand: the claim median is over class-`ok` runs and needs at least 6 of 10; otherwise
"not measured in the gated state", and the all-runs median is reported as the sustained-state reading. Charger and
power-saving voids stay. Comparability is guarded by the quantities that set speed (clock cap, residency), not by a
proxy that cannot reach its line.

**G-B, declared fixed rest (fallback).** Rest 60 s with touch on, no gate. Start headroom, cap, battery
temperature and residency recorded per run; levers compared only by in-run ABBA (COMMON_RULES 8); the claim number
is named "sustained". It will be lower than a cool start, and that is what a second and third reply get.

**G-C, relative line (not recommended alone).** Line = session idle floor + 0.03. Run 1 would mostly pass
(0.768 + 0.03 against a plateau median of 0.758), run 2 mostly fail (0.747 + 0.03 against 0.82).

With E12, a run heats the phone for about 6 to 25 s of decode instead of that plus 20 to 43 s of prefill, which should move both the cap and the
plateau (*judgement*; T6 measures it).

## 6. Review of Bonnie's pricing

`bonnie-residency.md` did not exist in `memo-14-work/` when I finished (only `bonnie_runs.py`, `bonnie_fit.py`,
`bonnie_runs.tsv`). Skipped, as the brief says. Points I would check in it:
- whether the hold's stall is priced as memory pressure; the per-call kernel cap (section 2) is a second cause and
  changes the price of every `fadvise`-based lever;
- whether touch is priced with campaign 2's loss rates; here the system wants 0.7 to 2.0 GB back, and for Llama-2
  and DeepSeek the sum does not fit;
- whether ms per fault is taken per model; I get 0.29 to 0.44 ms and about 110 KB per fault.

## 7. Test list

Each test is a kit block without a speed claim unless stated; costs are *judgement*.

| id | test | cost | kill line / what closes it |
|---|---|---|---|
| T1 | **Loss curve in the wait.** Every 5 s of a 90 s wait, hold off: model `Rss`, mincore, and `/proc/meminfo` in full (Active/Inactive(file), Mapped, Shmem, SwapTotal, SwapFree, SwapCached, KReclaimable). Three models, 3 waits each | small kit change; about 20 min | a step (more than half of the loss inside one 5 s interval) = targeted reclaim: E1 cannot work, go to T4/T5. A slope = LRU: E1 is the lever. Also settles whether "the system's 0.7 to 2.0 GB" is file cache or Shmem |
| T2 | **Touch holds or not.** Same waits with `VOLLIE_TOUCH=1`, period 3 s then 12 s; then three runs back to back | none beyond T1's kit; about 30 min | E1 dies for a model if median `wait_lost_mb` stays above 300 MB with the passes shown to have run, or if decode-phase reads stay above 0.2 GB median. Expected (*judgement*): Yi holds, Llama-2 and DeepSeek do not |
| T3 | **Chunked advice.** Same lost set, alternate waits: one call per range (today) against calls of at most 128 KB; and against a synchronous touch pass | a few lines in the hold; about 15 min | the cap is not the cause if chunked calls bring back no more MB per second than today (about 0.1 GB/s); then only the touch pass remains for E2 |
| T4 | **mlock probe.** In-process `mlock` of one 64 MiB slice, then a 90 s wait: `VmLck`, mincore of the slice against its neighbours. Then two forked children with one slice each | small native probe; about 10 min | E6/E5 die if `mlock` fails below 64 MiB, if the locked slice is lost like its neighbours, or if the second process's lock is refused or the child is killed |
| T5 | **Pinned buffer probe.** Allocate `AHardwareBuffer` blobs of 0.25, 1 and 2 GiB, fill, wait 90 s under a resident model; record read rate, `MemAvailable`, whether the app or others are killed | small native probe; about 15 min | E4/E7 die if allocation fails at 1 GiB, if the read rate is below 0.9× anon, or if the kit is killed |
| T6 | **Cap-lift time.** After a standard run, wait up to 300 s with touch on, polling cap, headroom, zones every 5 s; once with full prefill, once with prefix reuse if E12 exists | about 25 min | G-A's cap condition is unusable if the cap is not lifted within 180 s in more than 30 % of waits; then G-B |
| T7 | **Host check of E3's cost.** Chunked WILLNEED over a fully resident 3.8 GB file per "token" on the laptop (Linux VM or the phone probe): CPU time per GB | host, 1 h | E3's always-on form dies above 30 ms per token; the fault-triggered form stays |

## 8. Try list

All generic across models, off unless switched on by an environment variable, reported per model.

| # | lever | arm | label | price |
|---|---|---|---|---|
| 1 | E2 recover: chunked advice (≤ 128 KB) or touch pass, before the timed window | A | bit-identical | recovery about 1 GB/s against about 0.1 GB/s (*estimated* against *device*) |
| 2 | E1 touch in the wait, two-speed period | A | bit-identical | wait loss toward 0 on Yi (*judgement*); cost per pass as measured in campaign 2 (Bonnie) |
| 3 | E12 prefix reuse in the kit | A | bit-identical (token identity checked) | 20 to 43 s less four-core load per run (*device* `ttft_ms`) |
| 4 | G-A state gate with classes; G-B as declared fallback | protocol | none | no speed; makes the round scorable |
| 5 | E3 fault-triggered layer-ahead prefetch | A | bit-identical | fault time ÷ 3 to 4 for a bounded deficit (*estimated*) |
| 6 | E4 pinned A′ copies | A′ | bit-identical | 0.92 to 1.10 GB hard-pinned; after T5 only |
| 7 | E5 mlock farm | A by the copy rule, owner informed first | bit-identical | up to 2.0 GiB with forked children; after T4 only |
| 8 | E7 / E8 / E9 | owner | bit-identical / none | not built without a decision |

## 9. Next questions (ranked; input to the lead, not a queue)

1. Is the loss targeted or LRU (T1)? Everything else depends on it.
2. Can a 3.75 GB file be held at all on this phone while zram is full (T2 on Llama-2 and DeepSeek)? If not, choice A
   is capacity-bound for two of three subjects, and the owner must hear that with numbers before more kits.
3. What is the "system 0.7 to 2.0 GB" made of, and does lmkd kill anything during our runs? (T1's meminfo fields;
   zram `orig_data` falls by 0.3 to 0.9 GB per wait, which is swap-in or kills, not separable from the JSON.)
4. Does prefix reuse (E12) change the heat picture enough for G-A to pass (T6)?
5. Would the owner accept a pinned copy (E7) or acting on other apps (E9) if T2 fails?
6. Cold load: `reload_ms` 20 to 24 s for 3.3 to 3.8 GB is 0.15 to 0.19 GB/s (*device* / *estimated*), eight times
   below the flash rate; E2's chunked advice at load would shorten it. Outside the decode metric.

## Sources

- Kernel source: https://android.googlesource.com/kernel/common/+/refs/heads/android11-5.4/mm/readahead.c and
  `mm/vmscan.c` (read 2026-12-01); https://github.com/torvalds/linux/tree/v5.4/mm (read 2026-12-01).
- lmkd: https://source.android.com/docs/core/perf/lmkd (search summary).
- BigMoeOnEdge: https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/android-memory.md (fetch summary).
- FlexInfer: https://arxiv.org/abs/2503.03777 (HTML v1, fetch summary).
- PowerInfer-2: https://arxiv.org/abs/2406.06282; LLM in a Flash: https://arxiv.org/abs/2312.11514; MNN-LLM:
  https://arxiv.org/abs/2506.10443 (search summaries).
- llama.cpp: PRs #18012, #18166, #19109, #18841 at https://github.com/ggml-org/llama.cpp (search summary).
- ExecuTorch: https://docs.pytorch.org/executorch/stable/llm/run-on-android.html (search summary).
- Thermal: https://developer.android.com/ndk/reference/group/thermal (search summary).
- Phantom processes: https://github.com/agnostic-apollo/Android-Docs/blob/master/en/docs/apps/processes/phantom-cached-and-empty-processes.md (search summary).
- UFS: https://benchmarks.ul.com/hardware/phone/Samsung+Galaxy+Z+Flip3+5G+review ;
  https://www.mysmartprice.com/mobile/samsung-galaxy-z-flip-3-msp17210/benchmark-scores (search summaries).
- RAM Plus: https://www.sammobile.com/news/samsung-ram-plus-does-not-work-the-way-you-think/ ;
  https://www.androidauthority.com/samsung-ram-plus-limit-one-ui-8-3550309 (search summaries).
