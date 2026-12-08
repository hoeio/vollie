# R81 token-1 stall: diagnosis from the JSON and the code (Tom, 2026-12-08)

Host-only reading. No build, no device run, no perplexity run. Source: `reports/device/vollie-research-r45-2026-12-08T1445.json`
(R81). Every number below is *device* (read from that JSON) unless labelled *estimated*. Table:
`python3 -I tom_r81_stall.py <json>` (this folder). Token-1 values are from the `cpu-prof tok=1` line; storage reads are
`c2-io-blk inblock` (start / prompt end / run end) × 512 B, so "t1MB" is tokens 1 to 32 (tokens 2 to 32 have majflt ≤ 2, so it
is token 1).

## 1. What the stall is

| run (pos) | arm | token 1 ms | t1 majflt | t1 minflt | prefill reads MB | token-1 reads MB |
|---|---|---|---|---|---|---|
| Llama-2 17 | m17 | 2,142 | 8,123 | 43,534 | 758 | 762 |
| Llama-2 20 | m17 | 1,167 | 4,972 | 17,557 | 9 | 142 |
| Llama-2 28 | m17 | 2,287 | 8,344 | 42,208 | 1,566 | 809 |
| DeepSeek 33 | m17 | 2,182 | 7,558 | 33,932 | 128 | 606 |
| DeepSeek 38 | m17 | 2,943 | 10,080 | 47,662 | 497 | 1,065 |
| m17 Llama-2 / DeepSeek, no stall (7 runs) | m17 | 181 to 293 | 25 to 994 | 748 to 2,701 | 6 to 13 | 1 to 2 |
| base Llama-2 (6 runs) | base | 286 to 513 | 17,192 to 20,162 | 11,467 to 17,788 | 1 to 15 | 0 to 5 |
| base DeepSeek (6 runs) | base | 240 to 785 | 6,173 to 16,994 | 5,174 to 20,887 | 5 to 70 | 2 to 100 |

- Every run started with the whole model resident (`res_before` = `want_mb`, 3,751 / 3,760 MB; hold and touch pass completed). So
  the stalled runs lost weight pages **during** the run and read them back from storage: these are file (weight) page-ins with
  read-around (about 94 KB read per major fault, many minor faults on the read-around pages), not zram.
- In 3 of 5 stalls the eviction already shows in the prefill (497 to 1,566 MB read; TTFT 23.7 to 32.4 s against 21.6 to 28.7 s);
  in 2 it starts at token 1.
- Base pays token 1 differently: 17,000 to 20,000 major faults on Llama-2 with almost no storage read, i.e. zram swap-ins (the
  KV written in prefill was swapped out before token 1, R80's finding). Non-stalled m17 runs have 25 to 994 major faults there:
  K1 keeps the KV in RAM as designed.
- The same weight-read signature appears, smaller, in three base runs: Yi 6 (232 MB, 772 ms), DeepSeek 36 (92 MB, 785 ms),
  DeepSeek 39 (100 MB, 536 ms). The mode exists without K1; K1 makes it frequent and large.

## 2. What separates stalled from non-stalled runs

Tested on the 12 m17 runs of Llama-2 and DeepSeek (5 stalled, 7 not), and against base:

| variable | stalled | not stalled | separates? |
|---|---|---|---|
| arm | 5 of 12 m17, 0 of 18 base over 1 s | | yes (one-sided Fisher on Llama-2 + DeepSeek, 12 vs 12: p = 0.019; post hoc) |
| K1 lock size | 49 to 61 MB on both stalled models; Yi 6.6 MB, 0 of 6 | | yes across models, not within (every m17 run of a model locks the same bytes) |
| lock line | fails 0, rc 0, 24 to 35 ms in total per run | same | no |
| quad position / preceding arm | positions 1, 4, 4, 3, 4; preceded by off, base, base, m17, base | positions 2, 3, 1, 2, 1, 2, 3; base, m17, base, base, base, base, m17 | no |
| wanted MB lost in the rest | 0, 0, 556, 0, 357 | 931, 0, 114, 0, 0, 0, 428 | no |
| MemFree at rest end (MB) | 332, 361, 215, 316, 219 | 231, 498, 403, 369, 430, 342, 209 | no |
| SwapFree at rest end (MB, of 4,096) | 276, 281, 543, 433, 628 | 475, 429, 374, 361, 303, 500, 601 | no |
| clock at token 1 | 1,555 / 1,555 in all | same | no |
| app anon RSS before the run (smaps, MB) | 66, 53, 48, 79, 49 | 41, 123, 118, 42, 94, 125, 83 | partly: all 5 stalls below 80 MB; 2 of 7 non-stalls also (p = 0.027 for that split, post hoc, one of several variables tried) |

Reading: the stall needs K1's large lock (MHA models) and is more likely when more of the app's own anon memory was swapped out
in the rest (low anon RSS before the run), i.e. when the prefill has to swap a lot back in. Swap is near full in every run
(SwapFree 200 to 670 MB of 4,096 MB; zram holds 3.5 to 3.9 GB uncompressed), so anon reclaim has little room.

A natural control without K1: in Yi's rests before runs 5, 6 and the end of 13, `Mlocked` read 59 to 63 MB although Yi's own
lock is 6.6 MB (about 53 MB locked by something else; source not in the JSON). Run 6 (base) is the Yi run with the weight
re-read (232 MB, 772 ms). Whether that foreign lock was still held during run 6's prefill is not recorded.

## 3. The code (patches 0019 to 0021)

**0020 (K1).** `vollie_lock_grow()` runs at the end of `llama_kv_cache::apply_ubatch`, i.e. before each graph is computed:

- Prefill ubatch: one `mlock` per layer per K and V (64 calls on Llama-2) over rows [0, 186). After `clear()` the KV was
  `MADV_DONTNEED`'d (0008), so `mlock` populates about 52 MB of fresh zero pages synchronously, before the prefill graph. Base
  allocates the same pages a few ms later inside the graph; the amount is the same, only the eviction class differs afterward.
- Each decode token: one more page per tensor (Llama-2 q8_0 K row 4,352 B > 4 KiB), 64 `mlock` calls, 2,112 per run.
- Release is at the next `clear()` (next run start) or unload, so an m17 run's lock is also held through the following 60 s rest
  and hold (seen as `Mlocked` 51 to 62 MB in those rests); it is released before the next prefill, so it does not overlap that run.
- `mlock` never touches the mmapped weights directly and does not evict pages itself; on kernel 5.4 it takes `mmap_sem` for write
  and drains the LRU per call, but the whole run's lock time is 24 to 35 ms, far below a 1 to 3 s stall. No failure
  (`RLIMIT_MEMLOCK` 64 MiB, largest lock 58 MiB).
- What it does change: 49 to 61 MB of anon become unevictable from the prefill to the end of the run. With swap nearly full,
  reclaim during the prefill and at token 1 can no longer take the KV (base's path) and takes mapped weight pages instead. The
  weights are read once per token in layer order, so the least recently used weight pages are the ones needed next; a deficit of
  tens of MB can then cascade into re-reading hundreds of MB in one pass (*estimated*, the usual cyclic-scan behaviour of an LRU,
  consistent with 142 to 1,065 MB read for a 49 to 61 MB lock). Once the transient demand is met, tokens 2 to 32 fault nothing.

**0019 (H1)** changes only the Q6_K dot kernel used for the head; it reads the same head bytes, allocates nothing, adds no buffer.
**0021 (KV1)** keeps its scratch on the stack (`VKQ[16][256]` floats, 16 KiB per thread) and reads the same KV tensors; no heap,
no larger work buffer. Neither can cause storage reads of weights beyond what base reads. Their per-op times are steady across
stalled and non-stalled runs (R81-result §4).

## 4. Verdict

**Cause: likely K1, by memory displacement; not proven.** Evidence: the stall occurs only with K1 on and only where K1 locks
49 to 61 MB (5 of 12, against 0 of 18 base and 0 of 6 Yi m17 over 1 s); the stall reads are weight pages evicted during the run;
H1 and KV1 allocate nothing; the same signature appears in base only in small form, once possibly under a foreign ~53 MB lock.
Not the `mlock` call itself (24 to 35 ms per run, no failure). The JSON cannot show *which* pages reclaim took during the prefill,
because `/proc/vmstat` is unreadable (`vmstat_before` null in all runs) and there is no memory snapshot inside the timed window.

K1's gain and its stall are the same 50 to 60 MB moved between two reclaim classes: in base the KV goes to zram and comes back at
token 1 (cheap, 240 to 785 ms); with K1 the deficit falls on the weights (sometimes 1 to 3 s). On a phone whose swap is 90 %+ full
no lock policy wins both; only a smaller footprint does.

**Expected cost of K1 as built (*estimated*, arithmetic on this round):** gain on token 1 when no stall, median against base,
about 155 ms (Llama-2) and 110 ms (DeepSeek); stall risk 5 of 12 runs at +0.9 to +2.7 s over a non-stalled m17 token 1; expected
net loss about 0.7 s per 32-token run (0.42 × 1.9 s − 0.58 × 0.13 s), about 0.5 tok/s on the official 32-token metric.

## 5. Cheapest fix

1. **Drop K1** (leave `VOLLIE_KV_LOCK` unset). No code change, bit-identical by construction (the switch is off by default and
   never changed numerics). Expected token 1 as in base: 240 to 785 ms, no stall over 1 s in 18 of 18 base runs (*device*, this
   round); expected per-token cut from H1 + KV1 alone about −10.9 / −5.0 / −6.5 ms at 1,555 (*device* m17 rows; K1 does not act
   after token 1). This is option 3 of R81-result (R82 = H1 + KV1).
2. Not recommended, listed for completeness: a size cap (`VOLLIE_KV_LOCK_MB`, lock only the first N MB) keeps Yi's harmless case
   and turns K1 back into base on MHA models, so it buys nothing there; locking later (after the prefill) makes `mlock` swap the
   KV back in synchronously, i.e. base's token-1 cost moved earlier; `MADV_WILLNEED` on swapped anon is synchronous on zram
   (`SWP_SYNCHRONOUS_IO`), same cost. Releasing the lock at the run end instead of the next `clear()` is a hygiene fix (the lock
   currently spans the rest and hold of the next run) but does not touch the stall.

## 6. One marker that would prove it

A `/proc/meminfo` snapshot (readable from the app: `rest_meminfo` exists) at three points inside the run: before the prefill
graph, after it, and after the token-1 graph. Fields: `SwapFree`, `Mlocked`, `Active(file)` + `Inactive(file)`, `AnonPages`,
`Mapped`. Plus one `mincore` count of the model mapping after the prefill (the kit already has the mincore code). Proof rule:
in a stalled m17 run file pages drop by at least the lock size during the prefill while `SwapFree` does not fall; in base runs
`SwapFree` falls by about the KV size and the file pages stay. Cost *estimated* well under 1 ms per read, outside the graphs.
A K1-only arm (no H1, KV1) against base would attribute it by design instead of by reading, at the cost of a device round.
