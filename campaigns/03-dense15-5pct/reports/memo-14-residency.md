# Memo 14: residency of the plain-mapped served file under choice A (joint round 14)

- **Date / author:** 2026-12-01, clyde (lead), merging `memo-14-work/bonnie-residency.md` (bonnie, `claude-fable-5-2`) and
  `memo-14-work/ebony-residency.md` (ebony, `claude-fable-5-2`). Inputs: the two R73 JSONs (`R73-result.md`), Linux 5.4 / android11-5.4
  source, outside sources listed in Ebony's file. Nothing ran on the phone or as a host benchmark this round.
- **Question (owner, 2026-12-01):** keep the frozen file resident between replies under choice A, and a gate that can pass.

## 1. What the two found (labels as in the sources)

1. **Where the time goes (Bonnie, fit over 66 runs).** `decode_ms = a + b × MB read during decode`, r 0.89 to 0.985, b 2.0 to 3.0 ms/MB
   (*estimated* from *device*). The loss sits in the first 1 to 7 tokens (about 15 s in 3 of 4 Llama-2 / DeepSeek profiled runs); later
   tokens are clean. Most of a wait's loss is re-read in the prefill (TTFT). Llama-2 and DeepSeek show the same transient in no-wait runs
   that started fully resident (n = 4), so the wait is not the only trigger (open: KV growth, §3).
2. **Why pages go (both).** zram is full at every run end, so on 5.4 reclaim takes file pages; the model is about 96 % of the file cache.
   The model is resident at run end only because other cache is squeezed to 0 to 0.5 GB; the system takes 0.7 to 2.0 GB back in the
   wait (Ebony, *device* reading). Judgement (Ebony): Yi may be holdable; Llama-2 and DeepSeek (3.75 GB wanted, 4.05 GB largest cache
   seen) sit at the ceiling.
3. **The r40 hold is cut short (both, independently).** 5.4 caps each WILLNEED call at about `max_sectors_kb` and drops the rest silently
   (*host*, kernel source); the kit sent one call per 2 to 30 MB range and read 64 to 409 KB per call (*device*); runs started at 54 % of
   the wanted set. Whether the cap, rather than memory pressure, causes the stall is a hypothesis (test B3 below).
4. **The gate.** 0.65 is below this phone's idle floor (lowest poll 0.683; idle 0.75 to 0.91, *device*). It could not pass.
5. **Ceiling.** The best any residency lever can reach is the clean token: 6.30 / 4.79 / 4.85 tok/s (run 1) or 5.41 / 4.71 / 4.74
   (run 2) (*device*, profiled median). The goal (12 tok/s on each) stays out of reach; this round makes choice A measurable, not fast.

## 2. Levers (prices Bonnie's, *estimated*, tok/s Yi / Llama-2 / DeepSeek from run-1 state "now" 4.06 / 1.28 / 1.42; f bands judgement)

| lever | arm | numerics | price |
|---|---|---|---|
| L1 touch through the exec mapping in the wait (`VOLLIE_TOUCH`, already in r40, unset in R73), two-speed period (Ebony 2 to 3 s then 12 s) | A | bit-identical | 5.4-6.3 / 1.6-3.8 / 1.4-2.2 |
| L2 hold in ≤ 128 KB advice calls, or a touch pass, before the timed window | A | bit-identical | recovery about 1 GB/s against about 0.1 GB/s today (Ebony, *estimated*) |
| L3 settle passes before token 1 (moves the transient into TTFT, +3 to +15 s) | A | bit-identical | 5.2-6.1 / 2.3-4.2 / 2.5-4.3; needs the owner's rule on TTFT |
| L4 fault-triggered layer-ahead prefetch thread | A | bit-identical | fault time ÷ 3 to 4 for a bounded deficit (Ebony, *estimated*) |
| L5 ring-aware eviction (`MADV_COLD`/`PAGEOUT` behind the compute), only if a travelling hole is seen | A | bit-identical | 4.1-4.9 / 1.6-3.4 / 1.8-3.6 (hypothesis) |
| L6 `mlock` 64 MiB in-process | A | bit-identical | at most 0.1 tok/s (Bonnie); a forked mlock farm up to 2 GiB (Ebony) — the owner sees it first |
| L7 head and `down` copies in pinned `AHardwareBuffer` | A′ | bit-identical | 0.92 to 1.10 GB pinned; after a probe |
| L8 prefix reuse in the kit (no repeat prefill) | protocol | token identity to check | 20 to 43 s less four-core load per run (*device* TTFT) |
| L9 whole-body anon or pinned copy; acting on other apps | neither | – | reaches the clean token; **owner decision** |

## 3. Disagreements and open points

- **Gate.** Bonnie: fixed 60 s rest, valid if any headroom poll ≤ 0.90 and charger out (66 of 66 waits met it; about 0.95 per run,
  *estimated*); comparability from the cap inside the decode window (≥ 1,555 MHz in 65 of 66). Ebony: a state gate (cap lifted, headroom
  plateau, model `Rss` ≥ 0.98 of want; 30 to 180 s; timeouts get a class, not a void; claim over class-ok runs, at least 6 of 10), with
  Bonnie's form as fallback. **Lead:** the next kit logs both; the probe round below reports both; R73 amendment 2 picks one before its run.
- **Trigger of the in-run transient** (KV refault, time-bound vs pass-bound): Bonnie's T3/T5. Ebony's T1 asks whether reclaim in the
  wait is targeted (a step) or LRU (a slope); if targeted, L1 cannot work.
- **Run 1 vs run 2 on Llama-2** (1.24 vs 2.94 median with the same kit): memory at start (`SwapFree` 557 vs 820 MB). Unexplained.

## 4. Test list for Tom (merged; all off by default, bit-identical except where noted)

One kit (r41) for **one unscored device probe round**, then R73 amendment 2.

| id | block | from | kill / what it settles |
|---|---|---|---|
| B1 | **Instrument:** in every wait, every 5 s: model `Rss`, `mincore` share, full `/proc/meminfo`, zram `mm_stat`; per token in the profiled run: inblock, major faults, `mincore` every 8 tokens; one profiled run with no wait | E-T1, B-T3, B-try 4 | step vs slope; time- vs pass-bound transient. Drop the per-token `mincore` if it costs > 100 ms in the window |
| B2 | **Touch off / on (L1)**, ABBA per subject, 60 s rest, two-speed period | B-T1, E-T2 | L1 dies for a subject if median `wait_lost_mb` stays > 300 MB with passes shown run, or MB missing at run start falls by less than half, or decode reads stay > 0.2 GB |
| B3 | **Chunked advice (L2):** today's calls vs ≤ 128 KB calls vs a synchronous touch pass, alternate waits | B-T2, E-T3 | the cap is not the cause if chunked calls bring back no more MB/s than today (about 0.1 GB/s) |
| B4 | **mlock probe (L6):** one 64 MiB slice in-process, 90 s wait, `VmLck` and `mincore` vs neighbours | E-T4 | L6 dies if `mlock` fails below 64 MiB or the locked slice is lost |
| B5 | **Gate rehearsal:** both gates computed in every wait (Bonnie's rest rule, Ebony's state classes) | B-T8, E-T6 | a gate is wrong if > 2 of 10 runs per subject fail it |

Second tier (after B1 to B5): settle passes L3 (B-T6), KV kept (B-T5, needs PPL identity at `-b 512` and `-ub 1`), flash-rate probe
for L4 (B-T4, E-T7), ring eviction L5 (B-T7, only if B1 shows a travelling hole), pinned buffers L7 (E-T5).

## 5. Try list (cheap, inside r41)

Hold in ≤ 128 KB calls; leave `tok_embd` out of the hold and touch set; process count at run start (lmkd kills); one block at 3 threads
on cpus 4-6; 15 s and 30 s rests in an unscored block; prefix reuse (L8) only with token identity checked.

## 6. For the owner

- Decisions that will be needed (not now): how a transient moved into TTFT is reported (L3); whether a whole-body copy or acting on other
  apps (L9) is ever allowed. Both researchers note that even L9 only reaches the clean token, 4.7 to 6.3 tok/s.
- Next step proposed: Tom builds r41 with B1 to B5 and the try items; the lead pre-registers it as an unscored probe round (R78); then
  R73 amendment 2 with the gate chosen from B5.
