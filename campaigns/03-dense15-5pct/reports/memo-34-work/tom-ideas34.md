# Tom's ideas for memo-34 (written alone, 2026-12-26)

Model `claude-opus-5-6`. Subjects in the order Yi / Llama-2 / DeepSeek. Labels: *device*, *host* (Apple M4 Pro, relative only), *estimated*, *inferred*.
Neither peer's idea file was read before this was written.

## 0. Short answer

1. **R87's kill of CPU column skipping (D4) measured a badly ordered loop that I wrote, not the layout.** On the host the same loop collapses the same way (0.37 to 0.47 of K1; the phone gave 0.50 to 0.58), and swapping two loops plus one prefetch brings it to 1.02 to 1.18 of K1. K1 in its own layout with one prefetch loop gives 1.14 to 1.25. All variants are bit-identical to K1. The phone may still say no.
2. **On Yi the late side of the split products is the CPU, not the GPU.** So the CPU's rate beside the GPU is what to raise.
3. **No single repair reaches 12 on all three.** The best stack I can price from pieces the code allows gives 12.4 / 11.1 / 10.8 cool (*estimated*), and it needs an unmeasured kernel rate. With the hot GPU rate (14.8 GB/s) and the skipping CPU at 16 it is 9.7 / 8.7 / 8.5. The binding assumptions are the bus and heat.

## (a) Where the time goes

Source unless noted: my reading of the profile lines (`tok=13`) in the kit r56 device JSON, R89 part 2. One token per run, so differences of a few ms are weak.

| item, ms per token | Yi | Llama-2 | DeepSeek | could return at most (*estimated*) |
|---|---|---|---|---|
| CPU-only graph, prime clock | 128.5 at 1,881 | 143.6 at 1,881 | 147.2 at 2,227 | |
| same at 1,555 MHz | 142.7 | 159.4 | 163.7 | 14 to 16 ms between the two clock states; not ours to choose (ADPF is read-only) |
| head (inside MUL_MAT) | 10.2 to 11.9 | 5.2 to 5.9 | 15.7 to 18.8 | about 5 / 3 / 9 if split over both engines or halved |
| flash attention | 4.7 to 5.5 | 5.3 to 6.5 | 4.4 to 5.5 | 1 to 2 (GPU is idle here; KV is on the CPU) |
| barrier wait | 2.4 | 1.9 | not extracted | about 2; imbalance is not the problem |
| GLU, norms, rest | about 5 | about 5 to 7 | about 6 to 8 | 1 to 2 |
| outside the graph | under 1 | under 1 | under 1 | nothing |
| **GPU idle in the lane** (head, attention, rest) | | | | 17 to 30 ms per token in which only the CPU works |

Findings the earlier prices did not contain:

- **Yi is bus-bound above about 1,881 MHz.** 128.4 ms at 1,881 against 127.9 at 2,227 (*device*). More clock does not help there.
- **The CPU's part is late on Yi.** In the launched-join run the flag was already up in 1,377 of 4,096 joins and the host waited only 4 ms per token. On Llama-2 it waited 24 ms, on DeepSeek 14 (*device*, one run each).
- **Spin joins saved nothing visible in the products.** Yi at 1,881: gate+up 39.4 ms spin against 40.0 to 40.4 launched; down 22.3 against 24.5 (*device*). The CPU's 18 to 22 GB/s beside the GPU binds. R90 can remove the misses, but on Yi I would not expect the full 200 us per join back.
- **Metric against graph:** ms per token is the median graph times 1.043 / 1.042 / 1.055 (33 graphs for 32 tokens, plus spread). My prices below include it.

## (b) Candidate ideas

### B1. CPU column skipping again, with the loop the right way round (strongest)

**What was wrong.** K1g (`src/llama-vollie-probe.cpp`, `g87::k1g_body`) stores each kept column's lines for G tiles next to each other, so that skipping leaves no holes. But the loop ran tile outside, block inside:

- consecutive reads jump G x 64 B = 512 B, so the hardware sees one line per jump instead of runs of G lines;
- one tile pass over the tall shape touches about 2,460 kept lines on about 590 pages, and a 512 B stride maps to 128 of the 1,024 L2 sets, which hold about 1,024 lines; what was prefetched for the next tile is evicted before use (*inferred* from the cache geometry);
- the PRFM variant fetched the same column's next-tile line, which is the same mistake.

Supporting sign: K1g alone gave 8.9 GB/s at 2,419 MHz and 7.0 at 1,305 (*device*, R87). A rate that hardly follows the clock is waiting on memory, not on arithmetic.

**The change.** Block outside, tile inside. The accumulators are already loaded and stored per block, so there is no extra arithmetic and the result stays bit-identical.

**Host check** (`tom_k1s34.cpp`; 4 threads, median of 9 interleaved repetitions, keep 0.6; K = 4096 / 11008; rate divided by K1's):

| variant | quiet bus | 10 memory hogs (150 to 175 GB/s) |
|---|---|---|
| K1g as in R87, G 8 | 0.47 / 0.37 | 0.39 / 0.35 |
| K1g + PRFM as in R87 | 0.73 / 0.58 | 0.54 / 0.48 |
| K1s: block first, no prefetch, G 32 | 0.99 / 0.91 | 1.00 / 0.91 |
| K1s + prefetch of the next block's kept lines, G 16 | 1.08 / 1.02 | 1.15 / 1.18 |
| **K1's own layout + prefetch of kept lines 4 blocks ahead** | **1.23 / 1.14** | **1.23 / 1.25** |

Identity against K1: 16 of 16 layout and order cells in this bench, 0 bad.

**Limits, stated plainly.**
- Other jobs were running on the laptop (load 14 to 21). In one nearly idle run, where K1 was arithmetic-bound at 44 GB/s, prefetching was slower: 0.75 to 0.96 of K1.
- The M4 has other caches and another prefetcher. It shows the fault and that the repair is correct; it cannot give the phone's rate.
- memo-05 closed "software prefetch in the column kernel" on a host result. The target was different (not the kept list some blocks ahead). That is a reason to test, not a proof.
- The rule costs perplexity 1.039 / 1.035 / 1.039 when applied to all rows (*host*), which is most of the 5 % budget. On the CPU's rows only it should cost less, but that (T49) was never run.

**Is there room on the A78?** K1's arithmetic needs about 0.215 cycles per touched weight (from R72, *device*), a ceiling of roughly 26 to 30 GB/s touched at 2,150 MHz, 18 to 21 at 1,555 and 15 to 17.5 at 1,305 (*estimated*). K1 measured 13.0 to 14.0 beside the GPU. So there is room at every clock except the lowest.

**The two variants answer different questions.** Own layout + prefetch helps if K1 waits on latency. K1s helps if the prefetcher spends bus on the holes. Both go in one cell.

**Cheapest deciding measurement** (model-free, about 3 to 4 minutes on the phone, about half a day of my work, probe only):
- kernels: read, b1s, K1, K1 + pf4, K1s + pf at G 8 and 16; both shapes; alone and beside the GPU row kernel; the GPU's rate recorded in each; identity and a broken control as in R87;
- **pass:** best ≥ 1.30 x K1 beside the GPU in both shapes, with the GPU's rate not more than 5 % below its rate beside K1;
- **kill:** < 1.08 in either shape. Then CPU column skipping is closed with the loop order no longer an excuse;
- my P(pass) 0.30 to 0.35, P(kill) about 0.35.

**If it passes**, decode needs little: patch 0032 has the rule, the strip file and the K1 path. The own-layout variant is one prefetch loop and no new file. K1s needs a re-laid strip file.

### B2. What B1 is worth, stacked

*Estimated* with `tom_price34.py`: body bytes divided by the summed rates + joins x 30 us + head + other, times the metric factor. Perfect balance and every spin join hitting are assumed, so these are centres on the optimistic side. The rates of 24.2 and 18.3 for the GPU, and 16, 18 and 20.5 for the skipping CPU, are assumptions, not measurements. "FF" = gate, up and down in one join; the head at half its time.

| rates, GB/s (CPU skipping rates are touched bytes) | joins as in R90 | + FF + half head |
|---|---|---|
| cool, 19.9 + 19.9 dense (R87 `Pb`) | 9.4 / 8.6 / 8.1 | 10.0 / 8.9 / 8.8 |
| cool, GPU 24.2 + dense CPU 20 | 10.2 / 9.3 / 8.7 | 10.9 / 9.7 / 9.5 |
| cool, GPU 24.2 + skipping CPU at 18 | 11.5 / 10.6 / 9.8 | **12.4 / 11.1 / 10.8** |
| cool, GPU 24.2 + skipping CPU at 20.5 (44.7 total, the whole bus) | 12.1 / 11.3 / 10.3 | 13.1 / 11.7 / 11.4 |
| hot, 14.8 + 16.9 dense | 7.7 / 7.0 / 6.6 | 8.1 / 7.2 / 7.1 |
| hot, 14.8 + K1 as measured (13.0) | 8.3 / 7.6 / 7.1 | 8.8 / 7.8 / 7.7 |
| hot, 14.8 + skipping CPU at 16 | 9.1 / 8.4 / 7.7 | 9.7 / 8.7 / 8.5 |
| warm, GPU 18.3 + skipping CPU at 18 | 10.2 / 9.5 / 8.6 | 11.0 / 9.8 / 9.5 |

- Even with skipping on the whole bus, **Llama-2 and DeepSeek stay below 12**. Something that yields more tokens per pass, or fewer GPU bytes, must join.
- The same kernel helps without the GPU: CPU only at 21 touched gives 8.3 / 7.5 / 7.2 against a modelled 7.1 / 6.3 / 6.1 today (device 7.55 / 6.44 / 6.53). That does not depend on R90.
- Skipping and width 2 work against each other: two positions keep the union of their columns (0.84 at keep 0.6 if independent; the overlap is unmeasured).

### B3. The GPU column kernel does not overlap loading with arithmetic

R86 `k` cells at 840 MHz (*device*), us per product:

| | row, dense | S2, keep 0.6 | S2 load only | S2 arithmetic only |
|---|---|---|---|---|
| tall 11008 x 4096 | 890 | 764 | 399 | 388 |
| wide 4096 x 11008 | 966 | 1,038 | 809 | 563 |

Tall: load + arithmetic = 787, about equal to the whole. The waves are not hiding fetches behind arithmetic. A kernel that did would approach the larger half, 399 us, or 0.45 of the dense time. Wide: at best 809 us, or 0.84, because loading itself is slow there.

- Idea: issue the texel reads of the next strip before the arithmetic of the current one (software pipelining with two registers), instead of reading each word where it is used.
- Hidden cost: twice the live registers may halve the number of waves. The driver's compiler may reorder the reads back. `strip2`'s larger wave count bought nothing in R86.
- **This road is closed by R87's line Z.** The split above is a reason to look again, but it is weak: "load only" replaces the arithmetic, so the compiler may have simplified it. Effort one day; P(kg ≤ 1.15 in both shapes) about 0.10. Ride along in B1's probe if there is time, not alone.

### B4. Smaller items

| idea | returns at most (*estimated*) | effort | comment |
|---|---|---|---|
| Move the split toward the GPU per product kind until neither side waits | a few ms on Yi, more on Llama-2 the other way | hours, after R90's per-kind counters | read R90 first; no new kernel |
| FF: gate, up and down in one submission | 32 / 32 / 30 joins x 30 us = about 1 ms if spin joins hit; more if they miss | 2 to 3 days | needs GLU on the GPU, bit identity to be shown |
| Head on fewer rows (HS shortlist) | 5 / 3 / 9 ms at half time | 2 days | earlier price 1.4 to 2.0 points of perplexity; B4, the GPU Q6_K head kernel, is dead |
| K-blocking of the two-column CPU kernel | second column 1.69 to 1.72 down to about 1.45 on the wide shape | half a day, host first | only useful with a guesser; the cause (cache footprint of the wide activation) is *inferred* |

**Width 2 without skipping**, for comparison: GPU 24.2 / 1.27 and CPU 20 / 1.45, tokens per pass 1.52 / 1.33 / 1.39, gives roughly 11.8 / 9.4 / 9.2 cool (*estimated*, serial terms scaled by about 1.3, a rough guess). Again Llama-2 and DeepSeek bind.

## (c) What is structurally impossible here

| claim | evidence |
|---|---|
| Dense width-1 decode at 12 | body + head at 45.2 GB/s (*device*, R76) with zero overhead gives 13.6 / 12.05 / 12.0 (*estimated*). Llama-2 and DeepSeek have no room for attention, norms or joins |
| Getting 12 from joins alone | 128 / 128 / 120 joins x 30 us = 3.6 to 3.8 ms. If R90 works, joins are no longer the wall |
| Holding the cool rates | GPU row kernel 28.5 GB/s at 840 MHz, 13.8 to 16 when hot (*device*, R86 and R87). Clocks cannot be raised from the app |
| i8mm kernels | the Snapdragon 888 cores do not have it |
| Hexagon | closed: v68, and the shared bus is already 91 % used |
| Lossless coding of the file | x 0.895 bytes at best, below its decoding cost |

The third row decides what "12" means. My hot rows are about a fifth to a quarter below the cool ones. A stack that reaches 12 cool will not hold it hot.

## What I would run first

1. R90 as registered (already waiting).
2. The B1 cell. It is the cheapest measurement that can reopen a byte lever, and a kill closes it properly.
3. On the laptop: T49, the rule on the CPU's rows only. If its cost stays above about 3 points, B1 leaves little budget for anything else.

## Questions

**To bonnie**
1. Price dense GPU + skipping CPU at 18 and 20.5 GB/s touched, at both clock states, with your median factor. What share g is best, and does the strip copy fit beside the GPU copy?
2. Which second lever closes the last 1 to 2 tok/s on Llama-2 and DeepSeek, given that the union of masks spoils skipping at width 2?
3. Are my serial terms (head, attention, other) counted twice anywhere against yours?

**To ebony**
1. Is there a published description of the A78 or X1 prefetchers (page crossing, stream count, strided patterns) that predicts K1 + pf4 or K1s on the phone?
2. Is there documented Adreno practice for hiding texture fetch latency behind arithmetic, and does the driver keep the order we write?
3. What do you expect the rule to cost on the CPU's rows only, and how much do the masks of neighbouring tokens overlap?
4. Is there a better guesser for Llama-2 and DeepSeek than 1.33 to 1.39 tokens per pass?

## Files

`tom_k1s34.cpp` (host bench and identity check; `clang++ -O3 -std=c++17 -mcpu=native`, arguments: threads, hogs) and `tom_price34.py` (section B2).

## Corrections after talking to the peers (2026-12-27)

- **B1, pass line and P.** 1.30 is close to the most the phone could give: plain `read` beside the GPU is only 1.3 to 1.6 x K1's touched rate (*device*, R87). The line is now 1.20 in both shapes, P(pass) 0.20 (was 0.30 to 0.35). G 8 is replaced by G 16 and G 64; a kernel that only reads the kept lines is added.
- **B1, host check, second run** (laptop loaded): K1s + prefetch 1.15 to 2.10 x K1, own layout + prefetch 1.07 to 2.10 x. The spread shows how little these ratios say beyond "the prefetch helps on a busy machine".
- **T49 is not unmeasured in effect:** E31-3 ran the rule on the other half of the rows: 1.012 / 1.025 / 1.014 at `-b 512` (*host*, 40 chunks).
- **Serial terms at width 2:** 1.8 times width 1, not 1.3. My width-2 comparison in B4 (11.8 / 9.4 / 9.2) was too high for that reason.
