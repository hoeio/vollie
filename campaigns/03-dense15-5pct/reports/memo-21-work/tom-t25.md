# memo-21 T25 (Tom): Llama-2's draft layer, a second pass from T24's layer plus oasst2's new English trees

Owner approval and rule: [STATUS.md](../../STATUS.md), 2026-12-12 (log row 73). Rule, written before the run by the lead:
**pass** if the Q4_0 layer, no system prompt, reaches 0.55 or more top-1 on the set; **kill** if under 0.55. Every number here is
*host* (Apple M4 Pro; the same Android emulator as in T24 uses about 10 cores the whole time) or *estimated*. Nothing ran on the
phone. Read [tom-t24.md](tom-t24.md) first: data, held-out split, queue design.

## What was chosen

- **Start:** T24's final layer weights `lab/c3/head/m21/llama2-t24/draft.pt` (new knob `--init`), not its optimiser or schedule.
  New AdamW (as T24), new cosine schedule of 78,000 steps with T24's 2 % linear warm-up, **peak lr 1e-4** (warm restart at T24's
  own peak: if T24 flattened because its schedule ended, the same schedule again should move held-out; if the text ran out, it
  should not).
- **Data:** T24's 39,389 pairs re-built by T24's own code, plus the English trees of OpenAssistant/oasst2 not in oasst1, in one new
  seeded order (seed 2025; T24 used 2024). Same filters, rendering, 2,000-character reply cut and 1,024-token sequence limit as
  T24. Held-out = T24's copy of T23's 88 sequences (`lab/c3/t24/held.*`), unchanged, so the curve continues T24's.
- **2 epochs per shard, as T24.**
- **Shards of 1,500 pairs** (T24: 3,000). Reason: disk. Free space is now about 21 GB with T24's `state.pt` (2.8 GB) kept, and T25's
  own `state.pt` and `draft.pt` take another 3.7 GB. A 3,000-pair shard is about 6.8 GB; with one shard training and the next being
  dumped the free space would fall to about 6 GB (under the 8 GB floor), so the dumps would have to wait and the queue would run
  serially. At 1,500 pairs (about 3.4 GB) the low point is about 10 GB (*estimated*). Dump gate 13 GB free; the disk guard (T24's
  watchdog, now inside the queue) pauses a dump under 9 GiB and resumes above 12 GiB.
- **Pass shrunk to 27 shards (40,500 of 53,305 pairs, 76 %)** to stay inside the time budget: the whole pass is *estimated* at about
  35 hours. The order is random, so the 40,500 hold about 29,900 of T24's pairs and 10,600 of oasst2's new ones.

## oasst2

- Hugging Face `OpenAssistant/oasst2`, revision **`179dd21fc55192153d94adb0e0ce8f69e222bf75`** (last modified 2024-01-11). Dataset
  card front matter: **`license: apache-2.0`**. Downloaded: `README.md` and `2023-11-05_oasst2_ready.trees.jsonl.gz` (54 MB) into
  `lab/c3/t25-dl/oasst2/`.
- Trees with a `message_tree_id` not in oasst1's ready trees (10,364 ids) and an English prompt: **1,731** (kept in
  `lab/c3/t25-dl/oasst2/new-en-trees.jsonl.gz`). No message of the file has `synthetic` set.

## Data counts (`tom_t25_prep.py`, output `tom-t25-prep-out.txt`, files `lab/c3/t25/`)

| | oasst1 | dolly | oasst2, new trees |
|---|---|---|---|
| candidate pairs | 24,640 | 15,011 | 13,972 |
| embedded role marker or special token | 68 | 4 | 56 |
| prompt equal to a line of the prompt set or the scored prompt | 0 | 32 | 0 |
| last user message or reply equal to one of T23's 88 held-out sequences | 103 | 55 | 0 |
| kept | 24,469 (13,353 deeper than the first turn) | 14,920 | 13,916 (8,661 deeper than the first turn) |

53,305 pairs. Check: all 39,389 of T24's (prompt, reply) lines are among them. oasst2's new pairs are longer (mean 1,906
characters of prompt plus reply against 1,209 for T24's), so they weigh more in time than in count.

## Tools

- **`tools/c3_eagle_train.py`: one new knob, off by default.** `--init W`: load the layer from W (an EAGLE-key `.pt` as the tool
  saves) instead of the random init; optimiser and schedule are new; ignored when `--state` exists (the state carries the
  weights). The key map moved into `Draft.eagle_map()`, used by `eagle_state()` and the new `load_eagle()`.
  - Identity: with `--init` unset, the T24 tool and the new tool (`--max-seqs 8 --epochs 1 --device cpu` on T23's Llama-2 dump)
    give tensor-equal weights and the same `.json` apart from the wall-time field. Selftest unchanged (2.86e-06).
  - Round trip: `load_eagle(T24 draft.pt)` then `eagle_state()` gives tensor-equal weights.
- **`tom_t25_prep.py`** (selftest = T24's): imports T24's filters and rendering; writes `lab/c3/t25/{prompts,replies}.txt`.
- **`tom_t25_queue.sh`:** T24's stream with the changes above; resumable inside a shard (epochs left = 2 × (shard + 1) minus the
  epochs recorded in `state.pt`); copies its log to `tom-t25-queue.log` and the training log to `tom-t25-train.log` here after
  every step; at the end scores `draft.pt` with `tom_t20_eagle.py` (`T20_LAYER`) into `tom-t25-llama2-out.txt`.
  Started detached:
  `TOTAL=78000 nohup caffeinate -i sh campaigns/03-dense15-5pct/reports/memo-21-work/tom_t25_queue.sh > lab/c3/head/m21/llama2-t25/queue.out 2>&1 &`
  The same command resumes after a kill (keep `TOTAL=78000`). Finished when `lab/c3/head/m21/llama2-t25/t25.log` ends with
  `scored`. Output layer: `lab/c3/head/m21/llama2-t25/draft.pt` (state beside it).

## Time

- Queue started **2026-12-12 17:31:58** (an earlier start at 17:31:34 with 2,000-pair shards was stopped after 24 seconds, before
  anything was written, when the disk arithmetic above showed it would serialise).
- Estimate: T24 trained 43.5 M characters in 73,200 s (1,683 s per million characters, *host*); the 27 shards hold 56.4 M
  characters, so about **26.3 h** of training plus the first dump (about 45 min), finishing around **2026-12-13 20:30** (*estimated*;
  sequences over 1,024 tokens are skipped, so the longer oasst2 pairs may cost a little less than their characters).

## Progress

Shard 0 (*host*): dumped 17:31:58 to 18:01:20 (1,500 pairs, 449,832 rows; T24's 3,000-pair shards had about 820,000), 1,421
training sequences (228,127 reply positions; 79 over 1,024 tokens skipped). Trained 18:01:20 to 18:54:24 (3,169 s, with shard 1's
dump alongside). Free disk lowest so far 10 GB (shard 1 dump done, shard 0 still on disk); disk guard not triggered.

| epoch | train top-1 | held-out top-1 (T23's 88) |
|---|---|---|
| T24 end (epoch 24) | 0.498 | 0.4813 |
| T25 shard 0, epoch 1 | 0.5047 | 0.4311 |
| T25 shard 0, epoch 2 | 0.5479 | **0.4131** |

The warm restart costs held-out at first: warm-up ended after 1,560 steps (inside epoch 1) and epoch 2 ran at the full 1e-4 on
1,421 sequences, which the layer fits (train 0.548) at the expense of held-out. Train top-1 starting at 0.505 confirms the layer
started from T24's weights (T24's random start: 0.115). Whether held-out recovers and passes 0.481 as the rate decays is what the
rest of the run shows. Later shards: `tom-t25-queue.log`.
