# memo-21 T24 (Tom): Llama-2's draft layer on about 10x T23's open text, streamed

Owner approval and rule: [STATUS.md](../../STATUS.md), 2026-12-11 (log row 71). Rule, written before the run by the lead:
**pass** if the Q4_0 layer, no system prompt, reaches 0.55 or more top-1 on the set; **kill** if under 0.55. Every number here is
*host* (Apple M4 Pro, an Android emulator using about 10 cores the whole time) or *estimated*. Nothing ran on the phone.
Read [tom-t23.md](tom-t23.md) first: dump format, training tool, evaluation.

## Training text

Same two downloads as T23 (`lab/c3/t23-dl/`; oasst1 Apache-2.0 rev `fdf72ae0`, dolly-15k CC BY-SA 3.0 rev `bdd27f4d`), now every
pair instead of 1,500 per source. Built by `tom_t24_prep.py` (selftest), output `lab/c3/t24/`.

- **oasst1:** every English, not deleted assistant message of every English tree, all ranks and every depth (T23: the first
  prompter message and its rank-0 reply only). The prompt is the whole conversation above the reply, rendered in Llama-2-chat's
  multi-turn form `<s>[INST] u1 [/INST] a1 </s><s>[INST] u2 [/INST]` and fed with `C3_HEAD_RENDERED=1`.
- **dolly:** every pair, rendered `<s>[INST] p [/INST]`.
- **Rendering check:** for three single-turn pairs, the rendered path and the tool's own template path give byte-identical
  `.ptok`, `.rbound`, `.arows` and `.a16` (`cmp`). A multi-turn line tokenizes `… 29889 29871 </s> <s> ▁[INST] …`, Meta's
  reference format (answer followed by a space, then EOS, then BOS).
- **Dropped:**

| | oasst1 | dolly |
|---|---|---|
| candidate pairs | 24,640 | 15,011 |
| embedded role marker or special token anywhere in the chain (`<s>`, `</s>`, `<unk>`, `<\|…\|>`, `[INST]`, `[/INST]`, `<<SYS>>`, `### Instruction/Response/Human/Assistant`, `User:`, `Assistant:`, `Human:`, `System:` and upper-case forms) | 68 | 4 |
| prompt equal to a line of the prompt set or the scored prompt (as T23) | 0 | 32 |
| last user message or reply equal to one of T23's 88 held-out sequences | 103 | 55 |
| kept | 24,469 (13,353 of them deeper than the first turn) | 14,920 |

  39,389 pairs, in one seeded random order. Replies cut at 2,000 characters as T23; sequences over 1,024 tokens skipped by the
  tool as T23.

## Held-out split

T23's 88 held-out sequences (the split `c3_eagle_train.py` makes: seeded shuffle, first 3 %) are copied out of T23's Llama-2
training dump into `lab/c3/t24/held.{arows,a16,rbound}` (154 MB; 13,787 reply positions). Check: T23's final layer scores
**0.33778196852107056** on the copy, equal to its epoch-6 held-out value in `lab/c3/head/m21/llama2/draft.json`. Pairs that share
a last user message or reply with them are dropped from the training text (above).

## Tools

- **`tools/c3_eagle_train.py`: three knobs, all off by default.**
  - `--held-dump P`: held-out = every sequence of dump P, and the training dump is not split.
  - `--state S`: resume net, optimiser, schedule, step and history from S when it exists; save S after each epoch.
  - `--total-steps N`: length of the cosine schedule (default: epochs × training sequences, as before).
  - Identity: with all three unset, the old and the new tool (`--max-seqs 8 --epochs 1 --device cpu` on T23's Llama-2 dump)
    give tensor-equal weights and the same `.json` apart from the wall-time field. Selftest unchanged (2.86e-06).
- **`tools/c3_head_dump.cpp`: unchanged** (T23's binary `lab/c3/head/m21/metal/c3_head_dump_t23`).
- **`tom_t24_queue.sh`: the stream.** Shards of 3,000 pairs. For shard k:
  1. dump it (`C3_HEAD_RENDERED=1 C3_HEAD_ALLPOS=2 C3_HEAD_NOTOPK=1 C3_HEAD_REPLY`, Metal, max 1,024 tokens);
  2. train 2 epochs on it with one optimiser and one cosine schedule over the whole run (`--state`, `--total-steps 70000`,
     lr 1e-4 as T23), held-out = T23's 88;
  3. delete its `.a16`.

  Shard k+1 is dumped while shard k trains. A dump starts only with 16 GB free (one shard is about 6.6 GB; 8 GB must stay free).
  The run stops after the shard where the reply positions reach 4.8 M. Then `tom_t20_eagle.py` scores the layer unchanged
  (`T20_LAYER`), as T23.
- **Choice: streamed, fp16, 2 epochs per shard.** Lower-precision storage was not tried. Each shard is seen twice in a row and
  never again: a second global pass would need every shard dumped again (about 11 hours, *estimated* from shard 0's 249 rows per
  second alone).

## Result (added 2026-12-12, lead, from `tom-t24-llama2-out.txt`, `tom-t24-train.log`, `tom-t24-queue.log`; *host*)

12 shards trained (s00 to s11), **5,047,767 reply positions** (10.6 x T23's 477,802), 24 epochs of the schedule. Wall time
2026-12-11 19:05 to 2026-12-12 15:31, about 20.5 hours. Free disk never under 9 GB; 22 GB free after clean-up. The queue
survived a restart of the lead's session (it ran detached); Tom's agent did not, so this section is the lead's.

Held-out (T23's 88 sequences) by shard end: 0.251 (s00), 0.356 (s04), 0.417 (s07), 0.483 (s10), 0.481 (s11). Train top-1
0.498 at the end: no overfit (T23: train 0.773, held-out 0.338). The curve is flat over the last two shards, where the cosine
schedule also ends, so the flattening is not separated from the learning-rate decay.

No system prompt, top-1 | tokens per pass:

| | set | official | phone |
|---|---|---|---|
| T23 layer, Q4_0 (0.48 M) | 0.3862 \| 1.352 | 0.2581 | 0.1935 |
| **T24 layer, Q4_0 (5.05 M)** | **0.5343 \| 1.502** | 0.4516 \| 1.455 | 0.3871 \| 1.333 |
| T24 layer, fp16 | 0.5388 \| 1.507 | 0.4194 | 0.3548 |
| T24 layer, rank-512 sketch, exact over 1,024 / 256 | 0.5393 / 0.5385 | 0.4194 | 0.3548 |
| T24 rule T on top of the Q4_0 layer | 0.5538 \| 1.530 | 0.5484 \| 1.524 | 0.4516 \| 1.391 |
| public layer (T20, Q4_0, sketch) | 0.680 | | 0.645 |
| T3 head (3,000 prompts) | 0.4865 \| 1.437 | 0.2258 | 0.0968 |

**Kill** (Q4_0 layer, no system prompt, set, under 0.55): **met**, 0.5343. Scored as written: rule T on top reaches 0.5538, but
the rule names the layer alone, so it does not pass. Ten times the open text moved Llama-2 from 0.386 to 0.534 (+0.148) and
closed about half of the gap to the public layer's 0.680. B12 is closed on open text at this scale; Yi and DeepSeek do not
follow (the rule's pass branch was not reached).
