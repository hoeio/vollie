# memo-21 T19 and T20 (Tom, 2026-12-10): every-position dump and the public EAGLE layer on Llama-2

Lead's priority change, 2026-12-10 (owner approved): T19 (Llama-2 only, no training prompts yet) and T20 before the rest of
memo-20's T12 to T17. Every number here is *host* (Apple M4 Pro, Metal for the dumps, CPU torch for the layer; relative
only). Nothing ran on the phone. No training text was downloaded.

## T19: the dump tool

`tools/c3_head_dump.cpp` has three new knobs (all unset = the tool as it was):

| knob | what |
|---|---|
| `C3_HEAD_ALLPOS=1` | n_par 1. Also writes EVERY position, prompt and reply, to `<out>.arows` (int32[5] {prompt, step, argmax, pos, next}; step < 0 for prompt positions, next = the token that follows in the text), `<out>.a16` (final state, post output-norm, as `.h16`), `<out>.l16` (the state below the last layer: `l_out-(n_layer-2)`, read with the scheduler's eval callback) |
| `C3_HEAD_FORCE=f` | one prompt: the reply is the int32 ids of file f (the phone's text) instead of the greedy tokens |
| `C3_HEAD_SYSTEM=f` | a system message (file f) before each user message, through the model's own template |

Built against memo-19's Metal libraries (tree `lab/llama.cpp-c3` at `26f78f925`, copied to `lab/c3/head/m21/metal/lib`).

**Identity (cmp):**
- The official dump with every knob unset gives `.rows .h16 .skip .ptok .topk .gap` byte-identical to memo-19's
  `lab/c3/head/m19/llama2/official.*`. So does the same dump with `C3_HEAD_ALLPOS=1`.
- The set dump with `C3_HEAD_ALLPOS=1` gives `.rows` byte-identical to memo-19's `eval.rows`.
- The phone dump (`C3_HEAD_FORCE` = memo-19's `phone-official.ids`) gives `.rows .h16 .ptok` byte-identical to memo-19's
  `phoneoff.*` (made by `tom_t3_hind` with `T3_FORCED`).
- On every dump, the final state through the full head gives the dump's own argmax on 3,628 of 3,629 set reply rows and on
  every other reply row.

**Dumps** (script `tom_t19_dumps.sh`; data in `lab/c3/head/m21/llama2/`, untracked):

| text | no system prompt: rows (reply rows) | with EAGLE's system prompt |
|---|---|---|
| set (32 prompts, 128 tokens) | 6,701 (3,629) | 10,983 (3,743) |
| scored prompt, host greedy | 217 (32) | 347 (32) |
| phone's R81 text, forced | 217 (32) | 347 (32) |

- EAGLE's training system prompt is copied verbatim from `ge_data_all_llama2chat.py` (EAGLE branch `v1`) into
  `tom_t19_eagle_system.txt`.
- With the system prompt, the host's greedy replies on the set and the scored prompt change, so the "sys" rows are a
  different text. The phone's forced text stays the same tokens.
- Not done: the 500 training prompts, and Yi and DeepSeek (both deferred by the lead).

## T20: yuhuili/EAGLE-llama2-chat-7B on our Llama-2 Q4_0 states

**Checkpoint.**
- Downloaded at revision `44e37ec383348306fe9b1dfe7c79e145c96db3d0` into the new empty directory
  `lab/c3/eagle/dl-llama2chat/`.
- `pytorch_model.bin` is 1,468,043,538 bytes, sha256 `3f1e4f6b…a0ca978b`. LICENSE is Apache-2.0.
- It was loaded only with `torch.load(..., weights_only=True)` (torch 2.14.0), from `tom_t20_eagle.py` kept outside that
  directory and run with `python -I`. It loaded without a refusal.
- Contents: fp32 weights of one decoder layer (`q k v o gate up down`, `post_attention_layernorm`), `fc` (4096 × 8192 plus a
  bias) and `embed_tokens`.

**What the layer reads, taken from EAGLE's source** (cnets1.py, ea_model.py, modeling_llama_kv.py, ge_data v1), not chosen by result:
- **Feature.** The base's last hidden state after the final norm. This is T19's `.a16`, the state the head reads.
- **Input.** `fc(cat(embed(x_{j+1}), f_j))` at draft position j.
- **Embedding.** The base model's `embed_tokens` (EAGLE sets `load_emb=True`), so ours: the file's `token_embd`, dequantized.
  The checkpoint's own embedding gives the same top-1 to 4 decimals.
- **Layer.** One layer with no input norm (index 0), RoPE at θ 10,000 and the draft's own positions, and no final norm.
- **Read-out.** The base lm_head, so ours: `output.weight` (Q6_K, dequantized, at fp16).

`layer()` matches transformers' `LlamaDecoderLayer` to max abs error 0 on a random config. The selftest fails when RoPE is
wrong (θ 500 gives an error of 0.024).

**Score.**
- **First-token agreement:** at reply row j, the layer's token for row j+1 against row j+1's token. These are the same pairs
  as T3's head top-1.
- **Tokens per pass:** width 2, using Ebony's `ebony_fuse21.run`.
- **Rule T on top:** the copy candidate when the context's suffix matches 2 or more earlier tokens (longest match up to 8),
  else the layer (`ebony_fuse21.match`).
- **Cross-check:** the T3 head scored by the same code reproduces memo-21's head and rule T values: 0.4493 / 1.402 → 1.450 on
  the set, 1.185 → 1.333 scored, 1.143 → 1.280 phone.
- **Phone column:** the target is the phone's token, as in T3. The host's argmax is given beside it.

Output: `tom-t20-out.txt`. Each cell is agreement | tokens per pass.

| layer weights, read-out | system prompt | set (3,629 / 3,743 pairs) | scored prompt, host text (31) | phone's text (31) |
|---|---|---|---|---|
| fp16, full head | none | **0.6858** \| 1.653 | **0.7742** \| 1.684 | 0.6452 \| 1.524 (host argmax 0.7097) |
| fp16, full head | EAGLE's | **0.7470** \| 1.726 | 0.6129 \| 1.684 | 0.6129 \| 1.600 (0.6774) |
| Q8_0, full head | none / EAGLE's | 0.6858 / 0.7456 | 0.7742 / 0.6129 | 0.6452 / 0.6129 |
| Q4_0, full head | none / EAGLE's | 0.6800 / 0.7427 | 0.7742 / 0.7097 | 0.6452 / 0.6774 |
| fp16, rank-512 sketch, exact over top 1,024 | none / EAGLE's | 0.6858 / 0.7467 | 0.7742 / 0.6129 | 0.6452 / 0.6129 |
| fp16, rank-512 sketch, exact over top 256 | none / EAGLE's | 0.6856 / 0.7472 | 0.7742 / 0.6129 | 0.6452 / 0.6129 |
| **rule T on top** of fp16, full head | none | 0.6341 \| 1.602 | 0.6774 \| 1.524 | 0.5806 \| 1.524 |
| rule T on top of fp16, full head | EAGLE's | 0.6807 \| 1.662 | 0.5806 \| 1.524 | 0.5484 \| 1.524 |
| for comparison: T3 head, 1,500 prompts | none | 0.4493 \| 1.402 | 0.2581 \| 1.185 | 0.1935 \| 1.143 |
| T3 head, 3,000 prompts (T11) | none | 0.4865 \| 1.437 | 0.2258 \| 1.231 | 0.0968 \| 1.067 |
| T3 head, 3,000 prompts, rule T on top | none | 0.5235 \| 1.476 | 0.4194 \| 1.391 | 0.2581 \| 1.231 |

**Kill** (under 0.60 on the set, or under 0.45 on the scored prompt's host text: B12 falls to its 0.55 row or below):
- **Not met.** The set gives 0.686 without the system prompt and 0.747 with it. The scored prompt gives 0.774 and 0.613. Both
  are above their lines in every arm.
- The published value is 0.73 to 0.81 on fp16 states. On our Q4_0 file's states, without the system prompt it was trained
  with, the set gives 0.686.

**What else this shows:**
- **Rule T on top makes it worse** (−0.05 on the set; −0.06 to −0.10 on the scored and phone texts). The copy candidate is
  less often right than the layer when the match is 2 or longer. Rule T helps the one-state head (+0.04 to +0.19); it should
  not be stacked on the layer as written.
- **Quantising the layer costs little.** Q8_0 is within 0.002 of fp16. Q4_0 costs 0.006 on the set (0.6800 against 0.6858)
  and 0.004 with the system prompt. The scored and phone columns move by single pairs (one pair = 0.032).
- **The rank-512 sketch read-out costs nothing measurable.** Exact over the top 1,024 is equal to the full head to 4 decimals
  (one set pair with the system prompt). Over the top 256 it is within 0.0005.
- **The system prompt** raises the set by 0.061. It lowers the scored prompt from 24 to 19 of 31 and the phone's text from
  20 to 19 of 31. With the system prompt the base answers the set and the scored prompt differently, so those are other texts.
- **The phone's text** is 0.645 against the phone's tokens and 0.710 against the host's argmax on that text.

**Not covered:**
- The layer runs in fp32 arithmetic with fp16 states. Activation quantisation (Q8_0 activations on the CPU) is not modelled.
- Each draft position attends over the base's true features at every earlier position, as EAGLE does after each
  verification.
- Only the first token is scored: no tree, no second draft token.
- The scored and phone columns are 31 pairs each.

## Files

- `tools/c3_head_dump.cpp`: the knobs (tracked file, modified, not committed).
- `campaigns/03-dense15-5pct/reports/memo-21-work/tom_t19_dumps.sh`, `tom_t19_eagle_system.txt`: the T19 dumps.
- `campaigns/03-dense15-5pct/reports/memo-21-work/tom_t20_eagle.py`, with a selftest: the T20 scorer. Its output is
  `tom-t20-out.txt`.
- Untracked data: `lab/c3/head/m21/` (tool, libraries, dumps, identity runs in `llama2/id/`), `lab/c3/eagle/dl-llama2chat/`
  (the checkpoint).
