# Memo 17 host tests (Tom): T1 to T4

- **Date / author:** 2026-12-06, tom (`claude-opus-5-5`). Task: [memo-17-rest.md](../memo-17-rest.md) §4, kill lines §2.
- **Host:** Apple M4 Pro (owner's laptop). Every number below is *host* (relative only) or *estimated*; nothing ran on the phone.
- **Tree:** `lab/llama.cpp-c3m17`, kit r44 series state `5f348acd2` plus three new patches (commits `cc1c2aef4`, `cc1b74678`,
  `f40eec56a`, `04ebfdd84`). Host build `build-h`: `GGML_NATIVE=OFF`, `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` (the phone's feature
  set). The run was cut once by a container restart (during `yi15-6b-all-ub32`); the driver is resumable and was resumed at 14:44 KST;
  finished runs were not redone.

## Patches (new c3 series; 0001-cpu-runtime.patch untouched)

| patch | switch (read at every graph start; unset / 0 = stock) | sha256 |
|---|---|---|
| `patches/llama.cpp-c3/0019-q6k-h1.patch` | `VOLLIE_Q6_H1=1` (H1) | `16b50476de643fb4c34f16f709b6af73eaec1026eb6f59bc019ba3767abadf62` |
| `patches/llama.cpp-c3/0020-kv-lock.patch` | `VOLLIE_KV_LOCK=1` (K1), `VOLLIE_RUN` tags the log line | `d76e124d474d11f96dc908f7281ccb7670c8a27d27dcc47a51e5155016a98690` |
| `patches/llama.cpp-c3/0021-fa-q8-kv1.patch` | `VOLLIE_KV1=1` (KV1) | `750a546df83cdf068f927fe2e69ba4c0b2708c86725449f61608432be990303f` |

Checked 2026-12-06: the three apply in order with `git apply --check` on `5f348acd2`, and the result's tree equals `04ebfdd84`
(zero-line diff). `build-h` is current (`llama-perplexity`, `llama-bench` rebuilt clean; only the unrelated `llama-ui-assets` target
fails). The Android build of the series (`lab/c3/m17libs/a/`, `libggml-cpu-android_armv8.2_2.so`) exists for the op count only; no kit
was built. The patches are not yet listed in `patches/llama.cpp-c3/README.md`.

## Results

| test | kill line | result |
|---|---|---|
| T1 op table and naming | bookkeeping | done |
| T2 H1 | stock kit build ≤ 48 vector ops per 128 weights, or host head ratio > 0.92; any chunk differs | **pass** |
| T3 K1 | any chunk differs; lock not released cleanly | **pass** (identity on all three at all settings, every release `unlock_rc=0`; the phone kill line on major faults is not testable on host) |
| T4 KV1 | any chunk differs; host `FLASH_ATTN_EXT` ratio > 0.9 | **pass** |
| all three together | any chunk differs | **pass** |

### Identity (T2, T3, T4)

Driver [tom_m17_ppl.sh](tom_m17_ppl.sh), comparison [tom_m17_cmp.py](tom_m17_cmp.py). Same build, each switch against all switches
off, and all three on; `VOLLIE_Q4_NOSUB=1` everywhere; `-fa on -ctk q8_0 -ctv q8_0 --no-repack -c 512`; `-b 512` and `-ub 32` with
10 chunks, 8 threads; `-ub 1` with 4 chunks, 4 threads (KV1 takes its group walk only when groups ≥ threads). Subjects Yi-1.5-6B,
Llama-2-7B, DeepSeek-7B (Q4_0). Then 32 greedy tokens on the official prompt (`tools/c2_official_prompt.txt`, prompt in one batch,
4 threads, q8_0 KV with flash attention, Yi with `VOLLIE_VOCAB_CONTROL=6`), tool `tools/c3_head_dump.cpp` plus
`mp.use_extra_bufts = false` (scratch copy, as memo-16), linked to this tree; token ids, fp16 hidden states, top-64 ids and logit
gaps compared with `cmp`. The rebuilt dump tool reproduced the earlier `g-yi15-6b-off.*` files byte for byte.

Off arm, final PPL (*host*): Yi 8.9986 / 8.9986 / 8.4177, Llama-2 8.9812 / 8.9812 / 8.0064, DeepSeek 9.6895 / 9.6895 / 7.0408
(`-b 512` / `-ub 32` / `-ub 1`).

| subject | setting | off chunks | `h1` | `lock` | `kv1` | all three |
|---|---|---|---|---|---|---|
| Yi | `-b 512` / `-ub 32` / `-ub 1` | 10 / 10 / 4 | = = = | = = = | = = = | = = = |
| Llama-2 | same | 10 / 10 / 4 | = = = | = = = | = = = | = = = |
| DeepSeek | same | 10 / 10 / 4 | = = = | = = = | = = = | = = = |
| greedy, 32 tokens | ids, hidden fp16, top-64, gaps | | = | = | = | = |

`=`: every per-chunk running PPL value and the final estimate equal to the off arm (string compare of the printed values), greedy
files byte-identical. Output `lab/c3/logs/m17/cmp.txt` ("ALL IDENTICAL").

Bit-level unit check [tom_m17_bits.c](tom_m17_bits.c) (public ggml API, random data, switch off vs on, `memcmp`):
`FLASH_ATTN_EXT` 648 cases (head size 64/128/256, GQA 1/4/8, n_kv 1 to 512, masks with -INF holes, 1 to 4 threads), 0 differ;
Q6_K `MUL_MAT` 12 cases (1 and 7 columns), 0 differ. Log `lab/c3/logs/m17/bits.log`.

### T1: one-token graph (*host*)

Per-op profile (`GGML_CPU_PROF=1`, `llama-bench -p 0 -n 32 -d 160 / 448 -r 3`, 4 threads, choice A, q8_0 KV, flash attention, no-sub
on, `GGML_TINY_OP=262144`), medians of 6 lines per cell, µs per token (compute + wait). `rotoff` = upstream's K/V Hadamard rotation
disabled (`LLAMA_ATTN_ROT_DISABLE=1`, a numerics change; priced only). Driver [tom_m17_t1.sh](tom_m17_t1.sh), parser
[tom_m17_t1.py](tom_m17_t1.py), log `lab/c3/logs/m17/t1-ops.txt`.

| model | pos | rotoff | graph | ffn | attn MUL_MAT | head | FLASH_ATTN_EXT | FA share |
|---|---|---|---|---|---|---|---|---|
| Yi | 160 | 0 / 1 | 35407 / 34901 | 23697 / 23585 | 7052 / 6857 | 2216 / 2195 | 1748 / 1712 | 0.049 |
| Yi | 448 | 0 / 1 | 39741 / 39250 | 24507 / 24370 | 7236 / 7084 | 2281 / 2276 | 4977 / 4950 | 0.125 |
| Llama-2 | 160 | 0 / 1 | 47449 / 47241 | 27805 / 27882 | 14432 / 14254 | 1306 / 1312 | 3014 / 3043 | 0.064 |
| Llama-2 | 448 | 0 / 1 | 54554 / 54955 | 29127 / 29449 | 15078 / 15020 | 1373 / 1389 | 8202 / 8330 | 0.150 |
| DeepSeek | 160 | 0 / 1 | 51960 / 50875 | 28495 / 28210 | 14782 / 14418 | 4543 / 4505 | 3014 / 3003 | 0.058 |
| DeepSeek | 448 | 0 / 1 | 54069 / 53277 | 27014 / 26923 | 14020 / 13781 | 4305 / 4285 | 7646 / 7581 | 0.141 |

Other ops together (RMS_NORM, GLU, ROPE, ADD, SET_ROWS, GET_ROWS) are under 0.7 ms per token on host in every cell.

**Naming** (tool [tom_graph_names.cpp](tom_graph_names.cpp), the scheduler's eval callback on one decode token after a 160 / 500
token prompt; lists `lab/c3/logs/m17/t1-names-<subj>-<pos>.txt`; the two positions give the same node list):

- Nodes: 1,385 (Yi, Llama-2, 32 layers), 1,299 (DeepSeek, 30 layers). Llama-2 counts: 384 RESHAPE, 353 MUL_MAT, 160 VIEW,
  96 PERMUTE, 65 SET_ROWS, 65 RMS_NORM, 65 MUL, 64 ROPE, 64 ADD, 32 SWIGLU, 32 FLASH_ATTN_EXT, 4 GET_ROWS, 1 DUP.
- `MUL_MAT` per layer (11): `Qcur-L` / `Kcur-L` / `Vcur-L` / `attn_out-L` on `blk.L.attn_{q,k,v,output}.weight` (Q4_0),
  `ffn_gate-L` / `ffn_up-L` / `ffn_out-L` on `blk.L.ffn_{gate,up,down}.weight` (Q4_0), and **four unnamed f32 `MUL_MAT`s**
  (`node_<n>`, src0 `attn_inp_k_rot` twice and `attn_inp_v_rot` twice): upstream's Hadamard rotation of Q/K and V/output for a
  quantized KV. Plus `result_output` on `output.weight` (Q6_K). So 32 × 11 + 1 = 353 (DeepSeek 30 × 11 + 1 = 331).
- `GET_ROWS` (4 per graph, none per layer): `embd` and `node_1` on `token_embd.weight` (Q4_0), and two output-row selections on the
  last layer (`attn_out-<last>`, `l_out-<last-1>`, f32).
- Bookkeeping consequence: the rotation's 128 (DeepSeek 120) f32 `MUL_MAT`s are inside Bonnie's "attention projections" row; on host
  they are 0.2 to 0.4 ms per token of `MUL_MAT` (rotoff rows). Removing them is a numerics change and is not proposed here.

### T2: H1, leaner exact Q6_K head dot

- Identity: see above (`h1` rows; greedy files).
- **Op count** (`llvm-objdump` of `ggml_vec_dot_q6_K_q8_K`, `libggml-cpu-android_armv8.2_2.so`, NDK build of this series; counter
  [tom_m17_ops.py](tom_m17_ops.py); one loop body = one 256-weight super-block; per 128 weights; disassembly in
  `lab/c3/m17libs/q6.s` and `q6-r44.s`):

| loop | vector ops | of which `movi` | vector ops without `movi` | loads | scalar |
|---|---|---|---|---|---|
| stock, kit r44 build | 68.0 | 8.5 | 59.5 | 17.0 | 18.0 |
| stock, this build | 69.5 | 10.5 | 59.0 | 17.0 | 17.0 |
| H1, this build | 51.5 | 8.5 | 43.0 | 10.0 | 7.5 |

  The stock kit build has 68 (59.5 without zeroing moves), well over the 48-op kill line. H1 is 43 without the `movi`s (memo: ≈ 42);
  the compiler re-zeroes an accumulator before every `sdot` (16 per super-block), which the memo's count left out.
- **Host head time** (`head=` of the per-op profile, positions 160 to 191, ABBA, 6 lines per arm; [tom_m17_speed.sh](tom_m17_speed.sh),
  [tom_m17_speed.py](tom_m17_speed.py), `lab/c3/logs/m17/speed.txt`):

| model | threads | head off µs | head on µs | ratio | graph ratio |
|---|---|---|---|---|---|
| Yi | 1 | 7681 | 6019 | 0.784 | 0.982 |
| Yi | 4 | 2186 | 1773 | 0.811 | 0.993 |
| Llama-2 | 1 | 3848 | 3016 | 0.784 | 0.991 |
| Llama-2 | 4 | 1075 | 864 | 0.803 | 0.980 |
| DeepSeek | 1 | 12289 | 9622 | 0.783 | 0.977 |
| DeepSeek | 4 | 3393 | 2749 | 0.810 | 0.980 |

  Ratio 0.78 to 0.81 on all three, under the 0.92 kill line. Applied to the device head times of memo-17 §1 (11.5 / 5.8 / 18.4 ms),
  0.8 would give about −2.3 / −1.2 / −3.7 ms per token (*estimated*; the phone's ratio is not measured).

### T3: K1, KV `mlock`

- Code: `mlock` of the used prefix `[0, used_max_p1)` of each layer's K and V (stream 0), grown after every `apply_ubatch`, only the
  new pages; on the first failure growth stops until the next clear; released (`munlock` of the whole prefix) in `clear()` before
  0008's `MADV_DONTNEED` and in the destructor; one `c3-kvlock` line per release (run tag, rows, bytes, calls, fails, errno, unlock
  rc, µs). Not covered: `seq_rm` does not shrink the lock (grows only until clear), one stream only.
- Release: every `c3-kvlock` line of every run has `unlock_rc=0` (PPL runs: one line per chunk plus one at the destructor, 0 failures, largest lock 17.8 MB Yi / 142.6 MB Llama-2 / 133.7 MB
  DeepSeek at 512 cells, host memlock unlimited; greedy runs: one line each, 58 to 65 rows).
- Lock limit (Android's default 64 MiB, simulated with `ulimit -l 65536`, Llama-2, 2 chunks, logs `lock-limit2-b512.log`,
  `lock-limit2-ub1.full.log`): `-b 512` locks 66,846,720 bytes then fails (errno 35, `EAGAIN` on macOS), `-ub 1` stops at
  **241 rows** (67,108,864 bytes; memo: ≈ 240); `unlock_rc=0` in both, per-chunk PPL equal to the off arm (5.8076, 6.3522), last
  context released by the destructor (line printed). Yi's whole 512-cell q8_0 KV is 17.8 MB (no failure); Llama-2 and DeepSeek
  (no GQA) need 142.6 MB for 512 cells.
- Not covered on host: the kill line "token-1 major faults stay > 2,000, or file pages displaced" is a phone measurement.

### T4: KV1, exact q8_0 flash-attention loop

- Identity: see above (`kv1` rows; greedy files) and the 648-case unit check.
- **Host `FLASH_ATTN_EXT` time** (4 threads, ABBA, 6 lines per arm, same log):

| model | positions | FA off µs | FA on µs | ratio | graph ratio |
|---|---|---|---|---|---|
| Yi (GQA 8) | 160 to 191 (mean 176) | 1710 | 713 | 0.417 | 0.976 |
| Yi | 448 to 479 (mean 464) | 4816 | 1798 | 0.373 | 0.928 |
| Llama-2 (no GQA) | 176 | 2655 | 2131 | 0.803 | 0.990 |
| Llama-2 | 464 | 6985 | 5393 | 0.772 | 0.966 |
| DeepSeek (no GQA) | 176 | 2490 | 1986 | 0.798 | 0.984 |
| DeepSeek | 464 | 6511 | 5042 | 0.774 | 0.967 |

  All ratios under the 0.9 kill line. Without GQA the gain is the removed V32 scratch row and the fused dequantisation only.

## Not covered

- Any phone number: device head ratio, device FA ratio, token-1 major faults with K1, file-page displacement (K1's kill line). These
  need a kit and a pre-registered round.
- Full-set perplexity (10 / 4 chunks only; the full wikitext-2 set belongs on the owner's run).
- K1 with more than one stream, and shrinking on `seq_rm`.
- Thermal and clock interaction on the phone; host graph ratios are not phone tok/s.
- `patches/llama.cpp-c3/README.md` entries for 0019 to 0021 (for Annie or the next build).

## Files

Logs `lab/c3/logs/m17/` (`<subj>-<arm>-<b512|ub32|ub1>.log`, `g-<subj>-<arm>.*`, `t1-ops.txt`, `t1-names-*.txt`, `speed.txt`,
`bits.log`, `lock-limit2-*.log`, `times.txt`; `pre-dtor/` holds the lock / all runs of 0020 before the destructor release was added,
superseded). Scripts in this folder: `tom_m17_ppl.sh`, `tom_m17_cmp.py`, `tom_m17_t1.sh`, `tom_m17_t1.py`, `tom_m17_speed.sh`,
`tom_m17_speed.py`, `tom_m17_ops.py`, `tom_m17_bits.c`, `tom_graph_names.cpp`.
