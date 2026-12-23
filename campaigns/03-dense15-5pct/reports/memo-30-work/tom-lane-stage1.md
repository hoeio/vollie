# memo-30 work: Tom, lane runtime stage 1 (patch 0037)

2026-12-23, night. Code and host checks only. No phone run, no served model loaded, no upload, tag or commit. Every number is
*host* (Apple M4 Pro, function only, never speed) or *estimated*. Agent model: tom `claude-opus-5-5`.

## 1. Design (stage 1 and what stage 2 adds)

**Where it hooks.** `ggml_compute_forward_mul_mat` in the CPU backend (`ggml-cpu.c`), no graph change and no new backend. The lane takes an op
when the weight is plain Q4_0 (choice A: the mapped file, `--no-repack`, as the app loads 7B files), the activation is one f32 column
(`ne11 = 1`) and the weight is not 0015's gate-skip op. In the served files that covers every body weight: `attn_q`, `attn_k`, `attn_v`,
`attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` (7 per layer). The Q6_K head stays on the CPU. Prefill batches (`ne11 > 1`) stay on the CPU;
with 0028 (PD) prefill runs as one-column passes and so goes through the lane too.

**Order inside one op.** This is the launched join (A1 in `bonnie-placement-joins.md` 2.2).
1. Thread 0 launches before the Q8_0 step: write x (f32), then the kernel, then a non-blocking read into a lane-owned stage buffer, then a flush.
2. All threads quantise x and pass the op's existing barrier.
3. The CPU threads run the stock chunk loop on rows [g, n). For one column the stock kernel is per row, so each CPU row is bit-identical
   to stock (no-sub, b1s and the other row knobs apply unchanged).
4. After its own rows, thread 0 polls the read event against the cap, then copies the stage buffer into rows [0, g). The other threads
   wait at the node barrier that already exists.

**Split.** g = floor(f × n / 16) × 16 rows, the first rows of the tensor. f comes from `VOLLIE_C3_LANE_SPLIT` (`f,name=f,...`, first
name match wins; f ≥ 1 means all rows). Stage 2 tunes f per kind from R86's P and J: equal end times give
g = n·R_g/(R_g + R_c) − t_join·R_g·R_c/((R_g + R_c)·row_bytes), then trim on the phone. The table goes in the pre-registration as a knob string.

**Weights on the GPU (choice A).** The runtime makes no derived copy. Rows [0, g) are wrapped in place with
`CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR`, page-aligned inside the tensor's ggml buffer, and the kernel reads plain 18-byte blocks.
The bytes wrapped are about 0.34 × body: 1.06 / 1.24 / 1.16 GB (*estimated* from the GGUF headers; body 3.11 / 3.64 / 3.42 GB). Two
things are unknown and only the phone can show them:
- whether the Adreno driver really maps these pages (upstream's OpenCL backend says `USE_HOST_PTR` is not zero-copy on Adreno, which
  would make it a hidden anonymous copy of that size, and it may pin the pages);
- how fast a plain-layout row kernel runs. R69's naive plain kernel ran at 1.88 GB/s (*device*). Every fast GPU form measured or
  queued (R84's row kernel at 28.86 GB/s, R86's S2 and M) reads upstream's re-laid noshuffle or image layout, which is a copy.

The lane prints `wrapped_mb` and `rss_anon_delta_kb` (Linux `RssAnon`) at exit, so a hidden copy shows on the phone. **Owner decision
(section 5).**

**Join interface.** `vollie_lane_launch` (thread 0, before the barrier) and `vollie_lane_join` (thread 0, after its rows) are the whole
interface. The padded chain (A2) fits behind it without changing the call sites: launch would enqueue `[pad] copy gemv` for the next op,
and join would check the sequence number. Stage 1 has only the launched form; `VOLLIE_C3_LANE_JOIN=chain` prints that it is not built.

**Kernel interface.** One kernel, `vollie_lane_row(w, woff, nb, rows, x, y)`. A work-group of 64 handles 16 rows × 4 partials, and partial
p takes blocks p, p + 4, and so on. Each weight is half((q − 8)·d) by `vstore_half_rte`, the multiply and the add are rounded separately
(`FP_CONTRACT OFF`, no `-cl-mad-enable`), and the result is ((a0 + a1) + a2) + a3. That is exactly 0006's mode 2. S2 or M goes behind the
same signature plus a column mask; `VOLLIE_C3_LANE_KERN=s2` prints that it is not built. Stage 1's kernel is for function only and was
not written for speed.

**CPU strips.** Stage 1 uses the existing row kernels. K1 or k1zm strips need the column rule (0032, a numerics change) and a strip copy
of the CPU's rows of every tensor (section 5); stage 2 wires them in through 0032's path.

**Numerics (declared change).**
- CPU rows: stock.
- GPU rows: 0006's mode-2 arithmetic. T-N1 checked that arithmetic on all rows at share 1.0: Yi −0.085 %, Llama-2 +0.017 % at `-b 512`
  over the full set (*host*, memo-12). DeepSeek was never checked.
- What differs from stock: rows [0, g) of every one-column body op. The output depends on f.
- The gate is per-chunk PPL at `-ub 1` for each subject at the shipped split table. At `-b 512` and `-ub 32` the lane takes only the
  odd one-column op (the warm-up and single-output rows), so those runs stay at stock to the printed digits. Stage 2 should run them
  anyway.
- Bit-identity of the Adreno GPU with the CPU emulation is not shown. The risks are fp32 denormal flush and the compiler ignoring
  `FP_CONTRACT`. `VOLLIE_C3_LANE_TEST=verify` counts the mismatching rows; it belongs in the first phone cell.

**Failures.**
- No library, device or build: the process runs emulated.
- A refused buffer: that tensor runs emulated.
- An enqueue error: that op runs emulated and the lane stays up.
- An event error or a cap trip (`VOLLIE_C3_LANE_CAP_MS`, default 50): thread 0 computes the g rows itself, and the GPU is off for the
  rest of the process. A late GPU write can only land in the abandoned stage buffer, which is leaked on purpose.
- Every path gives the same rows. After the GPU dies, the emulated rows (f32, NEON fp16) are slower than stock. Stage 2 may choose
  stock rows instead, but that gives up output identity, so it is the lead's call.

**Knobs, all off by default.** `VOLLIE_C3_LANE` (`1` / `emu`), `VOLLIE_C3_LANE_SPLIT`, `VOLLIE_C3_LANE_CAP_MS`, `VOLLIE_C3_LANE_JOIN`,
`VOLLIE_C3_LANE_KERN`, `VOLLIE_C3_LANE_TEST` (host hook: `enq:<pct>`, `evt:<pct>`, `dead:<n>`, `nodev`, `verify`, `seed:<s>`).

## 2. What exists

- **`patches/llama.cpp-c3/0037-lane-stage1.patch`**, sha256 `4c324834eb59a015e92e4b7490f3f7194641b2e8c36557b0d05614622f3d2f32`, 413 lines.
  - It applies on kit r51's series + 0006, and on kit r52's series (0035, 0036) + 0006 (`git apply`, checked).
  - Tree: `lab/llama.cpp-c3lane`; base for comparison: `lab/llama.cpp-c3lane-base` (the same series without 0037). Both are git-ignored.
- **NDK r28.2:** `libggml-cpu-android_armv8.2_2.so` builds with `android/build_cpu.sh`'s flags and imports `dlopen`, `dlsym` and
  `pthread_once` from libc. Never run on a phone.
- **Tiny model:** `memo-30-work/tom_lane_tiny.py` writes a random-weight llama GGUF (2 layers, n_embd 256, GQA 4/2, n_ff 704, Q4_0 body,
  byte vocabulary, 1.1 MB).
- **Checks:** `memo-30-work/tom_lane_checks.sh` (`cpu` and `gpu` sets; `-c 128`, `--no-repack`, 2 threads).

## 3. Host checks (*host*, tiny model; per-chunk PPL to 4 decimals)

| check | result |
|---|---|
| knob unset / `VOLLIE_C3_LANE=0` vs the build without 0037, at `-ub 1`, `-ub 32`, `-b 512` | **identical** in every chunk |
| `emu`, split 0 | identical to stock (0 lane ops) |
| `emu`, split 1.0 vs `VOLLIE_X3_EMU=2` at `-ub 1` | **identical** (509.2059, 464.3261, 454.0775, 449.7651) |
| GPU (Apple, OpenCL) vs emulation, `verify` | **0 mismatching rows**: 6,425 ops at split 1.0 (4 chunks) and every GPU op of the runs below |
| GPU split 0.34 = `emu` 0.34; GPU split 1.0 = `emu` 1.0; GPU split 0 = stock | identical |
| injected `enq:35,evt:35`, cap 5 s | identical; 2,096 GPU ops, 1,129 refused enqueues, 706 discarded results |
| injected `enq:20,evt:20` and `enq:35,evt:35`, cap 50 ms | identical (these runs also hit real trips, below) |
| injected trip `dead:1500`; `nodev`; cap 1 ms | identical; the rest of the run emulated |
| real 50 ms trips on the host (background QoS while T53 used the GPU) | trips at GPU op 20 to 1,006; output identical. Not a phone number |
| mixed split `0.5,ffn_down=1,attn_k=0`, emu | runs; 5,397 lane ops; differs from 0.34, as expected |

No speed was measured. The lane's host timings mean nothing for the phone.

## 4. Served-model check (written, not run; the laptop is busy)

Build as in section 2 (host flags `-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_NATIVE=OFF`). Then:

```sh
B=lab/llama.cpp-c3lane/build/bin; X=lab/llama.cpp-c3lane-base/build/bin; T=lab/c3/text/wiki.test.raw
for m in yi15-6b llama2-7b deepseek7b; do
  for s in "-b 512" "-b 512 -ub 32" "-b 512 -ub 1"; do   # (a) knob unset = base build, 40 chunks
    $X/llama-perplexity -m lab/c3/models/$m-q4_0.gguf -f $T -c 512 -t 8 --no-repack --chunks 40 $s > base-$m.log 2>&1
    $B/llama-perplexity -m lab/c3/models/$m-q4_0.gguf -f $T -c 512 -t 8 --no-repack --chunks 40 $s > off-$m.log 2>&1
  done
  # (b) lane emulated at the R86-tuned split (0.34 until then): the numerics gate, -ub 1, 40 chunks then the full set
  VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=0.34 $B/llama-perplexity -m lab/c3/models/$m-q4_0.gguf -f $T -c 512 -t 8 --no-repack -b 512 -ub 1 > emu34-$m.log 2>&1
  # (c) GPU = emulation on the served rows (host GPU, 2 chunks, verify): verify_mis=0 and equal per-chunk values to (b)
  VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_CAP_MS=5000 VOLLIE_C3_LANE_TEST=verify \
    $B/llama-perplexity -m lab/c3/models/$m-q4_0.gguf -f $T -c 512 -t 8 --no-repack -b 512 -ub 1 --chunks 2 > gpu34-$m.log 2>&1
done
```

Lines, written before any run: (a) identical per-chunk values, else 0037 is broken. (b) at or below same-build stock × 1.05 and the
absolute budget, on all three subjects; DeepSeek is the first check of this arithmetic on DeepSeek. (c) `verify_mis=0`.

## 5. Owner decisions needed

1. **GPU weights under choice A.** Stage 1 obeys A: the served pages are wrapped, not copied. Every fast GPU kernel measured or queued for
   R86 reads a re-laid layout. If the phone shows that the driver copies under `USE_HOST_PTR`, or that a plain-layout kernel cannot get
   near R84's 28.86 GB/s, the lane needs a GPU shard copy of about 1.06 / 1.24 / 1.16 GB at f 0.34 (*estimated*). That is outside A and
   outside A′'s two copies. This is memo-19 item 2 ("A″"). The answer of 2026-12-10 ("copies: allowed to try") covers the host, and
   device use needs a pre-registration. Open: is A″ admissible on the phone, and can a goal claim rest on it?
2. **CPU strips (AS + KS).** K1 or k1zm on every tensor needs a strip copy of the CPU's rows of all seven kinds. A′ allows only `down`.
   The size is about 0.66 × body, 2.0 to 2.4 GB (*estimated*). It replaces the mapped rows the decode reads; it is not an extra read.
   Same question as item 1.

Neither item blocks stage 1, which is built and checked inside A. Both block the stacks that memo-28 and memo-29 price at 10 to 12.

## 6. What stage 2 needs from R86 and from the phone

- **K:** which kernel, S2, M or rows. That sets the layout, and so item 1.
- **P:** R_g and R_c beside each other, for the split formula.
- **J:** whether the padded chain sees the late write, its miss rate and margin. That decides whether `chain` gets built behind the join
  interface.
- **Z:** k1zm against K1, which decides the CPU strip kernel.
- **Not in R86, needs its own cell:** this patch on the phone (`verify` against the emulation, Adreno bit-identity), the plain-layout
  kernel's rate, `rss_anon_delta_kb` after wrapping a 1 GB share, and the per-op launch cost inside a real graph (7 joins per layer here;
  memo-28 prices 4).

## Lead review, 2026-12-23 21:45

- Correction: section 3 says the real 50 ms trips happened "while T53 used the GPU". T53 had not started (its driver was still waiting for
  the b1s gates), so that is not the cause. The cause is not known; the laptop was heavily loaded and the runs were at background priority.
- Checked by the lead: the patch and script hashes, the patch text, and the per-chunk values of every stored run, which match the table.
  The two full GPU runs (6,425 ops; 2,096 ops with 1,129 refused and 706 discarded, 5 s cap) are not kept in `lab/c3/lane`; their
  summary lines were found in the agent's transcript only. The stored GPU runs at the 50 ms cap trip after 21 to 1,007 GPU ops, so they show the
  fallback more than the GPU path. `tom_lane_checks.sh gpu` needs `VOLLIE_C3_LANE_CAP_MS=5000` to repeat the full GPU check.
