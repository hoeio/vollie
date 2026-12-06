#!/bin/sh
# memo-17 T1 (Tom): per-op table of one-token decode graphs, the phone's settings (choice A --repack 0, flash attention,
# q8_0 K and V, 4 threads, no-sub on, GGML_TINY_OP as the app), decode positions 160-191 and 448-479 (-d), three subjects.
# The K/V Hadamard rotation (upstream, on for a quantized KV) is run on (stock) and off (LLAMA_ATTN_ROT_DISABLE=1) in ABBA
# order to price its four f32 MUL_MATs per layer. Every number is *host*.   sh tom_m17_t1.sh <lab dir> <llama-bench>
cd "$1" || exit 1
L=c3/logs/m17; mkdir -p $L
for m in yi15-6b llama2-7b deepseek7b; do for d in 160 448; do for r in 0 1 1 0; do
  echo "== $m d$d rotoff=$r $(date '+%T')"
  env GGML_CPU_PROF=1 GGML_TINY_OP=262144 VOLLIE_Q4_NOSUB=1 LLAMA_ATTN_ROT_DISABLE=$r "$2" -m c3/models/$m-q4_0.gguf --repack 0 \
    -fa 1 -ctk q8_0 -ctv q8_0 -t 4 -p 0 -n 32 -d $d -r 3 2>&1 | grep -E "cpu-prof graphs|tg32"
done; done; done > $L/t1-ops.txt
echo "$(date '+%F %T') t1 done" >> $L/times.txt
