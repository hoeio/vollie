#!/bin/sh
# memo-17 T2 / T4 host timing (Tom), quiet machine. Every number is *host* (direction only).
# llama-bench decode with the per-op profile (GGML_CPU_PROF=1, one line per 32 graphs), the phone's settings (choice A,
# flash attention, q8_0 K and V, no-sub on, GGML_TINY_OP as the app). Switch off (0) / on (1) in ABBA order per cell.
#   T2: VOLLIE_Q6_H1, the head's MUL_MAT ("head="), 1 and 4 threads, positions 160-191.
#   T4: VOLLIE_KV1, FLASH_ATTN_EXT, 4 threads, positions 160-191 and 448-479 (mean 176 and 464).
#   sh tom_m17_speed.sh <lab dir>
cd "$1" || exit 1
L=c3/logs/m17; B=llama.cpp-c3m17/build-h/bin/llama-bench
cell() { echo "== $1 $2=$3 t$4 d$5 $(date '+%T')"
  env GGML_CPU_PROF=1 GGML_TINY_OP=262144 VOLLIE_Q4_NOSUB=1 $2=$3 $B -m c3/models/$1-q4_0.gguf --repack 0 -fa 1 -ctk q8_0 \
    -ctv q8_0 -t $4 -p 0 -n 32 -d $5 -r 3 2>&1 | grep -E "cpu-prof graphs|tg32"; }
for m in yi15-6b llama2-7b deepseek7b; do
  for t in 1 4; do for e in 0 1 1 0; do cell $m VOLLIE_Q6_H1 $e $t 160; done; done
  for d in 160 448; do for e in 0 1 1 0; do cell $m VOLLIE_KV1 $e 4 $d; done; done
done > $L/speed.txt
echo "$(date '+%F %T') speed done" >> $L/times.txt
