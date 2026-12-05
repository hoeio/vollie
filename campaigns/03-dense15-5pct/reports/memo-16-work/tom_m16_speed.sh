#!/bin/sh
# memo-16 E-T34 host half and E-T35 (Tom). Every number is *host* (direction only). Run on a quiet machine.
#   sh tom_m16_speed.sh <lab dir> <tom_rows binary>
# E-T34: llama-bench decode (-p 0 -n 64, 3 reps per invocation), choice A (--repack 0), switch off (A) / on (B) in
# ABBA order per model and thread count, 1 and 4 threads. E-T35: tom_rows at 1 and 4 threads.
cd "$1" || exit 1
L=c3/logs/m16; B=llama.cpp-c3ns/build-h/bin/llama-bench
for t in 1 4; do
  for m in yi15-6b llama2-7b deepseek7b; do
    for e in 0 1 1 0; do
      echo "== $m t$t nosub=$e $(date '+%T')"
      env VOLLIE_Q4_NOSUB=$e $B -m c3/models/$m-q4_0.gguf --repack 0 -p 0 -n 64 -r 3 -t $t -o jsonl 2>/dev/null
    done
  done
done > $L/speed-et34.jsonl.txt
for t in 1 4; do "$2" c3/bench $t 40 12 > $L/rows-et35-t$t.txt; done
echo "$(date '+%F %T') speed done" >> $L/times.txt
