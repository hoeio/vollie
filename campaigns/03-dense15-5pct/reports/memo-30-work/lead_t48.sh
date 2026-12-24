#!/bin/sh
# T48 (memo-29, lead, *host*): column rule at 40 % on q, o, gate, up, down plus k alone or v alone; Llama-2 and DeepSeek, 40 chunks,
# -b 512 and -ub 1. T30's build and tool, thresholds thr6 (memo-07). 
# "id" repeats 4 chunks of memo-07's reference (u1-*.log, k and v dense). It did NOT equal it (2026-12-24: another build), so the
# references are run again here in the arms' own build (-ref cells); "id" must equal the first 4 chunks of the -ref cell. Starts when lab/c3/t48/go exists. Run from the repository root.
R=$PWD; D=$R/lab/c3/t48; BIN=$R/lab/llama.cpp-c3/build-kai/bin; T=$R/lab/c3/text/wiki.test.raw; export GGML_KLEIDIAI_SME=0
say() { echo "$(date '+%F %T') $*" >> $D/driver.txt; }
free() { memory_pressure | awk '/free percentage/{gsub("%","",$NF); print $NF}'; }
say waiting; until [ -e $D/go ]; do sleep 20; done
cell() { # tag model ub chunks dense-weights
  grep -q '^RESULT' $D/$1.log 2>/dev/null && return
  while pgrep -x llama-perplexity >/dev/null || [ "$(free)" -lt 40 ]; do sleep 30; done
  say "start $1 free $(free) %"
  C3_DENSE_W=$5 python3 -I $R/tools/c3_colskip.py eval $BIN $R/lab/c3/models/$2-q4_0.gguf $T $4 $3 $R/lab/c3/thr6-$2-q4_0.npz 0.4 all 0 8 > $D/$1.out 2> $D/$1.err
  rc=$?; grep -E '^(RESULT|PERCHUNK)' $D/$1.out > $D/$1.log; say "end $1 rc $rc"
}
cell id-llama2 llama2-7b 512 4 attn_k,attn_v
for u in 512 1; do for m in llama2-7b deepseek7b; do
  cell $m-ub$u-vsparse $m $u 40 attn_k
  cell $m-ub$u-ksparse $m $u 40 attn_v
done; done
for u in 512 1; do for m in llama2-7b deepseek7b; do cell $m-ub$u-ref $m $u 40 attn_k,attn_v; done; done
say "T48 done"
