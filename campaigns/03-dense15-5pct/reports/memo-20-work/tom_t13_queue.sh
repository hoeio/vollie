#!/bin/sh
# memo-20 T13, Tom: G2's numerics (patch c3 0026: VOLLIE_REENC=g2 weights at load, VOLLIE_ACT64=1 activations) with
# llama-perplexity, *host*. Run from the repository root. Build lab/llama.cpp-c3t20/build-e6 (repack and llamafile off: every
# Q4_0 product through the one-row vec_dot path, whose activations are quantised by quantize_row_q8_0, the hooked function).
# Comparator: the same build, knobs unset. Both arms -lm none (no mmap; this tree has no --no-mmap flag: the first start, 00:55, failed on it). 40 chunks at -b 512, then 10 chunks at -ub 1 (DEVIATION: host
# load 40 to 50 from other work; see tom_t17_queue.sh), Yi / Llama-2 / DeepSeek; -t 4.
R=$(pwd); L=$R/lab/c3/logs/t20; W=$R/lab/c3/text/wiki.test.raw; N=$R/lab/llama.cpp-c3t20/build-e6/bin
run() { tag=$1; e=$2; m=$3; shift 3
  [ -f $L/$tag.log ] && grep -q "Final estimate" $L/$tag.log && return
  env -u VOLLIE_E6 -u VOLLIE_REENC -u VOLLIE_ACT64 $( [ "$e" != - ] && echo "$e" ) $N/llama-perplexity -m $R/lab/c3/models/$m-q4_0.gguf -f $W -c 512 -t 4 -ngl 0 -lm none "$@" > $L/$tag.log 2>&1
  echo "$tag $(date +%T) $(grep -o 'Final estimate.*' $L/$tag.log)"; }
for st in "b512:-b 512 --chunks 40" "ub1:-b 512 -ub 1 --chunks 10"; do
  k=${st%%:*}; a=${st#*:}
  for m in yi15-6b llama2-7b deepseek7b; do
    run g2s-$m-$k - $m $a
    run g2-$m-$k "VOLLIE_REENC=g2 VOLLIE_ACT64=1" $m $a
  done
done
echo "t13 done $(date +%T)"
