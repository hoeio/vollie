#!/bin/sh
# memo-20 T12, Tom: E6 (patch c3 0025, VOLLIE_E6=1) identity with llama-perplexity, *host*. Run from the repository root.
# Build lab/llama.cpp-c3t20/build-e6: GGML_CPU_REPACK=OFF and GGML_LLAMAFILE=OFF, so every Q4_0 product (prefill and decode)
# goes through the one-row vec_dot path that E6 hooks (the plain-row path 0017 replaces on the phone). Comparator: the same
# build with VOLLIE_E6 unset. -b 512 (4 chunks), -ub 32 (4), -ub 1 (2); Llama-2 and Yi; -t 4 (beside T17's queue).
R=$(pwd); L=$R/lab/c3/logs/t20; W=$R/lab/c3/text/wiki.test.raw; N=$R/lab/llama.cpp-c3t20/build-e6/bin
run() { tag=$1; e=$2; m=$3; shift 3
  [ -f $L/$tag.log ] && grep -q "Final estimate" $L/$tag.log && return
  env -u VOLLIE_E6 $( [ "$e" != - ] && echo "$e" ) $N/llama-perplexity -m $R/lab/c3/models/$m-q4_0.gguf -f $W -c 512 -t 4 -ngl 0 "$@" > $L/$tag.log 2>&1
  echo "$tag $(date +%T) $(grep -o 'Final estimate.*' $L/$tag.log)"; }
for m in llama2-7b yi15-6b; do
  for st in "b512:-b 512 --chunks 4" "ub32:-b 512 -ub 32 --chunks 4" "ub1:-b 512 -ub 1 --chunks 2"; do
    k=${st%%:*}; a=${st#*:}
    run e6s-$m-$k - $m $a
    run e6-$m-$k VOLLIE_E6=1 $m $a
  done
done
echo "t12 done $(date +%T)"
