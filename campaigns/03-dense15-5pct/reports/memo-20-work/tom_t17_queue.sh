#!/bin/sh
# memo-20 T17, Tom: B7's numerics (patch c3 0023, VOLLIE_X3_EMU_B7) with llama-perplexity, *host*. Run from the repository root.
# 1. identity: tree lab/llama.cpp-c3t20 (c3 0001-0014 + 0023) with every knob unset against the stock build lab/llama.cpp-c3/build,
#    -b 512 (4 chunks), -ub 32 (4), -ub 1 (2), Llama-2 and Yi.
# 2. 40 chunks at -b 512: same-build stock (knobs unset), lane (VOLLIE_X3_EMU=2), lane + B7 (VOLLIE_X3_EMU_B7=0.42).
# 3. -ub 1: 10 chunks (DEVIATION 2026-12-10 23:10: the host ran at load 40 to 50 from other work; a stock 2-chunk -ub 1 run took
#    13 min, so 40 emulated -ub 1 chunks would take most of a day per subject): same-build stock and lane + B7.
# One run at a time, -t 8 -ngl 0. Logs: lab/c3/logs/t20/.
R=$(pwd); L=$R/lab/c3/logs/t20; W=$R/lab/c3/text/wiki.test.raw
S=$R/lab/llama.cpp-c3/build/bin; N=$R/lab/llama.cpp-c3t20/build/bin
run() { tag=$1; bin=$2; m=$3; e=$4; shift 4   # e: env assignments for this run only ("-" = none)
  [ -f $L/$tag.log ] && grep -q "Final estimate" $L/$tag.log && return
  env -u VOLLIE_X3_EMU -u VOLLIE_X3_EMU_B7 $( [ "$e" != - ] && echo "$e" ) $bin/llama-perplexity -m $R/lab/c3/models/$m-q4_0.gguf -f $W -c 512 -t 8 -ngl 0 "$@" > $L/$tag.log 2>&1
  echo "$tag $(date +%T) $(grep -o 'Final estimate.*' $L/$tag.log)"; }
for m in llama2-7b yi15-6b; do
  for st in "b512:-b 512 --chunks 4" "ub32:-b 512 -ub 32 --chunks 4" "ub1:-b 512 -ub 1 --chunks 2"; do
    k=${st%%:*}; a=${st#*:}
    run id-stock-$m-$k $S $m - $a
    run id-c3t20-$m-$k $N $m - $a
  done
done
for m in llama2-7b yi15-6b; do
  run s40-$m-b512 $N $m - -b 512 --chunks 40
  run b7-$m-b512 $N $m "VOLLIE_X3_EMU=2 VOLLIE_X3_EMU_B7=0.42" -b 512 --chunks 40
  run lane-$m-b512 $N $m VOLLIE_X3_EMU=2 -b 512 --chunks 40
done
for m in llama2-7b yi15-6b; do
  run s10-$m-ub1 $N $m - -b 512 -ub 1 --chunks 10
  run b7-$m-ub1 $N $m "VOLLIE_X3_EMU=2 VOLLIE_X3_EMU_B7=0.42" -b 512 -ub 1 --chunks 10
done
echo "t17 done $(date +%T)"
