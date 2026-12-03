#!/bin/sh
# memo-15 host tests (Tom): E-T30, T3, E-T31, E-T32 on patch 0010 + 0014, repack freeze build config. Every value is *host*.
# Resumable: a log with "Final estimate" is skipped. Stock references are the existing freeze / E-T25 logs (not re-run).
# usage: sh tom_host_tests.sh <repo root>
cd "$1/lab" || exit 1
L=c3/logs/m15; T=c3/text/wiki.test.raw; B=llama.cpp-c3h/build/bin; H=c3/heads14
mkdir -p $L
run() { # tag model "ENV=..." args...
  tag=$1 m=$2 envs=$3; shift 3; log=$L/$tag.log
  grep -q 'Final estimate' $log 2>/dev/null && return
  echo "$(date '+%F %T') start $tag" >> $L/times.txt
  env $envs $B/llama-perplexity -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -t 8 -ngl 0 "$@" > $log 2>&1
  echo "$(date '+%F %T') end $tag rc $?" >> $L/times.txt
}
M="yi15-6b llama2-7b deepseek7b"
UP="VOLLIE_UD=1 VOLLIE_UD_MODE=up"; DN="VOLLIE_UD=1 VOLLIE_UD_MODE=down"
dw() { echo "VOLLIE_UD=1 VOLLIE_UD_MODE=downw VOLLIE_UD_CN=$H/$1.dcn.bin"; }
hd() { echo "VOLLIE_HEADS=$H/$1.heads.bin"; }
# identity, knobs unset (stock side: E-T25 id-R-stock-* logs and the freeze -b 512 logs); mode-0 regression against E-T25 UD
run id-llama2-b512 llama2-7b "" --chunks 4; run id-llama2-ub32 llama2-7b "" --chunks 4 -ub 32; run id-llama2-ub1 llama2-7b "" --chunks 2 -ub 1
run id-yi-b512 yi15-6b "" --chunks 4; run id-deepseek-b512 deepseek7b "" --chunks 4
run reg-llama2-ud-ub32 llama2-7b "VOLLIE_UD=1" --chunks 4 -ub 32
# 40-chunk screens, all tests
for m in $M; do
  run $m-heads-b512-40 $m "$(hd $m)" --chunks 40
  run $m-up-ub32-40 $m "$UP" --chunks 40 -ub 32;  run $m-up-ub1-40 $m "$UP" --chunks 40 -ub 1
  run $m-down-ub32-40 $m "$DN" --chunks 40 -ub 32; run $m-down-ub1-40 $m "$DN" --chunks 40 -ub 1
  run $m-downw-ub32-40 $m "$(dw $m)" --chunks 40 -ub 32; run $m-downw-ub1-40 $m "$(dw $m)" --chunks 40 -ub 1
  run $m-heads-ub32-40 $m "$(hd $m)" --chunks 40 -ub 32; run $m-heads-ub1-40 $m "$(hd $m)" --chunks 40 -ub 1
done
# full set -b 512, in the brief's order; E-T32 only where its 40-chunk -b 512 screen passed (<= freeze stock x 1.015)
for m in $M; do run $m-up-b512 $m "$UP"; done
for m in $M; do run $m-down-b512 $m "$DN"; done
for m in $M; do run $m-downw-b512 $m "$(dw $m)"; done
for m in $M; do
  s=$(grep -o '\[40\][0-9.]*' logs/p/ppl-c3f-$m-q4_0-b512-wiki.log)
  h=$(grep -o '\[40\][0-9.]*' $L/$m-heads-b512-40.log)
  if awk -v s="${s#\[40\]}" -v h="${h#\[40\]}" 'BEGIN { exit !(h <= s * 1.015) }'; then run $m-heads-b512 $m "$(hd $m)"
  else echo "$(date '+%F %T') skip $m-heads-b512 (40-chunk screen above 1.015)" >> $L/times.txt; fi
done
echo "$(date '+%F %T') ALL DONE" >> $L/times.txt
