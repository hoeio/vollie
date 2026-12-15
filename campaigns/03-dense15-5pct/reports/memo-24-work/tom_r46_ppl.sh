#!/bin/sh
# Kit r46 identity (Tom): llama-perplexity per chunk, Llama-2 served Q4_0, 10 chunks at -b 512, -ub 32 and -ub 1, settings as
# tom_r45_ppl.sh (no-sub on, --no-repack, flash attention, q8_0 KV). Run once per build: tag r45 = the r45 sources (build-h45),
# tag r46 = the r46 sources with VOLLIE_C3_R46_PROBE unset (build-h46). Then `sh tom_r46_ppl.sh <lab> cmp`. Every value is *host*.
#   sh tom_r46_ppl.sh <lab dir> <tag> <build dir>  |  sh tom_r46_ppl.sh <lab dir> cmp
cd "$1" || exit 1
L=c3/logs/r46; T=c3/text/wiki.test.raw; mkdir -p $L
if [ "$2" = cmp ]; then
  for s in b512 ub32 ub1; do
    x=$(grep -o '\[[0-9]*\][0-9.]*' $L/r46-$s.log | tr '\n' ' '; grep -o 'Final estimate.*' $L/r46-$s.log)
    y=$(grep -o '\[[0-9]*\][0-9.]*' $L/r45-$s.log | tr '\n' ' '; grep -o 'Final estimate.*' $L/r45-$s.log)
    n=$(grep -o '\[[0-9]*\][0-9.]*' $L/r46-$s.log | wc -l | tr -d ' ')
    [ -n "$x" ] && [ "$x" = "$y" ] && echo "$s chunks=$n identical: $y" || echo "$s DIFFERS"
  done > $L/cmp.txt; cat $L/cmp.txt; exit 0
fi
B=$3/bin/llama-perplexity
run() { s=$1; shift
  grep -q "Final estimate" $L/$TAG-$s.log 2>/dev/null && return
  env -u VOLLIE_C3_R46_PROBE -u VOLLIE_PROBE VOLLIE_Q4_NOSUB=1 $B -m c3/models/llama2-7b-q4_0.gguf -f $T -c 512 -b 512 -ngl 0 --no-repack \
    -fa on -ctk q8_0 -ctv q8_0 --chunks 10 "$@" > $L/$TAG-$s.log 2>&1; }
TAG=$2
run b512 -t 8
run ub32 -t 8 -ub 32
run ub1 -t 4 -ub 1
