#!/bin/sh
# Kit r45 identity (Tom): the r45 tree (c3 0001-0022 with 0022's markers) at all switches off and at R81's m17 arm
# (VOLLIE_Q6_H1 VOLLIE_KV_LOCK VOLLIE_KV1 on), no-sub on in both; settings as tom_m17_ppl.sh. Compared per chunk with
# memo-17's off logs (c3/logs/m17/<subj>-off-*.log). Every value is *host*. Resumable.
#   sh tom_r45_ppl.sh <lab dir>
cd "$1" || exit 1
L=c3/logs/r45; T=c3/text/wiki.test.raw; B=llama.cpp-c3m17/build-h/bin/llama-perplexity
mkdir -p $L
run() { tag=$1 m=$2 a=$3 n=$4; shift 4
  grep -q 'Final estimate' $L/$tag.log 2>/dev/null && return
  e="X=0"; [ $a = m17 ] && e="VOLLIE_Q6_H1=1 VOLLIE_KV_LOCK=1 VOLLIE_KV1=1"
  env VOLLIE_Q4_NOSUB=1 $e $B -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -ngl 0 --no-repack \
    -fa on -ctk q8_0 -ctv q8_0 --chunks $n "$@" > $L/$tag.log 2>&1; }
for m in yi15-6b llama2-7b deepseek7b; do
  for a in off m17; do
    run $m-$a-b512 $m $a 10 -t 8
    run $m-$a-ub32 $m $a 10 -t 8 -ub 32
    run $m-$a-ub1  $m $a 4  -t 4 -ub 1
  done
done
for f in $L/*-b512.log $L/*-ub32.log $L/*-ub1.log; do
  b=$(basename $f)
  ref=c3/logs/m17/$(echo $b | sed 's/-m17-/-off-/')
  x=$(grep -o '\[[0-9]*\][0-9.]*' $f | tr '\n' ' '; grep -o 'Final estimate.*' $f)
  y=$(grep -o '\[[0-9]*\][0-9.]*' $ref | tr '\n' ' '; grep -o 'Final estimate.*' $ref)
  [ -n "$x" ] && [ "$x" = "$y" ] && echo "$b = m17 off" || echo "$b DIFFERS"
done > $L/cmp.txt
