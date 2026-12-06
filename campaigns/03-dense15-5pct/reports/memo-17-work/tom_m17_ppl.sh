#!/bin/sh
# memo-17 T2/T3/T4 identity (Tom): c3 0019 (VOLLIE_Q6_H1), 0020 (VOLLIE_KV_LOCK), 0021 (VOLLIE_KV1) each against the same
# build with all three off, and all three on together; no-sub on everywhere (VOLLIE_Q4_NOSUB=1). The phone's attention
# state: flash attention on, q8_0 K and V (-fa on -ctk q8_0 -ctv q8_0), choice A (--no-repack), 4 threads. Per-chunk PPL
# at -b 512 and -ub 32 (10 chunks, 8 threads) and -ub 1 (4 chunks, 4 threads: 0021 needs a GQA group per thread); then greedy 32 tokens on the official prompt with the app's KV
# (C3_HEAD_KV=q8_0, prompt in one batch). Every value is *host*. Resumable.
#   sh tom_m17_ppl.sh <lab dir> <dump tool> <prompt file>
cd "$1" || exit 1
D=$2; P=$3
L=c3/logs/m17; T=c3/text/wiki.test.raw; B=llama.cpp-c3m17/build-h/bin/llama-perplexity
mkdir -p $L
arm() { case $1 in off) echo "X=0";; h1) echo "VOLLIE_Q6_H1=1";; lock) echo "VOLLIE_KV_LOCK=1";; kv1) echo "VOLLIE_KV1=1";;
  all) echo "VOLLIE_Q6_H1=1 VOLLIE_KV_LOCK=1 VOLLIE_KV1=1";; esac; }
run() { tag=$1 m=$2 a=$3 n=$4; shift 4
  grep -q 'Final estimate' $L/$tag.log 2>/dev/null && return
  echo "$(date '+%F %T') start $tag" >> $L/times.txt
  env VOLLIE_Q4_NOSUB=1 $(arm $a) $B -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -ngl 0 --no-repack \
    -fa on -ctk q8_0 -ctv q8_0 --chunks $n "$@" > $L/$tag.log 2>&1
  echo "$(date '+%F %T') end $tag rc $?" >> $L/times.txt; }
for m in yi15-6b llama2-7b deepseek7b; do
  for a in off h1 lock kv1 all; do
    run $m-$a-b512 $m $a 10 -t 8
    run $m-$a-ub32 $m $a 10 -t 8 -ub 32
    run $m-$a-ub1  $m $a 4  -t 4 -ub 1
  done
done
for m in yi15-6b llama2-7b deepseek7b; do
  vc=; [ $m = yi15-6b ] && vc=6   # the app's Yi setting (R73)
  for a in off h1 lock kv1 all; do
    [ -s $L/g-$m-$a.rows ] && continue
    env VOLLIE_Q4_NOSUB=1 $(arm $a) VOLLIE_VOCAB_CONTROL=$vc C3_HEAD_ONEBATCH=1 C3_HEAD_KV=q8_0 $D c3/models/$m-q4_0.gguf $P \
      $L/g-$m-$a 32 1 4 512 > $L/g-$m-$a.log 2>&1
    echo "$(date '+%F %T') end g-$m-$a rc $?" >> $L/times.txt
  done
done
echo "$(date '+%F %T') ALL DONE" >> $L/times.txt
