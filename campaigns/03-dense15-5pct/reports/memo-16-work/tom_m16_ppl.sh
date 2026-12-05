#!/bin/sh
# memo-16 E-T33 (Tom): identity of c3 0017 (VOLLIE_Q4_NOSUB=1) against the same build with the switch off, choice A
# (--no-repack), three subjects: per-chunk PPL at -b 512, -ub 32, -ub 1 (20 chunks each), then greedy tokens and hidden
# states on the official prompt (32 tokens, prompt in one batch). Every value is *host*. Resumable.
#   sh tom_m16_ppl.sh <lab dir> <dump tool> <prompt file>
cd "$1" || exit 1
D=$2; P=$3
L=c3/logs/m16; T=c3/text/wiki.test.raw; B=llama.cpp-c3ns/build-h/bin/llama-perplexity
mkdir -p $L
run() { tag=$1 m=$2 e=$3; shift 3
  grep -q 'Final estimate' $L/$tag.log 2>/dev/null && return
  echo "$(date '+%F %T') start $tag" >> $L/times.txt
  env VOLLIE_Q4_NOSUB=$e $B -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -t 8 -ngl 0 --no-repack --chunks 20 "$@" > $L/$tag.log 2>&1
  echo "$(date '+%F %T') end $tag rc $?" >> $L/times.txt; }
for m in yi15-6b llama2-7b deepseek7b; do
  for e in 0 1; do
    run $m-$e-b512 $m $e
    run $m-$e-ub32 $m $e -ub 32
    run $m-$e-ub1 $m $e -ub 1
  done
done
for m in yi15-6b llama2-7b deepseek7b; do
  vc=; [ $m = yi15-6b ] && vc=6   # the app's Yi setting (R73)
  for e in 0 1; do
    [ -s $L/g-$m-$e.rows ] && continue
    env VOLLIE_Q4_NOSUB=$e VOLLIE_VOCAB_CONTROL=$vc C3_HEAD_ONEBATCH=1 $D c3/models/$m-q4_0.gguf $P $L/g-$m-$e 32 1 4 512 > $L/g-$m-$e.log 2>&1
    echo "$(date '+%F %T') end g-$m-$e rc $?" >> $L/times.txt
  done
done
echo "$(date '+%F %T') ALL DONE" >> $L/times.txt
