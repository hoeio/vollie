#!/bin/sh
# kit r44 host identity (Tom): r44 tree (r43 series + 0017 + 0018), per-chunk PPL switch off/on, short, *host*.
cd "$1" || exit 1
L=c3/logs/r44; T=c3/text/wiki.test.raw; B=llama.cpp-c3r44/build-h/bin/llama-perplexity
mkdir -p $L
for m in yi15-6b llama2-7b deepseek7b; do for e in 0 1; do
  env VOLLIE_Q4_NOSUB=$e $B -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -t 8 -ngl 0 --no-repack --chunks 4 > $L/$m-$e-b512.log 2>&1
  env VOLLIE_Q4_NOSUB=$e $B -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -t 8 -ngl 0 --no-repack --chunks 4 -ub 32 > $L/$m-$e-ub32.log 2>&1
  env VOLLIE_Q4_NOSUB=$e $B -m c3/models/$m-q4_0.gguf -f $T -c 512 -b 512 -t 8 -ngl 0 --no-repack --chunks 2 -ub 1 > $L/$m-$e-ub1.log 2>&1
done; done
echo ALL DONE > $L/done.txt
