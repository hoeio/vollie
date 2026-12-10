#!/bin/sh
# memo-20 T15, Tom: E3 (patch c3 0024, VOLLIE_ATT_SKIP) at the sets chosen on wikitext-2 train by tom_t15_select.sh (best
# non-adjacent pair on slice B): Yi 5,15; Llama-2 13,30; DeepSeek 15,26. Run from the repository root. *host*, Metal
# (build lab/llama.cpp-c3t20/build-m, -ngl 99): E3 is a graph change, so the comparator is the same build with the knob
# unset. 40 chunks of wikitext-2 test at -b 512 and at -ub 1. Then the greedy page: the prompt set (128 tokens, n_par 1),
# with and without the knob, through lab/c3/t15/dumptool/c3_head_dump (same tree and libraries).
R=$(pwd); L=$R/lab/c3/logs/t20; Wk=$R/lab/c3/text/wiki.test.raw; B=$R/lab/llama.cpp-c3t20/build-m/bin; P=$R/lab/c3/head/prompts
run() { tag=$1; e=$2; m=$3; shift 3
  [ -f $L/$tag.log ] && grep -q "Final estimate" $L/$tag.log && return
  env -u VOLLIE_ATT_SKIP $( [ "$e" != - ] && echo "$e" ) $B/llama-perplexity -m $R/lab/c3/models/$m-q4_0.gguf -f $Wk -c 512 -ngl 99 "$@" > $L/$tag.log 2>&1
  echo "$tag $(date +%T) $(grep -o 'Final estimate.*' $L/$tag.log)"; }
for s in yi15-6b:5,15 llama2-7b:13,30 deepseek7b:15,26; do
  m=${s%%:*}; k=${s#*:}
  for st in "b512:-b 512" "ub1:-b 512 -ub 1"; do
    t=${st%%:*}; a=${st#*:}
    run e3s-$m-$t - $m $a --chunks 40
    run e3-$m-$t VOLLIE_ATT_SKIP=$k $m $a --chunks 40
  done
done
O=$R/lab/c3/t15/greedy; mkdir -p $O
for s in yi15-6b:5,15:: llama2-7b:13,30:: deepseek7b:15,26:-deepseek-a:1; do
  m=$(echo $s | cut -d: -f1); k=$(echo $s | cut -d: -f2); x=$(echo $s | cut -d: -f3); r=$(echo $s | cut -d: -f4)
  [ -s $O/$m-stock.rows ] || env -u VOLLIE_ATT_SKIP C3_HEAD_RENDERED=$r C3_HEAD_NGL=99 C3_HEAD_NOTOPK=1 $R/lab/c3/t15/dumptool/c3_head_dump $R/lab/c3/models/$m-q4_0.gguf $P/eval$x.txt $O/$m-stock 128 1 8 > $O/$m-stock.log 2>&1
  [ -s $O/$m-e3.rows ] || VOLLIE_ATT_SKIP=$k C3_HEAD_RENDERED=$r C3_HEAD_NGL=99 C3_HEAD_NOTOPK=1 $R/lab/c3/t15/dumptool/c3_head_dump $R/lab/c3/models/$m-q4_0.gguf $P/eval$x.txt $O/$m-e3 128 1 8 > $O/$m-e3.log 2>&1
  echo "greedy $m $(date +%T)"
done
echo "t15 done $(date +%T)"
