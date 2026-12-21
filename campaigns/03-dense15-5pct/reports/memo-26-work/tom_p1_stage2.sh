#!/bin/sh
# P1 stage 2 (Tom, host): gate (b) on the phone's CPU path (--no-repack: plain Q4_0 rows; the rule's weights at one
# column through the strip kernel), same-build stock beside each rule cell. Usage: tom_p1_stage2.sh <subject>
#   llama2: 40 %, k and v dense (T30 / T-B: -b 512 full set, -ub 1 120 chunks)
#   yi:     42 %, all inputs     (T30: -b 512 full set, -ub 1 40 chunks)
#   deepseek: 38 %, k and v dense (T42: -b 512 full set, -ub 1 40 chunks)
# Serial, memory-guarded (tom_p1_run.sh), resumable. Waits until no other tom_p1 stage script runs.
R=/Users/woobeenbaek/Documents/project/activate/vollie2
L=$R/lab/c3/logs/p1
RUN="sh $R/campaigns/03-dense15-5pct/reports/memo-26-work/tom_p1_run.sh"
P1=$R/lab/llama.cpp-c3p1/build-p1/bin/llama-perplexity
W=$R/lab/c3/text/wiki.test.raw
case $1 in
  llama2)   M=llama2-7b-q4_0.gguf;  T=llama2-40kv;  N1=120 ;;
  yi)       M=yi15-6b-q4_0.gguf;    T=yi-42;        N1=40 ;;
  deepseek) M=deepseek7b-q4_0.gguf; T=deepseek-38kv; N1=40 ;;
  *) echo "subject?"; exit 2 ;;
esac
while pgrep -f tom_p1_stage1.sh > /dev/null; do sleep 60; done
A="-m $R/lab/c3/models/$M -f $W -c 512 -t 8 -nr"
TAB=$R/lab/c3/p1/$T.c3col
STRIP=$R/lab/c3/p1/$T.strip
$RUN $L/gb-$1-stock-nr-ub1.log -- $P1 $A -b 512 -ub 1 --chunks $N1
$RUN $L/gb-$1-rule-nr-ub1.log VOLLIE_C3_COL=$TAB VOLLIE_C3_STRIP=$STRIP -- $P1 $A -b 512 -ub 1 --chunks $N1
$RUN $L/gb-$1-stock-nr-b512.log -- $P1 $A -b 512
$RUN $L/gb-$1-rule-nr-b512.log VOLLIE_C3_COL=$TAB VOLLIE_C3_STRIP=$STRIP -- $P1 $A -b 512
echo "$(date '+%F %T') stage2 $1 done" >> $L/driver.txt
