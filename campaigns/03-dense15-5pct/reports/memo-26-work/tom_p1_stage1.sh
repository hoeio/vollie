#!/bin/sh
# P1 stage 1 (Tom, host): knob-unset identity (build without 0032 vs with), and gate (a) on Llama-2 at -ub 1
# (mask + stock repacked kernel vs mask + strip kernel, 40 chunks), and gate (c): strip with E6 scales, 40 chunks. Serial, memory-guarded (tom_p1_run.sh), resumable.
R=/Users/woobeenbaek/Documents/project/activate/vollie2
L=$R/lab/c3/logs/p1
RUN="sh $R/campaigns/03-dense15-5pct/reports/memo-26-work/tom_p1_run.sh"
P1=$R/lab/llama.cpp-c3p1/build-p1/bin/llama-perplexity
BASE=$R/lab/llama.cpp-c3r84/build-p1base/bin/llama-perplexity
M=$R/lab/c3/models/llama2-7b-q4_0.gguf
W=$R/lab/c3/text/wiki.test.raw
A="-m $M -f $W -c 512 -t 8"
TAB=$R/lab/c3/p1/llama2-40kv.c3col
STRIP=$R/lab/c3/p1/llama2-40kv.strip
$RUN $L/id-base-b512.log -- $BASE $A -b 512 --chunks 4
$RUN $L/id-p1-b512.log   -- $P1   $A -b 512 --chunks 4
$RUN $L/id-base-ub32.log -- $BASE $A -b 512 -ub 32 --chunks 4
$RUN $L/id-p1-ub32.log   -- $P1   $A -b 512 -ub 32 --chunks 4
$RUN $L/id-base-ub1.log  -- $BASE $A -b 512 -ub 1 --chunks 2
$RUN $L/id-p1-ub1.log    -- $P1   $A -b 512 -ub 1 --chunks 2
$RUN $L/ga-llama2-mask-ub1.log  VOLLIE_C3_COL=$TAB -- $P1 $A -b 512 -ub 1 --chunks 40
$RUN $L/ga-llama2-strip-ub1.log VOLLIE_C3_COL=$TAB VOLLIE_C3_STRIP=$STRIP -- $P1 $A -b 512 -ub 1 --chunks 40
$RUN $L/gc-llama2-e6-ub1.log VOLLIE_C3_COL=$TAB VOLLIE_C3_STRIP=$R/lab/c3/p1/llama2-40kv-e6.strip VOLLIE_C3_E6=1 -- $P1 $A -b 512 -ub 1 --chunks 40
echo "$(date '+%F %T') stage1 done" >> $L/driver.txt
