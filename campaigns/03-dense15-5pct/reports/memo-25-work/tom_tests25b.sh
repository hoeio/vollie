#!/bin/sh
# T-C deviation arm (memo-25): the written arm (ii) C3_DENSE_W=ffn_gate is refused by c3_colskip.py's read-order check on
# Llama-2 and DeepSeek (ffn_gate is read before ffn_up). This runs the mirror arm, C3_DENSE_W=ffn_up (gate alone sparse),
# unscored data for the lead. Waits for tom_tests25.sh; same gate and build.
R=$1; W=$R/campaigns/03-dense15-5pct/reports/memo-25-work/t25-logs; B=$R/lab/llama.cpp-c3/build-kai/bin; T=$R/lab/c3/text/wiki.test.raw; M=$R/lab/c3/models
export GGML_KLEIDIAI_SME=0
until grep -q "ALL DONE" $W/times.txt 2>/dev/null; do sleep 60; done
for m in llama2-7b deepseek7b; do
  log=$W/c-$m-gate.log; grep -q '^RESULT' $log 2>/dev/null && continue
  while [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 6 ]; do sleep 60; done
  echo "$(date '+%F %T') start c-$m-gate load $(sysctl -n vm.loadavg)" >> $W/times.txt
  C3_DENSE_W=ffn_up python3 -I $R/tools/c3_colskip.py eval $B $M/$m-q4_0.gguf $T 40 512 $R/lab/c3/thr6-$m-q4_0.npz 0.5 gu=0.5 0 8 > $log.out 2> $log.err
  rc=$?; grep -E '^(RESULT|PERCHUNK)' $log.out > $log; echo "$(date '+%F %T') end c-$m-gate rc $rc" >> $W/times.txt
done
echo "$(date '+%F %T') B DONE" >> $W/times.txt
