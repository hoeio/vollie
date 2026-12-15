#!/bin/sh
# T42 (STATUS 2026-12-15): DeepSeek column-rule cells 38 % and 35 %, k and v dense; T30's method, tool and build unchanged (host).
# Copy of memo-23-work/tom_t30.sh with only the cell list and log folder changed. One job at a time; resumable.
# usage (from this folder): nohup nice -n 10 sh tom_t42.sh >> t42-driver.out 2>&1 &
R=/Users/woobeenbaek/Documents/project/activate/vollie2
W=$R/campaigns/03-dense15-5pct/reports/memo-24-work/t42-logs
B=$R/lab/llama.cpp-c3/build-kai/bin; T=$R/lab/c3/text/wiki.test.raw; M=$R/lab/c3/models
export GGML_KLEIDIAI_SME=0
mkdir -p $W
cell() { # tag model table ub chunks sp densew
  tag=$1; log=$W/$tag.log
  grep -q '^RESULT' $log 2>/dev/null && return
  # load gate: start a cell only when the laptop is otherwise idle (1-min load average under 6 on 12 cores); one job at a time
  while [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 6 ]; do sleep 120; done
  echo "$(date '+%F %T') start $tag" >> $W/times.txt
  if [ -n "$7" ]; then export C3_DENSE_W=$7; else unset C3_DENSE_W; fi
  python3 -I $R/tools/c3_colskip.py eval $B $M/$2-q4_0.gguf $T $5 $4 $3 $6 all 0 8 > $log.out 2> $log.err
  rc=$?; grep -E '^(RESULT|PERCHUNK)' $log.out > $log
  echo "$(date '+%F %T') end $tag rc $rc" >> $W/times.txt
}
KV=attn_k,attn_v
# thr6 has no 0.38 level: thr8 = thr6's calibration rerun with 0.38 added (390/390 shared-level arrays equal to thr6)
TH=$R/lab/c3/thr6-deepseek7b-q4_0.npz; TH8=$R/lab/c3/thr8-deepseek7b-q4_0.npz
cell deepseek-38kv-b512-full deepseek7b $TH8 512 100000 0.38 $KV
cell deepseek-35kv-b512-full deepseek7b $TH 512 100000 0.35 $KV
cell deepseek-38kv-ub1-40 deepseek7b $TH8 1 40 0.38 $KV
cell deepseek-35kv-ub1-40 deepseek7b $TH 1 40 0.35 $KV
echo "$(date '+%F %T') ALL DONE" >> $W/times.txt
