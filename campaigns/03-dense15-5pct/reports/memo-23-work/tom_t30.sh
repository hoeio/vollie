#!/bin/sh
# T30 (memo-23): TEAL column rule on the frozen served files, KleidiAI build (same build as the stock references), host.
# One job at a time; resumable (a cell whose log already holds a RESULT line is skipped). Logs beside this script.
# usage (from this folder): nohup nice -n 10 sh tom_t30.sh >> t30-driver.out 2>&1 &
R=/Users/woobeenbaek/Documents/project/activate/vollie2
W=$R/campaigns/03-dense15-5pct/reports/memo-23-work/t30-logs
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
# identity of the tool on this build (table '-'): must equal llama-perplexity KleidiAI stock running values
cell id-llama2-b512-4 llama2-7b - 512 4 0 ""
cell id-llama2-ub1-2 llama2-7b - 1 2 0 ""
KV=attn_k,attn_v
# -ub 1, 40 chunks
cell yi-42-ub1-40 yi15-6b $R/lab/c3/thr6-yi15-6b-q4_0.npz 1 40 0.42 ""
cell llama2-40kv-ub1-40 llama2-7b $R/lab/c3/thr6-llama2-7b-q4_0.npz 1 40 0.4 $KV
cell llama2-35kv-ub1-40 llama2-7b $R/lab/c3/thr6-llama2-7b-q4_0.npz 1 40 0.35 $KV
cell deepseek-40kv-ub1-40 deepseek7b $R/lab/c3/thr6-deepseek7b-q4_0.npz 1 40 0.4 $KV
# -b 512, full set
cell yi-42-b512-full yi15-6b $R/lab/c3/thr6-yi15-6b-q4_0.npz 512 100000 0.42 ""
cell llama2-40kv-b512-full llama2-7b $R/lab/c3/thr6-llama2-7b-q4_0.npz 512 100000 0.4 $KV
cell deepseek-40kv-b512-full deepseek7b $R/lab/c3/thr6-deepseek7b-q4_0.npz 512 100000 0.4 $KV
cell llama2-35kv-b512-full llama2-7b $R/lab/c3/thr6-llama2-7b-q4_0.npz 512 100000 0.35 $KV
echo "$(date '+%F %T') ALL DONE" >> $W/times.txt
