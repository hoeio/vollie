#!/bin/sh
# memo-25 host tests T-A1, T-C, T-B (lines: ebony.md section 5, STATUS row 92). T30's build and tool; one job at a time, load-gated,
# resumable (a log with a RESULT line is skipped). Waits for the P0 driver to finish first.
# usage: sh tom_tests25.sh <repo root>
R=$1; W=$R/campaigns/03-dense15-5pct/reports/memo-25-work/t25-logs
B=$R/lab/llama.cpp-c3/build-kai/bin; T=$R/lab/c3/text/wiki.test.raw; M=$R/lab/c3/models
export GGML_KLEIDIAI_SME=0; mkdir -p $W
until grep -q '^done' $R/lab/c3/logs/p0/driver.txt 2>/dev/null; do sleep 60; done
cell() { # tag model table ub nchunks sp groups dense_first densew chunks
  tag=$1; log=$W/$tag.log
  grep -q '^RESULT' $log 2>/dev/null && return
  while [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -ge 6 ]; do sleep 60; done
  echo "$(date '+%F %T') start $tag load $(sysctl -n vm.loadavg)" >> $W/times.txt
  env ${9:+C3_DENSE_W=$9} ${10:+C3_CHUNKS=${10}} python3 -I $R/tools/c3_colskip.py eval $B $M/$2-q4_0.gguf $T $5 $4 $3 $6 $7 $8 8 > $log.out 2> $log.err
  rc=$?; grep -E '^(RESULT|PERCHUNK)' $log.out > $log
  echo "$(date '+%F %T') end $tag rc $rc" >> $W/times.txt
}
KV=attn_k,attn_v; TD=$R/lab/c3/thr6-deepseek7b-q4_0.npz; TL=$R/lab/c3/thr6-llama2-7b-q4_0.npz
# selector identity: unset must equal T30's id-llama2-b512-4; set to 0,1,2,3 must equal it too
cell id-unset  llama2-7b - 512 4 0 all 0 "" ""
cell id-set    llama2-7b - 512 4 0 all 0 "" 0,1,2,3
# T-A1: chunks 156, 267 and controls 1, 32, 89 (0-based below)
A1=155,266,0,31,88
cell a1-stock  deepseek7b - 512 5 0 all 0 "" $A1
cell a1-n0     deepseek7b $TD 512 5 0.4 all 0 $KV $A1
cell a1-n1     deepseek7b $TD 512 5 0.4 all 1 $KV $A1
cell a1-n8     deepseek7b $TD 512 5 0.4 all 8 $KV $A1
# T-C: up alone against gate|up, gu=0.5 only, 40 chunks
for m in llama2-7b deepseek7b; do
  tb=$R/lab/c3/thr6-$m-q4_0.npz
  cell c-$m-gu   $m $tb 512 40 0.5 gu=0.5 0 "" ""
  cell c-$m-up   $m $tb 512 40 0.5 gu=0.5 0 ffn_gate ""
done
# T-B: Llama-2 40 %, k v dense, -ub 1, chunks 41-120 (0-based 40..119), rule and stock
CB=$(seq 40 119 | paste -sd, -)
cell b-stock   llama2-7b - 1 80 0 all 0 "" $CB
cell b-rule    llama2-7b $TL 1 80 0.4 all 0 $KV $CB
echo "$(date '+%F %T') ALL DONE" >> $W/times.txt
