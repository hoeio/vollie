#!/bin/sh
# P0 host gates (memo-25): patch 0028 (VOLLIE_C3_PD). Serial, load-gated, resumable (a log with "Final estimate" is skipped).
# usage: sh tom_p0.sh <repo root>
R=$1; T=$R/lab/llama.cpp-c3pd; M=$R/lab/c3/models/llama2-7b-q4_0.gguf; W=$R/lab/c3/text/wiki.test.raw; L=$R/lab/c3/logs/p0
gate() { while :; do l=$(sysctl -n vm.loadavg | awk '{print $2}'); awk "BEGIN{exit !($l <= 6)}" && return; sleep 30; done; }
run() { # tag build pd args...
  tag=$1; b=$2; pd=$3; shift 3; log=$L/$tag.log
  grep -q "Final estimate" "$log" 2>/dev/null && return
  gate; echo "$(date +%T) start $tag load $(sysctl -n vm.loadavg)" >> $L/driver.txt
  env GGML_KLEIDIAI_SME=0 ${pd:+VOLLIE_C3_PD=$pd} $T/$b/bin/llama-perplexity -m $M -f $W -c 512 -t 8 -ngl 0 --chunks 10 "$@" > $log 2>&1
  echo "$(date +%T) end $tag rc=$?" >> $L/driver.txt
}
run a-b512  build-kai-a "" -b 512
run b0-b512 build-kai-b "" -b 512
run b1-b512 build-kai-b 1  -b 512
run a-ub32  build-kai-a "" -b 512 -ub 32
run b0-ub32 build-kai-b "" -b 512 -ub 32
run b1-ub32 build-kai-b 1  -b 512 -ub 32
run a-ub1   build-kai-a "" -b 512 -ub 1
run b0-ub1  build-kai-b "" -b 512 -ub 1
run b1-ub1  build-kai-b 1  -b 512 -ub 1
echo done >> $L/driver.txt
