#!/bin/sh
# c3 0035 gates 2 and 3 (Tom, host): per-chunk perplexity on the phone's plain-row path (--no-repack), 3 subjects x 3 settings.
# Arms: base (build without 0035, knobs unset), unset / b1s / nosub (build with 0035), both (VOLLIE_Q4_NOSUB=1 VOLLIE_Q4_B1S=1,
# Llama-2 only), ctl (temporary build with a corrupted b1s, 2 chunks: must differ). Each run also writes llama-perplexity's
# --kl-divergence-base file (per token: two raw floats from all logits, plus 16-bit log-probs); its sha256 is kept, the file deleted.
# One run at a time through tom_p1_run.sh (memory guard). usage: sh tom_b1s_gates.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
T=$R/lab/llama.cpp-c3b1s; L=$R/lab/c3/logs/b1s; RUN=$R/campaigns/03-dense15-5pct/reports/memo-26-work/tom_p1_run.sh
mkdir -p $L
cell() { # <name> <build> <chunks> <setting args> -- <env...>
  name=$1 b=$2 ch=$3; shift 3; set_args=""; while [ "$1" != "--" ]; do set_args="$set_args $1"; shift; done; shift
  kl=$L/$name.kl
  sh $RUN $L/$name.log "$@" -- $T/$b/bin/llama-perplexity -m $R/lab/c3/models/$m-q4_0.gguf -f $R/lab/c3/text/wiki.test.raw \
     -c 512 -t 8 --chunks $ch --no-repack $set_args --kl-divergence-base $kl
  [ -f $kl ] && { echo "$(shasum -a 256 $kl | cut -c1-64) $(stat -f %z $kl) $name" >> $L/kl-sha256.txt; rm -f $kl; }
}
for m in llama2-7b yi15-6b deepseek7b; do
  for s in b512:-b,512 ub32:-b,512,-ub,32 ub1:-b,512,-ub,1; do
    k=${s%%:*}; a=$(echo ${s#*:} | tr ',' ' ')
    cell $m-$k-base  build-base 10 $a --
    cell $m-$k-unset build-b1s  10 $a --
    cell $m-$k-b1s   build-b1s  10 $a -- VOLLIE_Q4_B1S=1
    cell $m-$k-nosub build-b1s  10 $a -- VOLLIE_Q4_NOSUB=1
    [ $m = llama2-7b ] && [ $k = ub1 ] && cell $m-$k-both build-b1s 10 $a -- VOLLIE_Q4_NOSUB=1 VOLLIE_Q4_B1S=1
    cell $m-$k-ctl   build-ctl  2 $a -- VOLLIE_Q4_B1S=1
  done
done
echo "$(date '+%F %T') all done" >> $L/driver.txt
