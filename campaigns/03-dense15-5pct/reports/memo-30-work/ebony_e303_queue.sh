#!/bin/sh
# memo-30 E30-3 (Ebony, *host*): perplexity of a shortlist head from dumped states. Written for the lead to queue; NOT RUN by me.
# Per subject (Llama-2, Yi, DeepSeek; one at a time): build the dump tool once against the P1 tree's libraries (copied), dump
# 48 TRAIN chunks and the first 40 TEST chunks of wikitext-2 on the plain-row path (as llama-perplexity -nr, 8 threads), then
# ebony_e303.py analyse against that subject's P1 stock log (checks A and B stop the subject if the dump or the head is not the
# runtime's), then delete the state files. Last: the joint lines. Nothing served is changed; no rule is switched on.
# Starts when lab/c3/e303/go exists. Every model step goes through ebony_wait.sh (no other model worker, 40 % free memory, a lock).
# Resumable: a subject with a .json is skipped, a finished dump is kept until its analysis is done.
# Cost (*estimated* from P1's host logs): dumps about 17 min per subject, analysis 15 to 25 min; about 2 h for three.
# Peak RSS: dump about the model file (4 GB mapped) plus the context; analysis about 2.5 GB on DeepSeek (printed at its end).
# Disk: 185 MB of states per subject while it runs (deleted after), then under 1 MB per subject.
# usage (repository root): sh campaigns/03-dense15-5pct/reports/memo-30-work/ebony_e303_queue.sh ; touch lab/c3/e303/go
W=campaigns/03-dense15-5pct/reports/memo-30-work; D=lab/c3/e303; PY=$HOME/.pyenv/versions/3.11.9/bin/python; T=lab/llama.cpp-c3p1
. $W/ebony_wait.sh
mkdir -p $D/lib; rc=0; trap model_done EXIT
say() { echo "$(date '+%F %T') $*" | tee -a $D/driver.txt; }
taskpolicy -b nice -n 19 $PY -I -B $W/ebony_e303.py --selfcheck > $D/selfcheck.txt 2>&1 || { say "selfcheck failed"; exit 2; }
if [ ! -x $D/ebony_e303_dump ]; then
  cp $T/build-p1/bin/*.dylib $D/lib/ && taskpolicy -b nice -n 19 c++ -std=c++17 -O2 -I$T/include -I$T/ggml/include $W/ebony_e303_dump.cpp \
    -L$D/lib -lllama -lggml-base -Wl,-rpath,$PWD/$D/lib -o $D/ebony_e303_dump > $D/build.txt 2>&1 || { say "dump tool not built"; exit 2; }
fi
say "waiting for $D/go"
while [ ! -f $D/go ]; do sleep 30; done
dump() { # <model> <text> <prefix> <chunks> <max chars>
  [ -f $3.meta ] && return 0
  model_wait; say "dump $3 start, free $(mem_free) %"
  $D/ebony_e303_dump lab/c3/models/$1-q4_0.gguf $2 $3 $4 512 8 $5 > $3.out 2> $3.err; r=$?
  model_done; say "dump $3 rc $r"; [ $r = 0 ] || rm -f $3.meta; return $r
}
for s in llama2-7b:llama2 yi15-6b:yi deepseek7b:deepseek; do
  m=${s%%:*}; ref=lab/c3/logs/p1/gb-${s#*:}-stock-nr-b512.log
  [ -f $D/$m.json ] && { say "skip $m"; continue; }
  [ -f $ref ] || { say "$m: no reference log $ref"; rc=1; continue; }
  dump $m lab/c3/text/wiki.train.raw $D/$m-train 48 400000 && dump $m lab/c3/text/wiki.test.raw $D/$m-test 40 0 || { rc=1; continue; }
  model_wait; say "analyse $m start, free $(mem_free) %"
  $PY -I -B $W/ebony_e303.py analyse $T/gguf-py lab/c3/models/$m-q4_0.gguf $D/$m-train $D/$m-test $ref $D/$m.json > $D/$m.txt 2>&1; r=$?
  model_done; say "analyse $m rc $r"
  if [ $r = 0 ]; then rm -f $D/$m-train.h16 $D/$m-test.h16; else rm -f $D/$m.json; rc=1; fi
done
{ for m in llama2-7b yi15-6b deepseek7b; do [ -f $D/$m.txt ] && cat $D/$m.txt && echo; done
  set --; for m in yi15-6b llama2-7b deepseek7b; do [ -f $D/$m.json ] && set -- "$@" $D/$m.json; done
  [ $# = 3 ] && $PY -I -B $W/ebony_e303.py verdict "$@" || echo "E30-3: not all three subjects finished; no joint line"; } > $D/e303-out.txt 2>&1
say "E30-3 done rc $rc (result: $D/e303-out.txt)"; exit $rc
