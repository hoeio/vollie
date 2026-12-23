#!/bin/sh
# memo-29 T53 (lead, *host*): Ebony's LV screen on wikitext-2 test, 4 chunks. Waits for Tom's b1s gates to finish, then runs one
# subject at a time with 40 % or more memory free. Run from the repository root. usage: sh lead_t53.sh <pid of tom_b1s_gates.sh>
W=campaigns/03-dense15-5pct/reports/memo-29-work; D=lab/c3/t53; PY=$HOME/.pyenv/versions/3.11.9/bin/python
say() { echo "$(date '+%F %T') $*" | tee -a $D/driver.txt; }
free() { memory_pressure | awk '/free percentage/{gsub("%","",$NF); print $NF}'; }
say "waiting for pid $1"
while kill -0 $1 2>/dev/null; do sleep 30; done
grep -q 'all done' lab/c3/logs/b1s/driver.txt || { say "b1s gates ended without 'all done': not started"; exit 3; }
rc=0
for m in llama2-7b deepseek7b yi15-6b; do
  while pgrep -x llama-perplexity >/dev/null || [ "$(free)" -lt 40 ]; do sleep 30; done
  say "$m start, free $(free) %"
  ATT_PER_CHUNK=1 $PY -I -B $W/ebony_lazyv29.py lab/c3/models/$m-q4_0.gguf lab/c3/t15/$m-trainA.ids $D/$m-test.ids 4 LV5,LV10,LV20,LV50,LVn20 > $D/$m.out 2> $D/$m.err
  r=$?; [ $r = 0 ] || rc=$r; say "$m rc $r"
done
say "T53 done rc $rc"; exit $rc
