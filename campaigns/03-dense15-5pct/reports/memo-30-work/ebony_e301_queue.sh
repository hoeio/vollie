#!/bin/sh
# memo-30 E30-1 (Ebony, *host*): LV self-weight, lag and per-head statistics on the two MHA subjects. NOT RUN by me.
# The same model run as T53 (4 test chunks, about 30 min per subject), through ebony_wait.sh. Resumable. Run from the repository root.
# usage: sh campaigns/03-dense15-5pct/reports/memo-30-work/ebony_e301_queue.sh
W=campaigns/03-dense15-5pct/reports/memo-30-work; D=lab/c3/e301; PY=$HOME/.pyenv/versions/3.11.9/bin/python
. $W/ebony_wait.sh
mkdir -p $D; rc=0; trap model_done EXIT
say() { echo "$(date '+%F %T') $*" | tee -a $D/driver.txt; }
taskpolicy -b nice -n 19 $PY -I -B $W/ebony_lvself30.py --selfcheck > $D/selfcheck.txt 2>&1 || { say "selfcheck failed"; exit 2; }
for m in llama2-7b deepseek7b; do
  grep -q "LV self-weight statistics" $D/$m.out 2>/dev/null && { say "skip $m"; continue; }
  [ -f lab/c3/t53/$m-test.ids ] || { say "$m: no lab/c3/t53/$m-test.ids (T53 makes it)"; rc=1; continue; }
  model_wait; say "$m start, free $(mem_free) %"
  ATT_PER_CHUNK=1 $PY -I -B $W/ebony_lvself30.py lab/c3/models/$m-q4_0.gguf lab/c3/t15/$m-trainA.ids lab/c3/t53/$m-test.ids 4 LV5,LV10,LV20,LV50 $D/$m-self.npz > $D/$m.out 2> $D/$m.err
  r=$?; model_done; [ $r = 0 ] || rc=$r; say "$m rc $r"
done
say "E30-1 done rc $rc"; exit $rc
