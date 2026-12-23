#!/bin/sh
# memo-30 T54 = E29-2 (Ebony, *host*): the DT oracle from logits. Written for the lead to queue; NOT RUN by me.
# Per subject three llama-perplexity runs at -b 512, 40 chunks of wikitext-2 test, each with --kl-divergence-base:
#   stock | the rule at the shipped share (P1's sidecar) | the rule deeper (share 0.50, same calibration table, k and v dense)
# Rule arms are 0032's masked form (VOLLIE_C3_COL alone, no strip file), on the same build and kernel as stock.
# Deeper level: Llama-2 0.40 -> 0.50 (10 points); DeepSeek 0.38 -> 0.50 (12 points: thr8 has no 0.48 level).
# Each logit file is reduced to a small .npz and deleted before the next run starts (peak 2.1 GB on DeepSeek, 0.65 GB Llama-2).
# One model process at a time: every cell goes through ebony_wait.sh (no llama-perplexity, c3_colskip.py, ebony_lazyv29.py or other
# model worker running, 40 % free memory, a lock), then tom_p1_run.sh's memory guard.
# Resumable: a cell with an .npz is skipped. Run from the repository root.
# usage: sh campaigns/03-dense15-5pct/reports/memo-30-work/ebony_t54_queue.sh        (NR=-nr for the plain-row path, 3 x slower)
W=campaigns/03-dense15-5pct/reports/memo-30-work; D=lab/c3/t54; PY=$HOME/.pyenv/versions/3.11.9/bin/python
RUN=campaigns/03-dense15-5pct/reports/memo-26-work/tom_p1_run.sh
P1=lab/llama.cpp-c3p1/build-p1/bin/llama-perplexity
mkdir -p $D; rc=0
. $W/ebony_wait.sh; trap model_done EXIT
say() { echo "$(date '+%F %T') $*" | tee -a $D/driver.txt; }
$PY -I -B $W/ebony_dt30.py --selfcheck > $D/selfcheck.txt 2>&1 || { say "selfcheck failed"; exit 2; }
$P1 --help 2>&1 | grep -q -- '--kl-divergence-base' || { say "build has no --kl-divergence-base"; exit 2; }
cell() { # <subject> <arm> [NAME=value ...]
  m=$1; n=$1-$2; shift 2
  [ -f $D/$n.npz ] && { say "skip $n"; return; }
  model_wait; rm -f $D/$n.log $D/$n.kl
  sh $RUN $D/$n.log "$@" -- $P1 -m lab/c3/models/$m-q4_0.gguf -f lab/c3/text/wiki.test.raw -c 512 -t 8 -b 512 --chunks 40 $NR --kl-divergence-base $D/$n.kl
  if grep -q "Final estimate" $D/$n.log; then
    grep "Final estimate" $D/$n.log >> $D/extract.txt
    nice -n 19 $PY -I -B $W/ebony_dt30.py extract $D/$n.kl $D/$n.npz >> $D/extract.txt 2>&1 || { say "$n: extract failed"; rc=1; }
  else say "$n: no final estimate (void or failed)"; rc=1; fi
  rm -f $D/$n.kl; model_done
}
for s in llama2-7b:llama2-40kv:thr6-llama2-7b-q4_0 deepseek7b:deepseek-38kv:thr8-deepseek7b-q4_0; do
  m=${s%%:*}; r=${s#*:}; ship=lab/c3/p1/${r%%:*}.c3col; deep=$D/$m-50kv.c3col
  [ -f $deep ] || PYTHONPATH=lab/llama.cpp-c3p1/gguf-py nice -n 19 $PY -B tools/c3_col_table.py lab/c3/models/$m-q4_0.gguf lab/c3/${r#*:}.npz 0.5 $deep --dense attn_k,attn_v \
    || { say "$m: deeper table not made"; rc=1; continue; }
  say "$m start"
  cell $m stock
  cell $m ship VOLLIE_C3_COL=$ship
  cell $m deep VOLLIE_C3_COL=$deep
done
[ $rc = 0 ] && { nice -n 19 $PY -I -B $W/ebony_dt30.py analyse $D llama2-7b deepseek7b > $D/t54-out.txt 2>&1 || rc=1; }
say "T54 done rc $rc (result: $D/t54-out.txt)"; exit $rc
