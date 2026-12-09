#!/bin/sh
# memo-19 T3, Tom: train one subject's head and score it. Run from the repository root after its dumps exist.
#   sh tom_t3_heads.sh <yi|llama2|deepseek>
# Head: tools/c3_head_train.py --tok (memo-09's best variant: Medusa-1 block that also reads the embedding of row j's token),
# 2 epochs, defaults otherwise; trained on <subject>/train (1,500 prompts, 5 % held out).
# Scored on: set (32-prompt set, Metal, one sequence), official (official prompt, host greedy), phone (the phone's own
# official-run text from R81, teacher-forced on the host by tom_t3_hind with T3_FORCED); DeepSeek also on its CPU set dump
# of 2026-11-25 (cpuset). The hindsight draft (N8) is made on Metal, the dumps' backend; not for cpuset.
set -e
d=$1; case $d in yi) m=yi15-6b;; llama2) m=llama2-7b;; deepseek) m=deepseek7b;; *) exit 1;; esac
R=$(pwd); O=lab/c3/head/m19/$d; PY=lab/venv-c3/bin/python; G=lab/llama.cpp-c3/gguf-py; M=lab/c3/models/$m-q4_0.gguf
W=campaigns/03-dense15-5pct/reports/memo-19-work
X=""; [ $d = deepseek ] && X="--eval cpuset=lab/c3/head/deepseek/eval"
$PY -I tools/c3_head_train.py $G $M $O/train $O/head-tok1500.pt --tok --eval set=$O/eval --eval official=$O/official --eval phone=$O/phoneoff $X > $O/train-head.log 2>&1
for e in set:eval official:official phone:phoneoff; do
  l=${e%%:*}; f=${e#*:}
  $PY -I -B $W/tom_t3_analyse.py guesses $G $M $O/head-tok1500.pt $O/$f $O/h-$l
  C3_HEAD_NGL=99 $O/../metal/tom_t3_hind $M $O/$f $O/h-$l.miss $O/h-$l.hind 8 2> $O/h-$l.hind.log
  grep replayed $O/h-$l.hind.log
done
Y=""; if [ $d = deepseek ]; then $PY -I -B $W/tom_t3_analyse.py guesses $G $M $O/head-tok1500.pt lab/c3/head/deepseek/eval $O/h-cpuset; Y="cpuset=lab/c3/head/deepseek/eval:$O/h-cpuset"; fi
$PY -I -B $W/tom_t3_analyse.py report $G $M $O/wikiA set=$O/eval:$O/h-set official=$O/official:$O/h-official phone=$O/phoneoff:$O/h-phone $Y > $O/t3-report.txt 2>&1
echo "$d heads done $(date +%T)"
