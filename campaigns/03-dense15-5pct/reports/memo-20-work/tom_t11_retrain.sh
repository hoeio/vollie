#!/bin/sh
# memo-20 T11, Tom: Llama-2's head retrained on memo-09's 3,000 training prompts (train1500.txt + train1500b.txt), scored on the
# same three columns as T3. Run from the repository root after the dumps exist.
#   dumps: lab/c3/head/m19/llama2/train (prompts 1-1500, T3) and trainB (prompts 1501-3000, c3_head_dump2 on Metal,
#   C3_HEAD_NOTOPK=1, n_par 8, as T3's) concatenated into train3000 (prompt ids of trainB + 1500).
# Same trainer, flags and defaults as tom_t3_heads.sh (--tok, 2 epochs, 5 % held out).
set -e
O=lab/c3/head/m19/llama2; PY=lab/venv-c3/bin/python; G=lab/llama.cpp-c3/gguf-py; M=lab/c3/models/llama2-7b-q4_0.gguf
W3=campaigns/03-dense15-5pct/reports/memo-19-work; W=campaigns/03-dense15-5pct/reports/memo-20-work
$PY -I tools/c3_head_train.py $G $M $O/train3000 $O/head-tok3000.pt --tok --eval set=$O/eval --eval official=$O/official --eval phone=$O/phoneoff > $O/train-head3000.log 2>&1
for e in set:eval official:official phone:phoneoff; do
  l=${e%%:*}; f=${e#*:}
  $PY -I -B $W3/tom_t3_analyse.py guesses $G $M $O/head-tok3000.pt $O/$f $O/h3-$l
done
$PY -I -B $W/tom_t11_spread.py $O/eval $O/h3-set.npz official=$O/official:$O/h3-official.npz phone=$O/phoneoff:$O/h3-phone.npz > $W/tom-t11-out/llama2-spread-3000.txt
echo "llama2 3000 done $(date +%T)"
