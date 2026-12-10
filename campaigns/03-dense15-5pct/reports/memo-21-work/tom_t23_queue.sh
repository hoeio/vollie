#!/bin/sh
# memo-21 T23, Tom: per subject (Yi, DeepSeek, then Llama-2 against the public layer), *host*. Run from the repository root.
#   1. T19's every-position dumps of the set, the scored prompt and the phone's text (no system prompt), as tom_t19_dumps.sh
#      (DeepSeek: memo-09's prompt a, C3_HEAD_RENDERED=1, as memo-19). Llama-2's exist already.
#   2. the teacher-forced training dump: lab/c3/t23 (tom_t23_data.py: oasst1 + dolly-15k, 3,000 pairs), C3_HEAD_ALLPOS=2 with
#      C3_HEAD_REPLY, n_gen 1, max 1,024 tokens per sequence. SentencePiece subjects take replies.txt, byte-level BPE
#      (DeepSeek) replies-sp.txt.
#   3. tools/c3_eagle_train.py (EPOCHS below), then tom_t20_eagle.py's scorer on the trained layer.
# Free disk is checked before each subject's training dump (needs FREE_GB, default 15; about 6.5 GB per subject).
set -e
O=lab/c3/head/m21; T=$O/metal/c3_head_dump_t23; P=lab/c3/head/prompts; X=lab/c3/t23; W=campaigns/03-dense15-5pct/reports/memo-21-work
PY=$HOME/.pyenv/versions/3.11.9/bin/python; G=$HOME/.pyenv/versions/3.8.12/lib/python3.8/site-packages
EPOCHS=${EPOCHS:-10}; FREE_GB=${FREE_GB:-15}
export C3_HEAD_NGL=99
for s in yi:yi15-6b::replies.txt deepseek:deepseek7b:-deepseek-a:replies-sp.txt llama2:llama2-7b::replies.txt; do
  d=$(echo $s | cut -d: -f1); m=$(echo $s | cut -d: -f2); x=$(echo $s | cut -d: -f3); rp=$(echo $s | cut -d: -f4)
  r=; [ -n "$x" ] && r=1
  M=lab/c3/models/$m-q4_0.gguf; D=$O/$d; mkdir -p $D
  if [ ! -s $D/set-nosys.arows ] || ! grep -q finished $D/set-nosys.log; then
    C3_HEAD_RENDERED=$r C3_HEAD_ALLPOS=1 $T $M $P/official$x.txt $D/official-nosys 32 1 8 > $D/official-nosys.log 2>&1
    C3_HEAD_RENDERED=$r C3_HEAD_ALLPOS=1 C3_HEAD_FORCE=lab/c3/head/m19/$d/phone-official.ids $T $M $P/official$x.txt $D/phone-nosys 32 1 8 > $D/phone-nosys.log 2>&1
    C3_HEAD_RENDERED=$r C3_HEAD_ALLPOS=1 $T $M $P/eval$x.txt $D/set-nosys 128 1 8 > $D/set-nosys.log 2>&1
    echo "t23 $d eval dumps done $(date +%T)"
  fi
  if ! grep -q finished $D/train.log 2>/dev/null; then
    free=$(df -g . | awk 'NR==2 {print $4}')
    if [ "$free" -lt "$FREE_GB" ]; then echo "t23 STOP $d: free disk ${free} GB < ${FREE_GB} GB $(date +%T)"; exit 1; fi
    echo "t23 $d free disk ${free} GB before the training dump $(date +%T)"
    pr=$X/prompts.txt; [ -n "$x" ] && pr=$X/prompts-deepseek-a.txt
    C3_HEAD_RENDERED=$r C3_HEAD_ALLPOS=2 C3_HEAD_NOTOPK=1 C3_HEAD_REPLY=$X/$rp $T $M $pr $D/train 1 1 8 1024 > $D/train.log 2>&1
    echo "t23 $d training dump done $(date +%T) rows $(($(stat -f %z $D/train.arows) / 20))"
  fi
  if [ ! -s $D/draft.json ] || ! grep -q "\"epoch\": $EPOCHS" $D/draft.json; then
    $PY -I -B tools/c3_eagle_train.py $G $M $D/train $D/draft --epochs $EPOCHS > $D/draft-train.log 2>&1
    echo "t23 $d trained $(date +%T): $(tail -1 $D/draft-train.log)"
  fi
  T20_SUBJ=$d T20_MODEL=$M T20_LAYER=$D/draft.pt $PY -I -B $W/tom_t20_eagle.py > $W/tom-t23-$d-out.txt 2>&1
  echo "t23 $d scored $(date +%T)"
done
echo "t23 done $(date +%T)"
