#!/bin/sh
# memo-20 T15, Tom: choose E3's two attention sublayers per subject on wikitext-2 TRAIN text (Ebony's screen, ebony_att20.py, run
# through tom_t15_att.py). Run from the repository root. *host* float32 screen on Metal, one model at a time.
#   step 1 (singles): every layer alone, 2 chunks of train slice A (bytes 0 to 400,000 of wiki.train.raw).
#   step 2 (sets): every non-adjacent pair of the six best singles from layer 2 on (layers 0 and 1 were fatal in Ebony's screen),
#           6 chunks of train slice B (bytes 5,000,000 to 5,400,000); the best pair is E3's set.
# Chunk-1 references (llama-perplexity, same build, -b 512, *host*): A 7.1077 / 6.4414 / 6.6267, B 4.0197 / 3.2274 / 4.0229.
set -e
PY=$HOME/.pyenv/versions/3.11.9/bin/python; W=campaigns/03-dense15-5pct/reports/memo-20-work; D=lab/c3/t15
step=$1
for s in yi15-6b:7.1077:4.0197 llama2-7b:6.4414:3.2274 deepseek7b:6.6267:4.0229; do
  m=${s%%:*}; r=${s#*:}; ra=${r%%:*}; rb=${r#*:}
  if [ $step = 1 ]; then
    [ -s $D/$m-singles.out ] && grep -q "^A" $D/$m-singles.out && continue
    T15_REF=$ra ATT_PER_CHUNK=1 $PY -I -B $W/tom_t15_att.py lab/c3/models/$m-q4_0.gguf $D/$m-trainA.ids $D/$m-trainA.ids 2 Aall > $D/$m-singles.out 2> $D/$m-singles.err
  else
    v=$(python3 -I -B $W/tom_t15_pairs.py $D/$m-singles.out)
    T15_REF=$rb ATT_PER_CHUNK=1 $PY -I -B $W/tom_t15_att.py lab/c3/models/$m-q4_0.gguf $D/$m-trainB.ids $D/$m-trainB.ids 6 $v > $D/$m-pairs.out 2> $D/$m-pairs.err
  fi
  echo "$m step $step done $(date +%T)"
done
