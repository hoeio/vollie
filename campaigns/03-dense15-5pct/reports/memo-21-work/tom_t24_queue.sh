#!/bin/sh
# memo-21 T24, Tom: Llama-2's draft layer on about 10x T23's open text, streamed so the states never all sit on disk. *host*.
# Run from the repository root after tom_t24_prep.py (lab/c3/t24: prompts.txt rendered, replies.txt, held.*).
#   Shards of SHARD pairs (lines of lab/c3/t24). For shard k: dump it (C3_HEAD_RENDERED=1, ALLPOS=2, NOTOPK, REPLY; as T23),
#   train EPS epochs on it with tools/c3_eagle_train.py --state (one optimiser and one cosine schedule of TOTAL steps over the
#   whole run), held-out = T23's 88 sequences (--held-dump lab/c3/t24/held), delete it. Shard k+1 is dumped while k trains.
#   Stops after the shard where the reply positions reach TARGET, or at the last pair. Then tom_t20_eagle.py's scorer.
# Disk: a dump starts only with FREE_GB free (default 16: one shard is about 7 GB, and 8 GB must stay free).
set -e
O=lab/c3/head/m21/llama2-t24; T=lab/c3/head/m21/metal/c3_head_dump_t23; X=lab/c3/t24; W=campaigns/03-dense15-5pct/reports/memo-21-work
M=lab/c3/models/llama2-7b-q4_0.gguf
PY=$HOME/.pyenv/versions/3.11.9/bin/python; G=$HOME/.pyenv/versions/3.8.12/lib/python3.8/site-packages
SHARD=${SHARD:-3000}; EPS=${EPS:-2}; TOTAL=${TOTAL:?schedule length in steps}; TARGET=${TARGET:-4800000}; FREE_GB=${FREE_GB:-16}
N=$(wc -l < $X/prompts.txt); K=$(( (N + SHARD - 1) / SHARD ))
log() { echo "t24 $* $(date '+%m-%d %T') free $(df -g . | awk 'NR==2 {print $4}') GB" >> $O/t24.log; }

dump() {  # dump shard $1 unless done
  s=$(printf s%02d $1); mkdir -p $O/$s
  grep -q finished $O/$s/train.log 2>/dev/null && return 0
  while [ "$(df -g . | awk 'NR==2 {print $4}')" -lt "$FREE_GB" ]; do sleep 60; done
  a=$(( $1 * SHARD + 1 )); b=$(( ($1 + 1) * SHARD ))
  sed -n "${a},${b}p" $X/prompts.txt > $O/$s/prompts.txt; sed -n "${a},${b}p" $X/replies.txt > $O/$s/replies.txt
  log "dump $s start"
  C3_HEAD_NGL=99 C3_HEAD_RENDERED=1 C3_HEAD_ALLPOS=2 C3_HEAD_NOTOPK=1 C3_HEAD_REPLY=$O/$s/replies.txt \
    $T $M $O/$s/prompts.txt $O/$s/train 1 1 8 1024 > $O/$s/train.log 2>&1
  log "dump $s done, rows $(($(stat -f %z $O/$s/train.arows) / 20))"
}

k=0; pos=0
dump 0
while [ $k -lt $K ]; do
  s=$(printf s%02d $k); nx=
  if [ $((k + 1)) -lt $K ] && [ $pos -lt $TARGET ]; then dump $((k + 1)) & nx=$!; fi
  if ! grep -q "^$s " $O/trained.txt 2>/dev/null; then
    log "train $s start"
    $PY -I -B tools/c3_eagle_train.py $G $M $O/$s/train $O/draft --epochs $EPS --total-steps $TOTAL \
      --held-dump $X/held --state $O/state.pt >> $O/draft-train.log 2>&1
    n=$(grep "training sequences" $O/draft-train.log | tail -1 | sed 's/.*(\([0-9]*\) reply positions).*/\1/')
    echo "$s $n" >> $O/trained.txt
    log "train $s done: $(tail -1 $O/draft-train.log)"
  fi
  pos=$(awk '{p += $2} END {print p + 0}' $O/trained.txt)
  rm -f $O/$s/train.a16 $O/$s/train.h16
  [ -n "$nx" ] && wait $nx
  k=$((k + 1))
  [ $pos -ge $TARGET ] && break
done
rm -f $O/s*/train.a16 $O/s*/train.h16   # a shard dumped ahead but not needed
log "training done, $pos reply positions"
T20_SUBJ=llama2 T20_MODEL=$M T20_LAYER=$O/draft.pt $PY -I -B $W/tom_t20_eagle.py > $W/tom-t24-llama2-out.txt 2>&1
log "scored"
