#!/bin/sh
# memo-21 T25, Tom: Llama-2's draft layer, second pass from T24's layer (weights only: --init; new optimiser, new cosine
# schedule) over lab/c3/t25 (T24's pairs re-ordered + oasst2's new English trees; tom_t25_prep.py). *host*.
# T24's queue (tom_t24_queue.sh) with: shards of 1,500 pairs (disk: see tom-t25.md), at most MAXK shards, resumable inside a
# shard (epochs left = EPS*(shards trained + 1) - epochs in state.pt), its own disk guard, logs copied to memo-21-work.
# Run detached from the repository root:
#   TOTAL=78000 nohup caffeinate -i sh campaigns/03-dense15-5pct/reports/memo-21-work/tom_t25_queue.sh \
#     > lab/c3/head/m21/llama2-t25/queue.out 2>&1 &
# Re-running the same command after a kill resumes. Done when $O/t25.log ends with "scored".
set -e
O=lab/c3/head/m21/llama2-t25; T=lab/c3/head/m21/metal/c3_head_dump_t23; X=lab/c3/t25; W=campaigns/03-dense15-5pct/reports/memo-21-work
M=lab/c3/models/llama2-7b-q4_0.gguf; I=lab/c3/head/m21/llama2-t24/draft.pt; H=lab/c3/t24/held
PY=$HOME/.pyenv/versions/3.11.9/bin/python; G=$HOME/.pyenv/versions/3.8.12/lib/python3.8/site-packages
SHARD=${SHARD:-1500}; EPS=${EPS:-2}; TOTAL=${TOTAL:?schedule length in steps}; MAXK=${MAXK:-27}; FREE_GB=${FREE_GB:-13}; LR=${LR:-1e-4}
N=$(wc -l < $X/prompts.txt); K=$(( (N + SHARD - 1) / SHARD )); [ $K -gt $MAXK ] && K=$MAXK
mkdir -p $O
log() { echo "t25 $* $(date '+%m-%d %T') free $(df -g . | awk 'NR==2 {print $4}') GB" >> $O/t25.log; cp $O/t25.log $W/tom-t25-queue.log; }

# disk guard (T24's watchdog.sh): pause a dump below 9 GiB free, resume above 12 GiB; stops with the queue
( while kill -0 $$ 2>/dev/null; do
    f=$(df -m . | awk 'NR==2 {print $4}'); p=$(pgrep -f c3_head_dump_t23 || true)
    if [ -n "$p" ] && [ $f -lt 9216 ] && [ ! -f $O/paused ]; then kill -STOP $p; touch $O/paused; echo "$(date '+%m-%d %T') free $f MiB: dump paused" >> $O/watchdog.log; fi
    if [ -f $O/paused ] && { [ -z "$p" ] || [ $f -gt 12288 ]; }; then [ -n "$p" ] && kill -CONT $p; rm -f $O/paused; echo "$(date '+%m-%d %T') free $f MiB: dump resumed" >> $O/watchdog.log; fi
    sleep 15
  done ) &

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

log "queue start: $N pairs, $K shards of $SHARD, $EPS epochs each, schedule $TOTAL steps, lr $LR, init $I"
k=0
dump 0
while [ $k -lt $K ]; do
  s=$(printf s%02d $k); nx=
  [ $((k + 1)) -lt $K ] && { dump $((k + 1)) & nx=$!; }
  if ! grep -q "^$s " $O/trained.txt 2>/dev/null; then
    done_ep=0
    [ -f $O/state.pt ] && done_ep=$($PY -I -B -c "import torch; print(len(torch.load('$O/state.pt', weights_only=False, map_location='cpu')['history']))")
    ep=$(( EPS * (k + 1) - done_ep ))
    log "train $s start, $ep epochs"
    $PY -I -B tools/c3_eagle_train.py $G $M $O/$s/train $O/draft --epochs $ep --lr $LR --total-steps $TOTAL \
      --held-dump $H --state $O/state.pt --init $I >> $O/draft-train.log 2>&1
    cp $O/draft-train.log $W/tom-t25-train.log
    n=$(grep "training sequences" $O/draft-train.log | tail -1 | sed 's/.*(\([0-9]*\) reply positions).*/\1/')
    echo "$s $n" >> $O/trained.txt
    log "train $s done: $(tail -1 $O/draft-train.log)"
  fi
  rm -f $O/$s/train.a16 $O/$s/train.h16
  [ -n "$nx" ] && wait $nx
  k=$((k + 1))
done
pos=$(awk '{p += $2} END {print p + 0}' $O/trained.txt)
log "training done, $pos reply positions"
T20_SUBJ=llama2 T20_MODEL=$M T20_LAYER=$O/draft.pt $PY -I -B $W/tom_t20_eagle.py > $W/tom-t25-llama2-out.txt 2>&1
log "scored"
