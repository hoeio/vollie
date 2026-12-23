#!/bin/sh
# memo-30 (Tom): host checks of patch 0037 (lane stage 1) on the tiny random-weight GGUF (tom_lane_tiny.py), no served model.
# usage: tom_lane_checks.sh <lane build bin> <base build bin (same series without 0037)> <tiny.gguf> <text> <out dir> [cpu|gpu]
# cpu: checks that use no GPU; gpu: the short GPU checks. Each run prints per-chunk PPL; the compare step needs equal lines.
B=$1; BASE=$2; M=$3; T=$4; O=$5; WHAT=${6:-cpu}
mkdir -p "$O"
run() { # name, bin, "K=V ..." (env for this run only, "-" for none), settings...
  n=$1; b=$2; e=$3; shift 3; [ "$e" = - ] && e=
  env -u VOLLIE_C3_LANE -u VOLLIE_C3_LANE_SPLIT -u VOLLIE_C3_LANE_TEST -u VOLLIE_C3_LANE_CAP_MS -u VOLLIE_X3_EMU $e \
    taskpolicy -b nice -n 19 "$b/llama-perplexity" -m "$M" -f "$T" -c 128 -t 2 --no-repack "$@" > "$O/$n.log" 2>&1
  grep -o '^\[[0-9].*' "$O/$n.log" | tr -d '\r' > "$O/$n.ppl"
  grep 'vollie lane: mode' "$O/$n.log" > "$O/$n.sum"
}
S="--chunks 4"
if [ "$WHAT" = cpu ]; then
  for set in "ub1:-b 128 -ub 1" "ub32:-b 128 -ub 32" "b512:-c 512 -b 512 --chunks 2"; do
    k=${set%%:*}; a=${set#*:}
    run base-$k "$BASE" - $S $a
    run off-$k "$B" - $S $a
    run zero-$k "$B" "VOLLIE_C3_LANE=0" $S $a
    run emu34-$k "$B" "VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=0.34" $S $a
    run emu0-$k "$B" "VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=0" $S $a
  done
  run x3emu2-ub1 "$B" "VOLLIE_X3_EMU=2" $S -b 128 -ub 1
  run emu100-ub1 "$B" "VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=1" $S -b 128 -ub 1
  run nodev34-ub1 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_TEST=nodev" $S -b 128 -ub 1
  run emumix-ub1 "$B" "VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=0.5,ffn_down=1,attn_k=0" $S -b 128 -ub 1
fi
if [ "$WHAT" = gpu ]; then
  S="--chunks 2"
  run g-emu34 "$B" "VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=0.34" $S -b 128 -ub 1
  run g-emu100 "$B" "VOLLIE_C3_LANE=emu VOLLIE_C3_LANE_SPLIT=1" $S -b 128 -ub 1
  run g-gpu34 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_TEST=verify" $S -b 128 -ub 1
  run g-gpu100 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=1 VOLLIE_C3_LANE_TEST=verify" $S -b 128 -ub 1
  run g-gpu0 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0" $S -b 128 -ub 1
  run g-f1 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_TEST=enq:20,evt:20,seed:1" $S -b 128 -ub 1
  run g-f2 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_TEST=enq:35,evt:35,seed:2" $S -b 128 -ub 1
  run g-dead "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_TEST=dead:1500" $S -b 128 -ub 1
  run g-cap1 "$B" "VOLLIE_C3_LANE=1 VOLLIE_C3_LANE_SPLIT=0.34 VOLLIE_C3_LANE_CAP_MS=1" $S -b 128 -ub 1
fi
for f in "$O"/*.ppl; do printf '%-16s %s\n' "$(basename "$f" .ppl)" "$(cat "$f")"; done
for f in "$O"/*.sum; do [ -s "$f" ] && printf '%-16s %s\n' "$(basename "$f" .sum)" "$(cut -c1-220 "$f")"; done
