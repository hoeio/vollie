#!/bin/sh
# P1 host runs (memo-25 P1, Tom), under the owner's memory rule: one heavy run at a time; start only at >= 40 % free
# memory; poll every 10 s and kill only this run if free memory drops below 20 % (the cell is then void, "VOID" in the log).
# usage: tom_p1_run.sh <log> <env assignments...> -- <llama-perplexity args...>
# env assignments: NAME=value pairs passed with env(1). Skips a log that already holds "Final estimate".
R=/Users/woobeenbaek/Documents/project/activate/vollie2
log=$1; shift; envs=""
while [ "$1" != "--" ]; do envs="$envs $1"; shift; done; shift
grep -q "Final estimate" "$log" 2>/dev/null && { echo "skip $log"; exit 0; }
free() { memory_pressure | tail -1 | awk '{print int($NF)}'; }
while [ "$(free)" -lt 40 ]; do sleep 60; done
echo "$(date '+%F %T') start $log free $(free)%" >> "$(dirname "$log")/driver.txt"
env $envs "$@" > "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 10
  f=$(free)
  if [ "$f" -lt 20 ]; then kill $pid; echo "VOID: killed at free $f%" >> "$log"; echo "$(date '+%F %T') VOID $log free $f%" >> "$(dirname "$log")/driver.txt"; exit 3; fi
done
wait $pid; rc=$?
echo "$(date '+%F %T') end $log rc $rc free $(free)%" >> "$(dirname "$log")/driver.txt"
