#!/bin/sh
# memo-30 night chain (lead, *host*): one model queue at a time, in order after the b1s gates:
# E30-3, T53, T48, T54, E30-1 (owner, 2026-12-23 22:31: E30-3 before T53).
# Each starts only when the one before has ended, so no queue can start in the gap between two runs of another (ebony_wait.sh alone
# cannot see T53's, T48's or the b1s gates' gaps). Opens nothing new after 2026-12-24 08:00 (owner's limit for the night).
# usage (repository root): sh lead_chain30.sh <pid of tom_b1s_gates.sh> <pid of lead_t48.sh>
W=campaigns/03-dense15-5pct/reports/memo-30-work; D=lab/c3/chain30; mkdir -p $D
END=$(date -j -f '%Y-%m-%d %H:%M:%S' '2026-12-24 08:00:00' +%s)
say() { echo "$(date '+%F %T') $*" >> $D/driver.txt; }
ended() { while kill -0 $1 2>/dev/null; do sleep 20; done; }
open() { [ "$(date +%s)" -lt $END ] && { say "start $1"; return 0; }; say "past 08:00, $1 not started; chain ends"; [ -n "$E" ] && kill $E 2>/dev/null; exit 0; }
rm -f lab/c3/e303/go; sh $W/ebony_e303_queue.sh > $D/e303.txt 2>&1 & E=$!   # builds its tool now, then waits for its go file
say "waiting for the b1s gates, pid $1"; ended $1
open E30-3; touch lab/c3/e303/go; wait $E; say "E30-3 rc $?"; E=
open T53;   sh campaigns/03-dense15-5pct/reports/memo-29-work/lead_t53.sh $1 > $D/t53.txt 2>&1; say "T53 rc $?"
open T48;   touch lab/c3/t48/go; ended $2; say "T48 ended"
open T54;   sh $W/ebony_t54_queue.sh > $D/t54.txt 2>&1; say "T54 rc $?"
open E30-1; sh $W/ebony_e301_queue.sh > $D/e301.txt 2>&1; say "E30-1 rc $?"
say "chain done"
