#!/bin/sh
# memo-30 chain, second part (lead, *host*, 2026-12-24): what lead_chain30.sh left. One queue at a time; every queue skips what is done.
# usage (repository root): sh lead_chain30b.sh
W=campaigns/03-dense15-5pct/reports/memo-30-work; D=lab/c3/chain30
say() { echo "$(date '+%F %T') $*" >> $D/driver.txt; }
say "part 2 start: E30-3 (DeepSeek analysis, Q8_K scale -127)"; sh $W/ebony_e303_queue.sh > $D/e303b.txt 2>&1; say "E30-3 rc $?"
say "T48 references in the arms' build"; sh $W/lead_t48.sh > $D/t48b.txt 2>&1; python3 -I -B $W/lead_t48_score.py > lab/c3/t48/t48-out.txt 2>&1; say "T48 score rc $?"
say "start T54"; sh $W/ebony_t54_queue.sh > $D/t54.txt 2>&1; say "T54 rc $?"
say "start E30-1"; sh $W/ebony_e301_queue.sh > $D/e301.txt 2>&1; say "E30-1 rc $?"
say "part 2 done"
