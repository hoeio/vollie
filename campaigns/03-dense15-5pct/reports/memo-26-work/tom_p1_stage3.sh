#!/bin/sh
# P1 stage 3 (host): gates (a) and (c) on one subject at -ub 1, 40 chunks, exactly as tom_p1_stage1.sh did on Llama-2:
# (a) mask + stock repacked kernel vs mask + strip kernel; (c) strip with E6 scales vs strip. Identity over all chunks.
# usage: tom_p1_stage3.sh deepseek|yi     (serial, memory-guarded, resumable)
R=/Users/woobeenbaek/Documents/project/activate/vollie2
H=$R/campaigns/03-dense15-5pct/reports/memo-26-work
L=$R/lab/c3/logs/p1
RUN="sh $H/tom_p1_run.sh"
P1=$R/lab/llama.cpp-c3p1/build-p1/bin/llama-perplexity
case $1 in
  yi)       M=yi15-6b-q4_0.gguf;    T=yi-42 ;;
  deepseek) M=deepseek7b-q4_0.gguf; T=deepseek-38kv ;;
  *) echo "subject?"; exit 2 ;;
esac
A="-m $R/lab/c3/models/$M -f $R/lab/c3/text/wiki.test.raw -c 512 -t 8 -b 512 -ub 1 --chunks 40"
TAB=$R/lab/c3/p1/$T.c3col
$RUN $L/ga-$1-mask-ub1.log  VOLLIE_C3_COL=$TAB -- $P1 $A
$RUN $L/ga-$1-strip-ub1.log VOLLIE_C3_COL=$TAB VOLLIE_C3_STRIP=$R/lab/c3/p1/$T.strip -- $P1 $A
$RUN $L/gc-$1-e6-ub1.log    VOLLIE_C3_COL=$TAB VOLLIE_C3_STRIP=$R/lab/c3/p1/$T-e6.strip VOLLIE_C3_E6=1 -- $P1 $A
python3 - "$L" "$1" <<'P'
import re, sys
v = lambda f: re.findall(r'\[(\d+)\]([0-9.]+)', open('%s/%s-ub1.log' % (sys.argv[1], f)).read())
m, s, e = (v(f % sys.argv[2]) for f in ('ga-%s-mask', 'ga-%s-strip', 'gc-%s-e6'))
ok = True
for g, x, y in (('a', m, s), ('c', s, e)):
    p = len(x) == len(y) == 40 and x == y; ok &= p
    print('gate (%s) %s: %s, chunks %d/%d, differing %d, last %s/%s' % (g, sys.argv[2], 'PASS' if p else 'FAIL', len(x), len(y), sum(a != b for a, b in zip(x, y)), x[-1:], y[-1:]))
sys.exit(not ok)
P
rc=$?; echo "$(date '+%F %T') stage3 $1 done rc $rc" >> $L/driver.txt; exit $rc
