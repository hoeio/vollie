# memo-30 (Ebony): the one wait rule for laptop model runs. Source it:  . <dir>/ebony_wait.sh
# model_wait: returns when (a) no model worker of any queue runs (llama-perplexity; T48's c3_colskip.py; T53's ebony_lazyv29.py;
#   E30-1's ebony_lvself30.py; E30-3's dump tool and analysis; the head dump tool), (b) free memory is 40 % or more, and
#   (c) it holds the lock directory lab/c3/.model-lock (so two queues that wake together cannot both start).
# model_done: gives the lock back. A lock whose owner is dead is taken over. Run from the repository root.
MODEL_PAT='llama-perplexity|c3_colskip\.py|ebony_lazyv29\.py|ebony_lvself30\.py|ebony_e303_dump|ebony_e303\.py|c3_head_dump'
MODEL_LOCK=lab/c3/.model-lock
mem_free() { memory_pressure | awk '/free percentage/{gsub("%","",$NF); print $NF}'; }
# lead, 2026-12-24: a shell whose command line only mentions a name (another project's session did) is not a model worker
model_runs() { ps -Ao command= | awk '$1 !~ /(^|\/)-?(sh|bash|zsh|caffeinate|awk|grep|pgrep)$/' | grep -qE "$MODEL_PAT"; }
model_wait() {
  while :; do
    if ! model_runs && [ "$(mem_free)" -ge 40 ]; then
      if mkdir $MODEL_LOCK 2>/dev/null; then echo $$ > $MODEL_LOCK/pid; return 0; fi
      kill -0 "$(cat $MODEL_LOCK/pid 2>/dev/null)" 2>/dev/null || rm -rf $MODEL_LOCK
    fi
    sleep 30
  done
}
model_done() { [ "$(cat $MODEL_LOCK/pid 2>/dev/null)" = "$$" ] && rm -rf $MODEL_LOCK; return 0; }
