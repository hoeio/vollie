#!/bin/sh
# memo-21 T19, Tom: every-position dumps (final state and the state below the last layer) for T20 and T22. Run from the
# repository root. Llama-2 only for now (lead, 2026-12-10); the 500 training prompts are skipped for now.
# Tool: tools/c3_head_dump.cpp with the new knobs C3_HEAD_ALLPOS / C3_HEAD_FORCE / C3_HEAD_SYSTEM, built against memo-19's
# Metal libraries (lab/c3/head/m19/metal/lib, tree lab/llama.cpp-c3 at 26f78f925, copied to lab/c3/head/m21/metal/lib).
# Identity (2026-12-10 23:14): the official dump with every knob unset, and with C3_HEAD_ALLPOS=1, gives .rows .h16 .skip
# .ptok .topk .gap byte-identical (cmp) to memo-19's lab/c3/head/m19/llama2/official.*.
# Texts: the prompt set (eval.txt, 128 tokens, n_par 1, as memo-19's set dump), the scored prompt (official.txt, 32), the
# phone's R81 text (official.txt with C3_HEAD_FORCE = memo-19's phone-official.ids, 32); each without and with EAGLE's
# training system prompt (tom_t19_eagle_system.txt, from EAGLE's ge_data_all_llama2chat.py, branch v1).
set -e
O=lab/c3/head/m21; T=$O/metal/c3_head_dump; P=lab/c3/head/prompts; M=lab/c3/models/llama2-7b-q4_0.gguf
S=campaigns/03-dense15-5pct/reports/memo-21-work/tom_t19_eagle_system.txt; F=lab/c3/head/m19/llama2/phone-official.ids
D=$O/llama2; mkdir -p $D
export C3_HEAD_NGL=99 C3_HEAD_ALLPOS=1
for sys in nosys sys; do
  if [ $sys = sys ]; then export C3_HEAD_SYSTEM=$S; else unset C3_HEAD_SYSTEM; fi
  $T $M $P/official.txt $D/official-$sys 32 1 8 > $D/official-$sys.log 2>&1
  C3_HEAD_FORCE=$F $T $M $P/official.txt $D/phone-$sys 32 1 8 > $D/phone-$sys.log 2>&1
  $T $M $P/eval.txt $D/set-$sys 128 1 8 > $D/set-$sys.log 2>&1
  echo "t19 llama2 $sys done $(date +%T)"
done
