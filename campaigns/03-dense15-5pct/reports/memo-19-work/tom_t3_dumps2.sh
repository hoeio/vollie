#!/bin/sh
# memo-19 T3, Tom: second half of the re-dump (replaces the training and wikitext part of tom_t3_dumps.sh, stopped
# 2026-12-08 23:57). Run from the repository root.
# DEVIATIONS, both forced by the host: the laptop ran at load average 70 to 96 from other work (not ours), and the Metal
# training dump of Yi made about 40 rows per second (memo-09 alone: 118 to 135), so 3,000 prompts per model would take
# about 9 h.
#   1. Each head is trained on the first 1,500 training prompts (memo-09's first file train1500.txt; DeepSeek the same
#      prompts in prompt a), not on memo-09's 2,117 (Yi) and 3,000 (Llama-2).
#   2. C3_HEAD_NOTOPK=1 (new knob in tools/c3_head_dump.cpp, unset = byte-identical; checked with `cmp` on all six files, and
#      with the knob set the .rows / .h16 / .ptok / .skip files are byte-identical to the unset run): the per-row top-64 sort
#      is not needed for training or the sketch basis.
#   Llama-2 and DeepSeek run with n_par 8 (MHA caches: 16 sequences would need about 10 GB of KV); Yi with 16, as memo-09.
#   Yi's training dump runs beside the Llama-2 / DeepSeek chain (Yi's cache is small).
# Yi's wikitext-2 train decode states come from tom_t3_dumps.sh's command (n_par 16, without the knob), run separately.
set -e
H=lab/c3/head; O=$H/m19; P=$H/prompts; M=lab/c3/models; T=$O/metal/c3_head_dump2
export C3_HEAD_NGL=99 C3_HEAD_NOTOPK=1
( $T $M/yi15-6b-q4_0.gguf $P/train1500.txt $O/yi/train 192 16 8 > $O/yi/train.log 2>&1; echo "yi train done $(date +%T)" ) &
while pgrep -f "yi/wikiA" > /dev/null; do sleep 30; done
echo "yi wiki done $(date +%T)"
C3_HEAD_RENDERED=1 $T $M/llama2-7b-q4_0.gguf $P/wiki-train400.txt $O/llama2/wikiA 32 8 8 > $O/llama2/wikiA.log 2>&1
C3_HEAD_RENDERED=1 $T $M/deepseek7b-q4_0.gguf $P/wiki-train400.txt $O/deepseek/wikiA 32 8 8 > $O/deepseek/wikiA.log 2>&1
echo "wiki done $(date +%T)"
$T $M/llama2-7b-q4_0.gguf $P/train1500.txt $O/llama2/train 192 8 8 > $O/llama2/train.log 2>&1
echo "llama2 train done $(date +%T)"
C3_HEAD_RENDERED=1 $T $M/deepseek7b-q4_0.gguf $P/train1500-deepseek-a.txt $O/deepseek/train 192 8 8 > $O/deepseek/train.log 2>&1
echo "deepseek train done $(date +%T)"
wait
echo "all done $(date +%T)"
