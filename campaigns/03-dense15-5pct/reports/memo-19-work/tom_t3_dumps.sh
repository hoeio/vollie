#!/bin/sh
# memo-19 T3, Tom: the re-dump. Run from the repository root. Data goes to lab/c3/head/m19/ (untracked).
# Tools: tools/c3_head_dump.cpp built by tools/c3_head_build.sh against the libraries of lab/c3/head/cpu and
# lab/c3/head/metal (tree lab/llama.cpp-c3 at 26f78f925, the libraries of memo-09's dumps; sha256 checked equal).
# Order: prompt-set and official dumps, then the training dumps, then the wikitext-2 train decode states (sketch basis).
#   Yi and Llama-2: the tool's default route (the model's own template; byte-identical to the app's rendering, tom-et23).
#   DeepSeek: prompt a (owner 2026-11-24), C3_HEAD_RENDERED=1.
# DEVIATION (2026-12-08 23:30): memo-09 made the prompt-set and official dumps on the CPU, one sequence. Tonight the laptop
# ran at load average 50 to 96 from other work (not ours); the CPU dump of Yi's prompt set made 128 rows in 10 minutes
# (about 5 h for the set). All dumps here therefore run on Metal (C3_HEAD_NGL=99), the set and official ones still one
# sequence at a time (n_par 1). DeepSeek's CPU dumps of 2026-11-25 (lab/c3/head/deepseek/) are kept as a cross-check.
set -e
H=lab/c3/head; O=$H/m19; P=$H/prompts; M=lab/c3/models
mkdir -p $O/yi $O/llama2 $O/deepseek
for s in yi:yi15-6b::: llama2:llama2-7b::: deepseek:deepseek7b:-deepseek-a:1; do
  d=$(echo $s | cut -d: -f1); m=$(echo $s | cut -d: -f2); x=$(echo $s | cut -d: -f3); r=$(echo $s | cut -d: -f4)
  C3_HEAD_RENDERED=$r C3_HEAD_NGL=99 $O/metal/c3_head_dump $M/$m-q4_0.gguf $P/eval$x.txt $O/$d/eval 128 1 8 > $O/$d/eval.log 2>&1
  C3_HEAD_RENDERED=$r C3_HEAD_NGL=99 $O/metal/c3_head_dump $M/$m-q4_0.gguf $P/official$x.txt $O/$d/official 32 1 8 > $O/$d/official.log 2>&1
  echo "set+official $d done $(date +%T)"
done
for s in yi:yi15-6b:train.txt: llama2:llama2-7b:train.txt: deepseek:deepseek7b:train-deepseek-a.txt:1; do
  d=$(echo $s | cut -d: -f1); m=$(echo $s | cut -d: -f2); p=$(echo $s | cut -d: -f3); r=$(echo $s | cut -d: -f4)
  C3_HEAD_RENDERED=$r C3_HEAD_NGL=99 $O/metal/c3_head_dump $M/$m-q4_0.gguf $P/$p $O/$d/train 192 16 8 > $O/$d/train.log 2>&1
  echo "metal train $d done $(date +%T)"
done
for s in yi:yi15-6b llama2:llama2-7b deepseek:deepseek7b; do
  d=${s%%:*}; m=${s#*:}
  C3_HEAD_RENDERED=1 C3_HEAD_NGL=99 $O/metal/c3_head_dump $M/$m-q4_0.gguf $P/wiki-train400.txt $O/$d/wiki 32 16 8 > $O/$d/wiki.log 2>&1
  echo "metal wiki $d done $(date +%T)"
done
echo "all done $(date +%T)"
