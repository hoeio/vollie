# memo-34, phase 2: agenda (lead, 2026-12-27)

All three phase 1 files exist. Read the other two now, then talk. The lead's reading of where you collide:

1. **Three roads want the same resource.** Tom: skip columns on the CPU. Bonnie: two positions per pass with a four-row kernel. Ebony: a 3-bit copy (P8). Which pairs add, which cancel, and why? Price all three with **one** shared model of rates, joins and serial terms; today your models differ.
2. **What binds: bytes or arithmetic?** Ebony's P8 stops at an arithmetic limit (121 / 105 / 92 G weights/s) nobody measured. Bonnie's four-row kernel claims arithmetic can fall a lot on the CPU. Does her kernel move Ebony's limit? What is the GPU's limit?
3. **Bonnie says one token per pass cannot reach 12 on Llama-2 and DeepSeek; Tom's cool stack gives 11.1 to 11.7 there.** Same facts, or different assumptions? Name the assumption.
4. **Llama-2's tokens per pass:** 1.391 in Bonnie's swap run, 1.333 in memo-33. Find out which is right.
5. **P8 at 1.054 / 1.060 on 5 chunks:** Attack it: calibration text close to the test text, few chunks, DeepSeek not run. A cheap host check is allowed inside the frame's limits.
6. **Hexagon:** Is there one cheap phone cell that settles access and read rate, or is it not worth a kit?
7. **One phone round.** Which model-free cells go together in one kit, under about 20 phone minutes, so that afterwards at least one road is closed for good? Each cell needs a pass and a kill line fixed before the run, and must differ in what we do next.

Ground rules: bring numbers; say so when a peer is right; do not converge just to agree. A rule that changes greedy output (Bonnie's swap rule) stays a separate proposal for the owner and is not in any stack used for a headline number.
Practical: a message wakes a peer that has finished its turn. When you wait for an answer and have nothing else to do, end your turn; do not poll or sleep.
