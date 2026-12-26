# memo-34: frame of the joint round (lead, 2026-12-26)

Opened on the owner's word ("그럼 연구를 하십시오"). Researchers: bonnie, ebony, tom, all on `claude-opus-5-6`. They talk to each other directly.

## Question

**What takes all three subjects to 12 tok/s, and which cheapest measurement decides it?** Today: 7.55 / 6.44 / 6.53 tok/s (*device*, R86). The repaired lane at best: 8.59 / 8.21 / 7.53 cool, 7.48 / 7.32 / 6.59 hot (*estimated*, R88). 12 allows 83.3 ms per token.

The goal is fixed (owner). Do not propose lowering it, changing the subjects or changing the served files. If nothing reaches it, say so with numbers and name the assumption that binds.

## Known going in

- memo-32 and memo-33 found no known combination that reaches 12 on all three. A repeat of their stacks is not a result.
- New since then: spin joins cost 30 us in the probe (R89 part 1); a second column on the GPU costs 1.27 times one (R89, line B-GPU); the CPU's part of a product is often late, and a late part cost 3 to 4.5 ms (R89); launched joins cost 254 to 356 us (R88).
- R90 (kit r57) waits for its phone run. Price what depends on it for both outcomes, and do not wait for it.
- Allowed: numerics changes inside the +5 % perplexity budget at `-b 512` and `-ub 1`; draft-type methods (owner, 2026-12-25); derived in-memory copies, counted, with the residency gate (owner, 2026-12-24); unconventional methods. Training is allowed as a priced proposal only.
- Closed roads are in STATUS.md, the result files R69 to R89 and memos 16 to 33. Reopening one needs the measured reason why it is different now.

## Roles

| who | brings |
|---|---|
| bonnie | the price: bytes, arithmetic, joins and milliseconds per token, against *device* numbers |
| ebony | new methods: papers, other runtimes, driver and SoC features, ideas nobody has written down |
| tom | what the code and this phone can really do: feasibility, hidden costs, build effort, small host experiments |

## How the talk works

1. **Alone first.** Each writes `<name>-ideas34.md` before reading the others', so that three independent views exist.
2. **Then talk.** Read the other two files and send direct messages: questions, objections, counter-prices, joint ideas. Every candidate that survives has been attacked by at least one other person, and answered. At least two exchanges with each peer.
3. **Log.** Each appends own messages, shortened to the claim and the number, to `dialogue34.md` (sender, receiver, claim, answer or "open"). Append with `>>`, never rewrite the file.
4. **Disagreements stay visible**, with both numbers and the measurement that would settle them. Changing your mind is recorded with the reason.
5. **Joint end.** Bonnie writes `joint34.md`: at most five candidates ranked by P(12 on all three), the stack arithmetic, a test list (cost, pass and kill lines) and a try list. Ebony and Tom each add a signed paragraph: agree, or where not.

## Limits

- No phone runs, no training, no downloads above 1 GB, no perplexity run longer than about 30 minutes. One heavy job at a time on the laptop. Longer jobs are proposals with their cost.
- Every number carries *device*, *host*, *published* or *estimated*. Sources with URL and date.
- No commits, no edits outside `memo-34-work/`; code experiments go to the scratchpad or git-ignored `lab/`.
- Stop when `joint34.md` is signed by all three. No new round starts by itself.
