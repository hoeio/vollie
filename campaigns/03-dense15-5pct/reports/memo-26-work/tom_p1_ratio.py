# P1 (Tom): ratio of two llama-perplexity logs over the chunks both have, from the printed running values.
# Per-chunk mean NLL is recovered as k ln P_k - (k-1) ln P_(k-1) (every chunk scores the same 255 tokens); the 4-decimal
# rounding of P_k makes single-chunk values noisy, the ratio over all chunks is exact to the printed digits.
# usage: tom_p1_ratio.py <rule.log> <stock.log> [line]   -> chunks, ratio, SE of the mean per-chunk dlog, verdict vs line
import sys, re, math
def nll(p):
    v = [float(x) for _, x in re.findall(r'\[(\d+)\]([0-9.]+)', open(p).read())]
    return v, [k * math.log(v[k - 1]) - (k - 1) * math.log(v[k - 2]) if k > 1 else math.log(v[0]) for k in range(1, len(v) + 1)]
(pr, a), (ps, b) = nll(sys.argv[1]), nll(sys.argv[2]); n = min(len(a), len(b))
d = [x - y for x, y in zip(a[:n], b[:n])]; m = sum(d) / n
se = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5 / n ** 0.5 if n > 1 else float('nan')
r = pr[n - 1] / ps[n - 1]
line = float(sys.argv[3]) if len(sys.argv) > 3 else 1.045
print('chunks %d rule %.4f stock %.4f ratio %.4f (SE %.4f) %s %.3f' % (n, pr[n - 1], ps[n - 1], r, math.exp(m) * se, '<=' if r <= line else '>', line))
