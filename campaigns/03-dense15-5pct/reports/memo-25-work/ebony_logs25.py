#!/usr/bin/env python3
"""memo-25 (Ebony): what T30 / T42's per-chunk logs say about the two "binding" cells. *host*, reads logs only; the last block
tokenises the test text with the served DeepSeek vocabulary (llama-tokenize, no model run). No perplexity is run here.
Run: python3 -I -B ebony_logs25.py <repo root>
dlog = per-chunk mean NLL (rule) - per-chunk mean NLL (stock, same build, same setting); ratio = exp(mean dlog)."""
import sys, os, re, json, math, ast, subprocess
root = sys.argv[1]; R = os.path.join(root, "campaigns/03-dense15-5pct/reports"); Lb = os.path.join(root, "lab")
def pc(f):
    for l in open(f):
        if l.startswith("PERCHUNK"): return json.loads(l[9:])["nll"]
def stock(f):   # llama-perplexity prints the running PPL per chunk; per-chunk NLL is the difference of the running sums
    r = {int(a): float(b) for a, b in re.findall(r"\[(\d+)\]([\d.]+)", open(f, errors="replace").read())}
    c = [math.log(r[i]) * i for i in range(1, max(r) + 1)]; return [c[0]] + [c[i] - c[i - 1] for i in range(1, len(c))]
def ms(v): m = sum(v) / len(v); return m, (sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5
CELLS = [("yi15-6b", "yi-42", "memo-23-work/t30-logs"), ("llama2-7b", "llama2-40kv", "memo-23-work/t30-logs"), ("llama2-7b", "llama2-35kv", "memo-23-work/t30-logs"),
         ("deepseek7b", "deepseek-40kv", "memo-23-work/t30-logs"), ("deepseek7b", "deepseek-38kv", "memo-24-work/t42-logs"), ("deepseek7b", "deepseek-35kv", "memo-24-work/t42-logs")]
D = {}
print("cell: ratio b512 full | b512 on chunks 1-40 | ub1 on chunks 1-40 | paired (ub1 - b512) dlog on chunks 1-40 (SE) | full: mean dlog (SE), median, two worst chunks, ratio without them")
for m, c, d in CELLS:
    sb = stock(os.path.join(Lb, "c3/logs/et25/%s-K-stock-b512.log" % m)); su = stock(os.path.join(Lb, "logs/p/ppl-c3k40-%s-q4_0-ub1-wiki.log" % m))[:40]
    f = pc(os.path.join(R, d, c + "-b512-full.log")); u = pc(os.path.join(R, d, c + "-ub1-40.log")); n = len(f); assert n == len(sb) and len(u) == 40
    dl = [a - b for a, b in zip(f, sb)]; du = [a - b for a, b in zip(u, su)]; D[c] = dl
    mu, se = ms(dl); pm, pse = ms([du[i] - dl[i] for i in range(40)]); o = sorted(range(n), key=lambda i: -dl[i])
    print("  %-14s %.4f | %.4f | %.4f | %+.4f (%.4f) | %.4f (%.4f), %.4f, %s, %.4f" % (c, math.exp(mu), math.exp(ms(dl[:40])[0]), math.exp(ms(du)[0]), pm, pse, mu, se,
          sorted(dl)[n // 2], ["#%d %+.3f" % (i + 1, dl[i]) for i in o[:2]], math.exp((sum(dl) - dl[o[0]] - dl[o[1]]) / (n - 2))))
# the DeepSeek-with-BOS copy (history, memo-08 T2; not the served file): the same chunks without the collapse
fb = pc(os.path.join(Lb, "c3/logs/full-deepseek7b-bos-b512.log")); sbb = stock(os.path.join(Lb, "c3/logs/ppl-deepseek7b-bos-q4_0-b512-full.log")); db = [a - b for a, b in zip(fb, sbb)]
print("DeepSeek BOS copy, 40 %% (history): ratio %.4f (SE %.4f), largest dlog %.3f; chunks 156 / 267: %+.3f / %+.3f (served file: %+.3f / %+.3f)"
      % (math.exp(ms(db)[0]), ms(db)[1], max(db), db[155], db[266], D["deepseek-40kv"][155], D["deepseek-40kv"][266]))
tk = os.path.join(Lb, "llama.cpp-c3/build/bin/llama-tokenize")
ids = ast.literal_eval(subprocess.run([tk, "-m", os.path.join(Lb, "c3/models/deepseek7b-q4_0.gguf"), "-f", os.path.join(Lb, "c3/text/wiki.test.raw"), "--ids", "--log-disable"],
                                      capture_output=True, text=True).stdout.strip())
WS = {207, 185}   # ' ' and '\n' in this vocabulary
def run(c):
    k = 0
    while ids[c * 512 + k] in WS: k += 1
    return k
print("DeepSeek chunks by the length of the whitespace run they start with (no BOS on the served file): 40 % dlog")
for k in sorted({run(c) for c in range(596)}):
    v = [D["deepseek-40kv"][c] for c in range(596) if run(c) == k]; print("  run %d: %d chunks, dlog mean %+.3f, max %+.3f" % (k, len(v), sum(v) / len(v), max(v)))
assert sorted(c + 1 for c in range(596) if run(c) >= 5) == [156, 267]
