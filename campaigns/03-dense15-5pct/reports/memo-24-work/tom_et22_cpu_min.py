# ET22 CPU, host: many short runs of tools/c3_k1v_bench.c (warm regime, one thread), minimum time per variant over runs
# (the laptop was loaded by another job; the minimum is the least-disturbed run). Ratio = min k1p time / min k1 time on the
# same kept columns (k1p: share s of them at 2 bits). usage: python3 -I tom_et22_cpu_min.py <k1v binary> [runs=40]
import os, re, subprocess, sys, statistics
exe, runs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
print("# ET22 CPU min-of-runs, host (Apple M4 Pro), one thread, warm, keep 0.6, reps 3 per trial, 5 trials per run, %d runs per cell" % runs)
for N, K in ((11008, 4096), (4096, 11008), (4096, 4096)):
    for s2 in ("0", "0.35", "1"):
        best, ratios, ident = {}, [], True
        for _ in range(runs):
            out = subprocess.run([exe, str(N), str(K), "0.6", "1", "3"], env=dict(os.environ, K1V_WARM_ONLY="1", K1V_SHARE2=s2),
                                 capture_output=True, text=True, check=True).stdout
            ident &= "k1=1" in out and "k1p=1" in out
            st = float(re.search(r"warm stock ns/w ([\d.]+)", out).group(1))
            t = {v: float(re.search(r"\| %s k [\d.]+ t/stock ([\d.]+)" % v, out).group(1)) * st for v in ("k1", "k1p")}
            for v, x in t.items(): best[v] = min(best.get(v, 9e9), x)
            ratios.append(t["k1p"] / t["k1"])
        print("%5dx%-5d share2 %-4s identity %s  min-time ratio k1p/k1 %.3f   per-run ratio median %.3f (p10 %.3f, p90 %.3f)" % (
            N, K, s2, "ok" if ident else "FAIL", best["k1p"] / best["k1"], statistics.median(ratios),
            sorted(ratios)[len(ratios) // 10], sorted(ratios)[len(ratios) * 9 // 10]))
