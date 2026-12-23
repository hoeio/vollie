#!/usr/bin/env python3
"""memo-30 lane A (Bonnie), question 3: the clock a lane decode really meets. Part 1 reads *device* reports only; part 2 prices
the leading stacks through those paths with bonnie_lv30.path() (*estimated*).
Run: taskpolicy -b nice -n 19 python3 -I -B bonnie_clock30.py"""
import importlib.util, json, os, re
_h = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.join(_h, "..", "device")
HZ = 19.5      # clock samples per second inside a probe cell (an a2 cell of 10.00 s carries n = 195)

def evidence():
    """cumulative busy seconds (cells only; gaps between cells are not in it) at each change of the A78 cap or the GPU maximum."""
    out = []
    for rnd, f in (("R84", "vollie-c3probe-r50-2026-12-22T1808.json"), ("R85 scored", "vollie-c3probe-r51-2026-12-22T1934.json"),
                   ("R85 descriptive", "vollie-c3probe-r51-2026-12-23T1031.json")):
        d = json.load(open(os.path.join(DEV, f)))
        for b in d["blocks"]:
            if b["block"] not in ("r46a", "r84c"): continue
            g = b["gate"]; busy = 0; last = None; rows = []
            for l in b["lines"]:
                m = re.search(r"mhz_range=(\S+?)\.\.\S+,n=(\d+) max_mhz=(\S+) .*gpu_max_mhz=(\d+) thermal_pwrlevel=(\d+)", l)
                if not m: continue
                n = int(m.group(2)); cap = int(re.search(r"p4:(\d+)/", m.group(3)).group(1)); key = (cap, int(m.group(4)))
                both = " a2 " in l or " side " in l          # GPU kernel beside four CPU threads for 10 s: the lane-like cells
                if key != last or both: rows.append((busy / HZ, n / HZ, "GPU + 4 CPU threads" if both else "GPU alone", cap, int(m.group(4)), int(m.group(5))))
                last = key; busy += n
            out.append((rnd, b["block"], "timed out" if g.get("timeout") else "passed", g["series"][-1][1], b["ms"] / 1e3, busy / HZ, rows))
    return out

def main():
    print("== 1. *device*: when the caps fall under a lane-like load ==")
    print("  quoted from result files:")
    print("   R76 x4sh (GPU row kernel beside four CPU threads, continuous, from a passed gate, one session): slow stretch from 11.2 s,")
    print("     A78 cap 2,150 at 14.0 s, 1,785 at 24.0 s, 1,420 with GPU 676 and thermal level 3 at 34.0 s (R76-result.md section 4).")
    print("   R76 x4sc (the same cells with rests): cap 2,150 from 45.5 s (C11).")
    print("   R80, R81 (CPU only, four threads): prefill 19.7 / 28.2 / 21.6 s, then tokens 2 to 32 at 1,555 in 0.83 to 1.00 of tokens (R81 section 1);")
    print("     min A78 cap 1,555 in 31 of 36 runs (R80 section 1). No GPU ran.")
    print("   R83 C clock (8 of 8 runs without a step below 2,150 at 12.9 to 16.0 s): the load was the broken strip kernel; the A78 samples read 710 MHz")
    print("     in most seconds (idle CPU). It is not evidence for a working lane (device JSON r46, block r46c3, `samp` lines).")
    print("  read here from the probe reports (seconds are cell time summed, block wall time beside it):")
    for rnd, blk, gate, hr, wall, busy, rows in evidence():
        print(f"   {rnd}, block {blk}: gate {gate} at headroom {hr}, cells {busy:.1f} s of {wall:.1f} s")
        for t, dt, kind, cap, gmax, lvl in rows:
            print(f"      at {t:5.1f} s (+{dt:4.1f} s, {kind:<19s}) A78 cap {cap}, GPU max {gmax}, thermal level {lvl}")
    print("  reading: the first A78 cap (2,150) came at 14.0 s (R76), inside 5.9 to 15.9 s (R85, gate timed out at 0.69) and inside 15.8 to 19.1 s (R84).")
    print("   The next step (1,785) came 7 to 12 s later (24.0, 22.8, 28.1 s). 1,555 came at 39.6 s (R85) or not inside the block (R84, R76: 1,420 at 34.0 s).")
    print("   In R84 and R85 the GPU maximum fell to 676 MHz with or before the 2,150 cap (and inside 10 s of the q6k2 side cell in 3 of 3 runs, CPU still uncapped);")
    print("   in R76 it stayed at 840 until 34.0 s. The model's '2,150' state has the GPU at 840.")
    print("   A phone that starts warm starts capped: R85's descriptive run began block A at 1,555 with GPU 608 after a gate that timed out at 0.745.")

    L = importlib.util.spec_from_file_location("lv30", os.path.join(_h, "bonnie_lv30.py")); M = importlib.util.module_from_spec(L); L.loader.exec_module(M)
    A, B = M.A, M.B
    print("\n== 2. *estimated*: PD prefill from the gate, then 32 tokens, through each device path; placement fixed at the 2,150 design ==")
    print("  per stack: one-state prices 2,150 | 1,555 (memo-28's columns), then per path: prefill s, tok/s, tokens by state")
    hold = (("GPU 676 held, A78 2,150", ((0, "2150/676"),)), ("warm start: 1,555, GPU 608 held", ((0, "1555/608"),)))
    for lab, c in M.STACKS:
        cc = M.cfg(c); o = M.run(c)
        print(f"  {lab}\n     one state: {M.three(o)}")
        acc = [0.0] * 3
        for pn, traj in M.PATHS:
            r = [M.path(cc, i, traj) for i in range(3)]
            for i in range(3): acc[i] += r[i][1] / len(M.PATHS)
            print(f"     {pn:<44s} prefill {' / '.join(f'{x[0]:.1f}' for x in r)} s   {A.f2([x[1] for x in r])}   " + " ; ".join(str(x[2]) for x in r))
        print(f"     {'mean of the three device paths':<44s} {'':<30s} {A.f2(acc)}   against the 2,150 state {' / '.join(f'{a - b:+.2f}' for a, b in zip(acc, o['2,150'][0]))}")
        for pn, traj in hold:
            keep = (B.pass_parts, B.design); B.pass_parts, B.design = A.pass_parts, A.design
            try: r = [B.decode(i, cc, traj, 32, 1, design_state="2150")["toks"] for i in range(3)]
            finally: B.pass_parts, B.design = keep
            print(f"     {pn:<44s} {'':<30s} {A.f2(r)}")
    print("\n  sensitivity, centre stack (S2 kg 1.5, K1 20.8, chain 34 us):")
    cc = M.cfg(M.CEN)
    for pn, traj in M.PATHS:
        r = [M.path(cc, i, traj, dense_prefill=True) for i in range(3)]
        print(f"     prefill with the rule off (keep 1.0), {pn:<44s} prefill {' / '.join(f'{x[0]:.1f}' for x in r)} s   {A.f2([x[1] for x in r])}   " + " ; ".join(str(x[2]) for x in r))
        r = [M.path(cc, i, traj, ds="U") for i in range(3)]
        print(f"     placement designed uncapped,          {pn:<44s} prefill {' / '.join(f'{x[0]:.1f}' for x in r)} s   {A.f2([x[1] for x in r])}")
        r = [M.path(cc, i, traj, n=128) for i in range(3)]
        print(f"     128 tokens instead of 32,             {pn:<44s} {'':<24s}   {A.f2([x[1] for x in r])}   " + " ; ".join(str(x[2]) for x in r))

if __name__ == "__main__":
    main()
