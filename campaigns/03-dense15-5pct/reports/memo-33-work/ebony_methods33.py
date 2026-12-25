#!/usr/bin/env python3
"""memo-33, Ebony: what a draft-type method must deliver for 12 tok/s. Every output is *estimated*.
Ceiling model of memo-32 (ebony_bottleneck32.py; base terms are Bonnie's lane stack (b), *estimated* from *device*
inputs), extended from width 2 to width W with a chain proposer:
  tau(W)  = 1 + a + a^2 + ... + a^(W-1)          a = acceptance per draft position, taken equal at every depth (generous)
  body(W) = max( bytes x 1.15 if W > 1 ,  weights / (CPU cap / (1 + ec (W-1)) + GPU cap / (1 + eg (W-1))) / eff )
  pass    = body + joins x jf + att x (1 + 0.55 (W-1)) + other + head x tau + draft_ms x (W-1)
  token   = pass / tau + outside
ec = 0.65 (*host*, memo-09 T1: an extra position costs 0.65 to 0.70 of one). eg is not measured for any kernel we
would build (upstream's _mc3 was 3.3 x at two columns, *device*, R75); 0.25 / 0.5 / 1.0 are scenarios.
Perfect balance between engines is assumed. Read differences, not second decimals.
Run: taskpolicy -b nice -n 19 python3 -I -B ebony_methods33.py"""
N = ("Yi", "Llama-2", "DeepSeek")
BODY_GB = (3.11, 3.64, 3.42)
TERMS = {2150: ((77.9, 25.2, 3.4, 6.8, 3.0, 5.1), (90.9, 25.6, 3.0, 3.4, 3.7, 8.3), (84.5, 23.5, 3.7, 10.9, 3.8, 7.3)),
         1555: ((80.1, 25.2, 3.3, 8.7, 4.1, 5.2), (92.9, 25.0, 4.2, 4.3, 5.1, 8.4), (87.0, 23.9, 2.9, 13.9, 5.3, 7.5))}
GPU_MHZ = {2150: 840, 1555: 676}
CPU_DEV = (7.55, 6.44, 6.53)                      # today's CPU path, tok/s (*device*, R86)
cap_c = lambda mhz: 4.2 * mhz * 1e6 / 4.14 * 32 / 1e9
cap_g = lambda mhz: 28.86 / (18 / 32) * GPU_MHZ[mhz] / 840
f3 = lambda v: " / ".join("  none" if x is None else f"{x:5.2f}" for x in v)
tau = lambda a, W: sum(a ** k for k in range(W))

def lane(i, mhz, a, W, ec=0.65, eg=0.5, jf=1.0, draft=0.0, gscale=1.0):
    body, joins, att, head, other, out = TERMS[mhz][i]
    eff = BODY_GB[i] / body * 1e3 / 45.2
    cap = cap_c(mhz) / (1 + ec * (W - 1)) + gscale * cap_g(mhz) / (1 + eg * (W - 1))
    arith = BODY_GB[i] / (18 / 32) / cap / eff * 1e3
    t = tau(a, W)
    p = max(body * (1.15 if W > 1 else 1.0), arith) + joins * jf + att * (1 + 0.55 * (W - 1)) + other + head * t + draft * (W - 1)
    return 1e3 / (p / t + out)

def cpu(i, a, W, ec=0.65, draft=0.0):
    _, _, att, head, other, out = TERMS[2150][i]
    byt = 1e3 / CPU_DEV[i] - att - head - other - out          # what is left of the measured token is the body, bus-bound
    arith = BODY_GB[i] / (18 / 32) / cap_c(2150) * 1e3 * (1 + ec * (W - 1))
    t = tau(a, W)
    p = max(byt, arith) + att * (1 + 0.55 * (W - 1)) + other + head * t + draft * (W - 1)
    return 1e3 / (p / t + out)

def need(fn, **kw):
    """smallest acceptance (step 0.01) and its width that give 12 tok/s; None if a = 1 does not"""
    for k in range(0, 101):
        a = k / 100
        for W in range(2, 9):
            if fn(a=a, W=W, **kw) >= 12.0:
                return a, W
    return None

for i in range(3):                                # self-checks: width 1 reproduces memo-32's base and the device CPU row
    assert abs(lane(i, 2150, 0.0, 1) - (8.24, 7.41, 7.47)[i]) < 0.02
    assert abs(cpu(i, 0.0, 1) - CPU_DEV[i]) < 0.01
assert abs(tau(0.5, 3) - 1.75) < 1e-9

print("1. Acceptance per draft position that 12 tok/s needs (best width 2..8), free proposer; 'none' = not even at 1.00")
rows = [("CPU alone (today's path), ec 0.65", lambda i: need(lambda a, W: cpu(i, a, W)))]
for mhz in (2150, 1555):
    for jf in (1.0, 0.5):
        for eg in (0.25, 0.5, 1.0):
            rows.append((f"lane, {mhz} MHz, joins x {jf}, eg {eg}", lambda i, m=mhz, j=jf, g=eg: need(lambda a, W: lane(i, m, a, W, eg=g, jf=j))))
rows.append(("lane, 2150 MHz, joins x 0.5, eg 0.5, GPU at R87's in-block rate (x 0.55)", lambda i: need(lambda a, W: lane(i, 2150, a, W, jf=0.5, gscale=0.55))))
rows.append(("lane, 2150, joins x 0.5, eg 0.5, draft layer 6.5 ms per draft step", lambda i: need(lambda a, W: lane(i, 2150, a, W, jf=0.5, draft=6.5))))
for name, fn in rows:
    r = [fn(i) for i in range(3)]
    print(f"  {name:74s} " + " / ".join("none      " if x is None else f"{x[0]:.2f} (W {x[1]})" for x in r))

print("\n2. tok/s at measured acceptances (first position's value used at every depth: generous), best width 1..8")
best = lambda f: max((f(W), W) for W in range(1, 9))
ACC = {"V1 copy-or-head, free (*host* 0.359 / 0.450 / 0.472)": ((0.359, 0.450, 0.472), 0.0),
       "own draft layers T23/T24 (*host* 0.342 / 0.534 / 0.387), 6.5 ms": ((0.342, 0.534, 0.387), 6.5),
       "public layer on Llama-2 (0.680), own layers elsewhere, 6.5 ms": ((0.342, 0.680, 0.387), 6.5),
       "scenario: 0.68 on all three, 6.5 ms": ((0.68, 0.68, 0.68), 6.5),
       "scenario: 0.80 on all three, 6.5 ms": ((0.80, 0.80, 0.80), 6.5),
       "scenario: 0.90 on all three, 6.5 ms": ((0.90, 0.90, 0.90), 6.5)}
for name, (acc, d) in ACC.items():
    print(f"  {name}")
    r = [best(lambda W: cpu(i, acc[i], W, draft=d if W > 1 else 0)) for i in range(3)]
    print(f"    CPU alone                         {f3([x[0] for x in r])}   widths {[x[1] for x in r]}")
    for mhz, jf, eg in ((2150, 1.0, 0.5), (2150, 0.5, 0.5), (2150, 0.5, 0.25), (1555, 0.5, 0.5)):
        r = [best(lambda W: lane(i, mhz, acc[i], W, eg=eg, jf=jf, draft=d if W > 1 else 0)) for i in range(3)]
        print(f"    lane {mhz}, joins x {jf}, eg {eg:4}   {f3([x[0] for x in r])}   widths {[x[1] for x in r]}")

print("\n3. Width 1 reference rows: lane (b) %s ; lane with joins x 0.5 %s ; CPU alone %s" % (
    f3([lane(i, 2150, 0, 1) for i in range(3)]), f3([lane(i, 2150, 0, 1, jf=0.5) for i in range(3)]), f3(CPU_DEV)))

print("\n4. Early reject (idea E1): a probe at depth share d drops a wrong guess column there; width 2")
for name, acc in (("V1", (0.359, 0.450, 0.472)), ("0.68", (0.68,) * 3)):
    for d, recall in ((1.0, 0.0), (0.5, 0.7), (0.5, 1.0)):
        ecs = [0.65 * (1 - (1 - acc[i]) * recall * (1 - d)) for i in range(3)]      # mean cost of the second column over passes
        print(f"  acceptance {name:4s} probe at {d:.1f}, catches {recall:.1f} of wrong guesses: lane 2150 joins x 0.5 "
              + f3([lane(i, 2150, acc[i], 2, ec=ecs[i], eg=0.5 * ecs[i] / 0.65, jf=0.5) for i in range(3)])
              + " ; lane 1555 " + f3([lane(i, 1555, acc[i], 2, ec=ecs[i], eg=0.5 * ecs[i] / 0.65, jf=0.5) for i in range(3)])
              + " ; CPU alone " + f3([cpu(i, acc[i], 2, ec=ecs[i]) for i in range(3)]))
