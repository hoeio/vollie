# Bonnie, memo-16: cap, heat and clock readings from the committed decode JSONs (device data only).
# usage: python3 -I -B bonnie_caps16.py <reports/device dir> [section]
import json, sys, statistics as st, re
D = sys.argv[1]; SEC = sys.argv[2] if len(sys.argv) > 2 else "all"
FILES = {"R78": "vollie-residency-r41-2026-12-02T2124.json",
         "R73b": "vollie-research-r42-2026-12-03T0023.json",
         "R79": "vollie-research-r43-2026-12-04T1555.json"}
def cap(s):
    m = re.match(r"cap=(\d+)/(\d+)", s or ""); return (int(m[1]), int(m[2])) if m else (None, None)
def med(x): return st.median(x) if x else float("nan")
runs = []
for tag, f in FILES.items():
    d = json.load(open(f"{D}/{f}"))
    for r in d["runs"]:
        if r.get("decode_tps") is None: continue
        clk = r.get("clk_1hz") or []
        ttft = r.get("ttft_ms") or 0
        pre = [c for c in clk if c[0] <= ttft]; dec = [c for c in clk if c[0] > ttft]
        steps = []; last = None
        for c in clk:
            if last is not None and c[5] != last: steps.append((c[0] / 1000, c[5]))
            last = c[5]
        runs.append(dict(tag=tag, r=r, model=r["model"], id=r.get("id"), pos=r.get("pos"),
            cb=cap(r.get("cap_before"))[0], ca=cap(r.get("cap_after"))[0], ttft=ttft / 1000,
            tps=r["decode_tps"], dec_ms=r.get("decode_ms"), steps=steps,
            dmax4=med([c[5] for c in dec]), dcur4=med([c[2] for c in dec]), dcur7=med([c[3] for c in dec]),
            dmax0=med([c[4] for c in dec]), dcur0=med([c[1] for c in dec]),
            heat=r.get("heat"), heat_after=r.get("heat_after"), cpu=r.get("run_cpu_ms"),
            majflt=r.get("majflt"), rest=r.get("rest_samples"), touch=r.get("env", {}).get("VOLLIE_TOUCH"),
            prof=bool(r.get("prof"))))
if SEC in ("all", "runs"):
    print("tag model id pos cap_before->after ttft_s tps dec:max4 cur4 cur7 heat->after steps(s,max4)")
    for x in runs:
        print(x["tag"], x["model"], x["id"], x["pos"], x["cb"], x["ca"], f'{x["ttft"]:.1f}', f'{x["tps"]:.2f}',
              x["dmax4"], x["dcur4"], x["dcur7"], f'{x["heat"] or 0:.2f}->{x["heat_after"] or 0:.2f}', x["steps"][:5])
if SEC in ("all", "tps"):
    print("\n# decode tok/s by median max4 during the decode (clean: majflt-independent, all runs)")
    for m in ("yi15-6b", "llama2-7b", "deepseek7b"):
        by = {}
        for x in runs:
            if x["model"] == m and x["dmax4"] == x["dmax4"]: by.setdefault(x["dmax4"], []).append(x["tps"])
        print(m, {k: (len(v), round(med(v), 2), round(min(v), 2), round(max(v), 2)) for k, v in sorted(by.items())})
if SEC in ("all", "first"):
    print("\n# runs that started uncapped (2419): seconds to each cap step")
    for x in runs:
        if x["cb"] == 2419: print(x["tag"], x["model"], x["pos"], f'heat {x["heat"]:.2f}', f'ttft {x["ttft"]:.1f}', x["steps"])
if SEC in ("all", "rest"):
    print("\n# rests: cap at 0 s, seconds to first poll at 2419, headroom 0/30/60 s, touch")
    for x in runs:
        rs = x["rest"]
        if not rs: continue
        up = next((s[0] / 1000 for s in rs if s[2] >= 2419), None)
        h = {int(round(s[0] / 5000) * 5): s[1] for s in rs}
        print(x["tag"], x["model"], x["pos"], "touch", x["touch"], "cap0", rs[0][2], "min", min(s[2] for s in rs), "to2419_s", up,
              "caps", [s[2] for s in rs][::2], "h", h.get(0), h.get(30), h.get(60))
if SEC in ("all", "zones"):
    print("\n# which zone separates capped from uncapped (zones_before + zones_after, all runs)")
    pts = []
    for x in runs:
        r = x["r"]
        for zk, c in (("zones_before", x["cb"]), ("zones_after", x["ca"])):
            if r.get(zk) and c: pts.append((r[zk], c))
    zs = sorted(pts[0][0].keys()); best = []
    types = {}
    d = json.load(open(f"{D}/{FILES['R73b']}"))
    for z in d["thermal_zones"]: types[z["zone"]] = z["type"]
    for z in zs:
        v = [(p[0].get(z), p[1] < 2419) for p in pts if p[0].get(z) is not None]
        if len(set(a for a, _ in v)) < 5: continue
        vals = sorted(set(a for a, _ in v)); acc = 0; thr = None
        for t in vals:
            a = sum((a >= t) == c for a, c in v) / len(v)
            if a > acc: acc, thr = a, t
        best.append((acc, z, types.get(z), thr, len(v)))
    for b in sorted(best, reverse=True)[:12]: print(b)
    print("n points", len(pts), "capped share", sum(p[1] < 2419 for p in pts) / len(pts))
if SEC in ("all", "energy"):
    print("\n# session energy: battery level, wall, cpu seconds")
    for tag, f in FILES.items():
        d = json.load(open(f"{D}/{f}"))
        l0, l1 = d["power_start"]["level"], d["power_end"]["level"]
        rr = [x for x in runs if x["tag"] == tag]
        cpu = sum(x["cpu"] or 0 for x in rr) / 1000
        wall = sum((x["r"].get("wall_ms") or 0) for x in rr) / 1000
        rest = sum((x["r"].get("cool_ms") or 0) for x in rr) / 1000
        print(tag, "level", l0, "->", l1, "runs", len(rr), "run cpu s", round(cpu), "run wall s", round(wall), "rest s", round(rest),
              "started", d["started"], "saved_at", d.get("saved_at") or d.get("ended"))
if SEC in ("all", "release"):
    print("\n# cap release inside the 60 s rest, by session and model; previous run's load seconds")
    import collections
    tab = collections.defaultdict(list); hr = []; hn = []
    for i, x in enumerate(runs):
        rs = x["rest"]
        if not rs or i == 0 or runs[i - 1]["tag"] != x["tag"]: continue
        p = runs[i - 1]; load = p["ttft"] + (p["dec_ms"] or 0) / 1000
        up = next((s[0] / 1000 for s in rs if s[2] >= 2150 and s[0] > 0 and rs[0][2] < s[2]), None)
        if rs[0][2] >= 2419: continue
        tab[(x["tag"], x["model"])].append((load, up, rs[-1][1], rs[-1][4]))
        prev = rs[0][2]
        for s in rs[1:]:
            if s[2] > prev and s[2] >= 2150: hr.append(s[1])
            elif s[2] < 2150 and s[0] >= 30000: hn.append(s[1])
            prev = s[2]
    for k, v in tab.items():
        rel = [a for a in v if a[1] is not None]
        print(k, "rests", len(v), "released", len(rel), "at s", sorted(a[1] for a in rel),
              "load s released/not", round(med([a[0] for a in rel]), 1), round(med([a[0] for a in v if a[1] is None]), 1),
              "batt end released/not", round(med([a[3] for a in rel]), 1), round(med([a[3] for a in v if a[1] is None]), 1))
    print("headroom at the poll of release: n", len(hr), "min/med/max", min(hr), med(hr), max(hr))
    print("headroom at polls >= 30 s still capped: n", len(hn), "min/med/max", min(hn), med(hn), max(hn),
          "share under release median", sum(h <= med(hr) for h in hn) / len(hn))
if SEC in ("all", "cpu"):
    print("\n# run cpu ms / wall, prefill share of the run's load, per model (claim-type runs)")
    for tag in FILES:
        for m in ("yi15-6b", "llama2-7b", "deepseek7b"):
            rr = [x for x in runs if x["tag"] == tag and x["model"] == m and x["rest"]]
            if not rr: continue
            print(tag, m, "n", len(rr), "ttft s", round(med([x["ttft"] for x in rr]), 1), "decode s", round(med([x["dec_ms"] / 1000 for x in rr]), 1),
                  "cpu s", round(med([x["cpu"] / 1000 for x in rr]), 1), "prefill share", round(med([x["ttft"] / (x["ttft"] + x["dec_ms"] / 1000) for x in rr]), 2),
                  "prefill tok/s", round(med([x["r"]["prefill_tps"] for x in rr]), 2), "decode tok/s", round(med([x["tps"] for x in rr]), 2))
