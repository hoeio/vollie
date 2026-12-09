# memo-19 T7 (Ebony E-T45), Tom: clock state 10, 12 and 15 s after the run's load starts, in every run that started released
# (cap_before A78 max = 2419). Device data only, no build, no run. Reads the same fields as memo-16-work/bonnie_caps16.py:
# clk_1hz rows are [t_ms from run start, cur0, cur4, cur7, max0, max4, max7]; max4 is the A78 cap.
# usage: python3 -I -B tom_t7_caps.py <repo root>
# Kill line (memo-19 §7, written before this ran): 1,555 before second 12 in more than 2 of 10 released-start runs.
import json, sys
ROOT = sys.argv[1]
C = f"{ROOT}/campaigns/03-dense15-5pct/reports/device"
SCORED = {"R73b": f"{C}/vollie-research-r42-2026-12-03T0023.json", "R79": f"{C}/vollie-research-r43-2026-12-04T1555.json"}
EXTRA = {"R80": f"{C}/vollie-research-r44-2026-12-05T1937.json", "R81": f"{ROOT}/reports/device/vollie-research-r45-2026-12-08T1445.json"}


def at(clk, s, col):
    """value of column col in the last 1 Hz sample at or before second s (None if the run ended earlier)"""
    v = [c[col] for c in clk if c[0] <= s * 1000]
    return v[-1] if v and clk[-1][0] >= s * 1000 - 1001 else None


def first_at_or_below(clk, mhz):
    return next((c[0] / 1000 for c in clk if c[5] <= mhz), None)


def rows(path):
    out = []
    for r in json.load(open(path))["runs"]:
        clk = r.get("clk_1hz") or []
        if r.get("decode_tps") is None or not clk or not (r.get("cap_before") or "").startswith("cap=2419"):
            continue
        out.append(dict(model=r["model"], pos=r.get("pos"), kind=r.get("kind"), arm=r.get("arm"), ttft=r["ttft_ms"] / 1000,
                        end=(r["ttft_ms"] + (r.get("decode_ms") or 0)) / 1000,
                        cap={s: at(clk, s, 5) for s in (10, 12, 15)}, cur={s: at(clk, s, 2) for s in (10, 12, 15)},
                        t1555=first_at_or_below(clk, 1555), t2150=first_at_or_below(clk, 2150), t1785=first_at_or_below(clk, 1785)))
    return out


def report(tag, rr, scored):
    print(f"\n## {tag} ({'scored' if scored else 'extra, not scored'}): {len(rr)} released-start runs")
    print("model pos kind arm | ttft_s end_s | A78 cap at 10/12/15 s | A78 cur at 10/12/15 s | first <=2150 / <=1785 / <=1555 (s)")
    for x in rr:
        print(x["model"], x["pos"], x["kind"], x["arm"], "|", f'{x["ttft"]:.1f} {x["end"]:.1f}', "|",
              x["cap"][10], x["cap"][12], x["cap"][15], "|", x["cur"][10], x["cur"][12], x["cur"][15], "|", x["t2150"], x["t1785"], x["t1555"])
    return rr


def selftest():
    clk = [[0, 0, 2419, 0, 0, 2419, 0], [1001, 0, 2419, 0, 0, 2419, 0], [2001, 0, 2150, 0, 0, 2150, 0], [3001, 0, 1555, 0, 0, 1555, 0]]
    assert at(clk, 1, 5) == 2419 and at(clk, 2.5, 5) == 2150 and at(clk, 6, 5) is None
    assert first_at_or_below(clk, 2150) == 2.001 and first_at_or_below(clk, 1555) == 3.001 and first_at_or_below(clk, 1420) is None


selftest()
allsc = []
for tag, p in SCORED.items():
    allsc += report(tag, rows(p), True)
for tag, p in EXTRA.items():
    ex = report(tag, rows(p), False)
    n = len(ex); k = sum(1 for x in ex if x["t1555"] is not None and x["t1555"] < 12)
    print(f"{tag}: 1,555 before second 12 in {k} of {n}")
n = len(allsc)
k = sum(1 for x in allsc if x["t1555"] is not None and x["t1555"] < 12)
print(f"\n# scored (R73b + R79): {n} released-start runs; 1,555 or lower before second 12 in {k} ({k / n:.2f}); kill if > 0.20")
for s in (10, 12, 15):
    caps = [x["cap"][s] for x in allsc if x["cap"][s] is not None]
    print(f"second {s}: n {len(caps)}; A78 cap 2419: {sum(c == 2419 for c in caps)}, 2150: {sum(c == 2150 for c in caps)}, "
          f"1785: {sum(c == 1785 for c in caps)}, <=1555: {sum(c <= 1555 for c in caps)}, other: {sum(c not in (2419, 2150, 1785) and c > 1555 for c in caps)}")
for m in ("yi15-6b", "llama2-7b", "deepseek7b"):
    mm = [x for x in allsc if x["model"] == m]
    print(m, "n", len(mm), "1555<12s", sum(1 for x in mm if x["t1555"] is not None and x["t1555"] < 12),
          "first<=2150 s", sorted(x["t2150"] for x in mm if x["t2150"] is not None), "never", sum(x["t2150"] is None for x in mm))
print("verdict:", "KILL (N2 window too short)" if k / n > 0.2 else "not killed")
