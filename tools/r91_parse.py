#!/usr/bin/env python3
"""R91 parser: scores section 3 of campaigns/03-dense15-5pct/prereg/R91-c1-stock-vs-vollie-same-session.md.

usage: python3 -I tools/r91_parse.py REPORT.json      (exit 0 = scored, 1 = "not measured" or void round)
       python3 -I tools/r91_parse.py --self-test
A block that was cut off and started again counts with its last attempt only; earlier attempts are listed.
"""
import json
import sys
from statistics import median

ORDER = "VSSVSVVS"
MODEL = "5dc1daa0cd3e5099bdaa79beeb9e744bf7c65e0993ea62e4671ddd63b2b5cb25"
LIBS = {  # section 1: kit r28-stock's libraries; app 2.3.0+45's
    "S": {"libllama_rt_stock.so": "de2ccec771c869b15f237e66112830fe43c2391eae807522ee58c0620c45cb8c",
          "libggml_cpu_rt_stock.so": "604e0f69c12b5972dd2ba46f1b24fd462f6cf9e4fefe6041afcff45b4d68cd0d"},
    "V": {"libllama_rt_vollie1.so": "d2dfa639b8be98b02b8644eab2639c5ebea5c270300f70d71acafa87f5cd2508",
          "libggml_cpu_rt_vollie1.so": "195bed88cd12d530de61696b79befcd824e9fcfe3bcd3bfe6021d5b4d71a7f54"}}
ENV = {"S": {}, "V": {"GGML_TINY_OP": "262144", "GGML_EXPERT_IO": "1", "GGML_EXPERT_SKIP": "117",
                      "GGML_HEAD2": "2048", "GGML_HEAD2_Q": "q4_0", "VOLLIE_SAMPLER_BYPASS": "1"}}


def run_void(r, arm):
    """Why a scored run is void; '' = valid. A state that was not recorded is not taken as good."""
    why = []
    if r.get("error"):
        why.append("error: " + str(r["error"]))
    if r.get("plugged") is not False:
        why.append("charger")
    if r.get("power_saving") is not False:
        why.append("power saving")
    if r.get("repack_loaded") is not True:
        why.append("NOT COMPARABLE: repack_loaded is not true")
    if r.get("env") != ENV[arm]:
        why.append("wrong env")
    if not isinstance(r.get("decode_tps"), (int, float)) or r["decode_tps"] <= 0:
        why.append("no speed")
    return "; ".join(why)


def emulator(d):
    return "ranchu" in str(d.get("header"))


def score(d):
    out = {"void_round": [], "blocks": [], "pairs": [], "flags": []}
    if d.get("test_build"):
        out["void_round"].append("test build of the app")
    if emulator(d):
        out["void_round"].append("measured on an emulator, not on a phone")
    last, tries = {}, {}
    for b in d.get("blocks", []):
        n = b.get("block")
        tries[n] = tries.get(n, 0) + 1
        last[n] = b
        # every attempt that got as far as the check counts for the round's hashes
        if "model" in b and b["model"].get("sha256") != MODEL:
            out["void_round"].append("block %s: model hash wrong" % n)
        if "load" in b and b["load"]["runtime_check"].get("mapped") != LIBS.get(b.get("arm")):
            out["void_round"].append("block %s: library hash wrong" % n)
    seen = {}  # what must be the same in both arms
    for i, arm in enumerate(ORDER, 1):
        b = last.get(i, {})
        runs = [r for r in b.get("runs", []) if r.get("phase") == "scored"]
        if b and b.get("arm") != arm:
            out["void_round"].append("block %d ran arm %s, not %s" % (i, b.get("arm"), arm))
        out["flags"] += ["block %d: a scored run wrote %s tokens, not 32" % (i, r.get("tokens"))
                         for r in runs if not r.get("error") and r.get("tokens") != 32]  # section 3 does not void it
        checked = "sha256" in b.get("model", {}) and "load" in b
        rows = [(r, run_void(r, arm) or ("" if checked else "hashes not recorded")) for r in runs]
        ok = [r["decode_tps"] for r, w in rows if not w]
        out["blocks"].append({"block": i, "arm": arm, "attempts": tries.get(i, 0), "rows": rows, "valid": len(ok),
                              "median": median(ok) if len(ok) >= 2 else None, "speeds": ok, "notes": b.get("notes", [])})
        if "load" in b:
            l = b["load"]
            seen.setdefault((str(l.get("context")), str(l.get("threads")), str(l.get("pinned_cpus")),
                             str(l.get("repack_loaded")), str(l.get("buffers_mib"))), []).append(i)
    if len(seen) > 1:
        out["flags"].append("load settings differ between blocks (context, threads, cores, repack, weight buffers): %s" % seen)
    for k in range(0, 8, 2):
        x, y = out["blocks"][k], out["blocks"][k + 1]
        v, s = (x, y) if x["arm"] == "V" else (y, x)
        ratio = v["median"] / s["median"] if v["median"] and s["median"] else None
        out["pairs"].append(ratio)
    good = [p for p in out["pairs"] if p]
    out["R"] = median(good) if len(good) >= 3 and not out["void_round"] else None
    for a in "VS":
        sp = [x for b in out["blocks"] if b["arm"] == a for x in b["speeds"]]
        out[a] = {"n": len(sp), "median": median(sp) if sp else None}
    if out["R"] is None:
        out["faster"] = out["factor"] = None
    else:
        # "all four pair ratios > 1.00": with a void pair it cannot be shown
        out["faster"] = len(good) == 4 and min(good) > 1.0 and out["R"] >= 1.10
        out["factor"] = out["R"] >= 2.0
    return out


def show(d, o):
    f = lambda x: "-" if x is None else "%.2f" % x
    print("R91 %s, app %s, started %s, %s" % (d.get("kit"), d.get("app"), d.get("started"),
                                             "finished" if d.get("done") else "NOT FINISHED: %s" % d.get("stop")))
    for x in d.get("interruptions", []):
        print("interrupted: %s" % x)
    print("block arm run  tok/s  cache MB  mapped MB  majflt  clocks before / after                  heat  batt C  %  void")
    for b in o["blocks"]:
        for n, (r, w) in enumerate(b["rows"], 1):
            rss = (r.get("smaps_before", {}).get("model") or [0, 0])[1] // 1000
            print("%5d %3s %3d %6s %9s %10s %7s  %s / %s  %s  %s  %s  %s" % (
                b["block"], b["arm"], n, f(r.get("decode_tps")), r.get("cache_before_mb"), rss, r.get("majflt"),
                str(r.get("mhz_before")).replace("mhz=", ""), str(r.get("mhz_after")).replace("mhz=", ""),
                f(r.get("heat")), (r.get("battery_c") or ["-"])[0], (r.get("battery_pct") or ["-"])[0], w or "ok"))
        extra = " (attempt %d scored, earlier ones not)" % b["attempts"] if b["attempts"] > 1 else ""
        print("      %s block %d: median %s, %d valid%s %s" % (b["arm"], b["block"], f(b["median"]), b["valid"], extra,
                                                             " ".join(b["notes"])))
    for x in o["flags"]:
        print("FLAG: " + x)
    print("pair ratios V / S: " + ", ".join(f(p) if p else "void" for p in o["pairs"]))
    for a in "VS":
        print("%s: median of %d valid scored runs %s tok/s (%s)" % (a, o[a]["n"], f(o[a]["median"]),
              "not device" if d.get("test_build") or emulator(d) else "device"))
    if o["R"] is None:
        print("RESULT: not measured. " + "; ".join(o["void_round"] or ["fewer than three valid pairs"]))
        return 1
    print("R = %.3f" % o["R"])
    print("Vollie 1 is faster than stock, same session: " + ("CONFIRMED" if o["faster"] else "NOT CONFIRMED"))
    print("The headline's factor of about 2.2 holds (R >= 2.0): " + (
        "YES" if o["factor"] else "NO: the README's campaign 1 line gets a dated correction (V %s, S %s, R %s)"
        % (f(o["V"]["median"]), f(o["S"]["median"]), f(o["R"]))))
    print("20 tok/s reached (V median, reported, not scored): " + ("yes" if o["V"]["median"] >= 20 else "no"))
    for name, x, lo, hi in (("V", o["V"]["median"], 15.0, 22.5), ("S", o["S"]["median"], 9.0, 17.5), ("R", o["R"], 1.2, 1.9)):
        print("prediction %s: %.2f in [%.2f, %.2f]: %s" % (name, x, lo, hi, "hit" if lo <= x <= hi else "miss"))
    return 0


def self_test():
    def make(v, s):
        speed = {"V": v, "S": s}
        return {"kit": "r91", "app": "t", "done": True, "blocks": [{
            "block": i, "arm": a, "model": {"sha256": MODEL}, "notes": [],
            "load": {"runtime_check": {"mapped": dict(LIBS[a])}, "context": 4096, "threads": [3, 3], "repack_loaded": True},
            "runs": [{"phase": "warmup", "decode_tps": 1.0}] * 2 + [
                {"phase": "scored", "plugged": False, "power_saving": False, "repack_loaded": True, "env": dict(ENV[a]),
                 "tokens": 32, "decode_tps": speed[a] + e} for e in (-1, 0, 5)]} for i, a in enumerate(ORDER, 1)]}

    def runs(d, block):
        return [r for r in d["blocks"][block - 1]["runs"] if r["phase"] == "scored"]

    o = score(make(20, 10))
    assert o["pairs"] == [2.0] * 4 and o["R"] == 2.0 and o["faster"] and o["factor"], o  # warm-ups out, limits inclusive
    o = score(make(11, 10))
    assert o["faster"] and not o["factor"]
    assert score(make(10.9, 10))["faster"] is False
    d = make(20, 10)  # one pair at or below 1.00 is enough to not confirm
    for r in runs(d, 1):
        r["decode_tps"] = 10
    o = score(d)
    assert o["pairs"][0] == 1.0 and o["R"] == 2.0 and o["faster"] is False and o["factor"]
    d = make(18, 10)  # R is the median of the four pairs: 1.8, 1.8, 1.8 and 3.0 -> 1.8; and 1.8, 1.8, 3, 3 -> 2.4
    for b in (1, 4):
        for r in runs(d, b):
            r["decode_tps"] = 30
    assert abs(score(d)["R"] - 2.4) < 1e-9
    for key, bad in (("plugged", True), ("power_saving", True), ("repack_loaded", False), ("plugged", None),
                     ("env", {"GGML_HEAD2": "2048"}), ("error", "x")):
        d = make(20, 10)
        runs(d, 2)[0][key] = bad  # one void run: the pair still stands on two
        o = score(d)
        assert o["blocks"][1]["valid"] == 2 and o["pairs"][0], (key, o)
        runs(d, 2)[1][key] = bad  # two: pair void, three pairs left, faster cannot be shown
        o = score(d)
        assert o["pairs"][0] is None and o["R"] == 2.0 and o["faster"] is False, (key, o)
        for r in runs(d, 3)[:2]:
            r[key] = bad
        assert score(d)["R"] is None, key  # two pairs: not measured
    d = make(20, 10)
    d["blocks"][4]["model"]["sha256"] = "0"
    assert score(d)["R"] is None and score(d)["void_round"]
    d = make(20, 10)
    d["blocks"][4]["load"]["runtime_check"]["mapped"] = dict(LIBS["V"])
    assert score(d)["R"] is None and score(d)["void_round"]
    d = make(20, 10)  # a cut-off first attempt does not count, the second does
    d["blocks"].insert(2, {"block": 3, "arm": "S", "runs": [{"phase": "scored", "decode_tps": 99}]})
    o = score(d)
    assert o["blocks"][2]["attempts"] == 2 and o["pairs"] == [2.0] * 4
    d = make(20, 10)  # an interrupted round saved as it is
    d["blocks"] = d["blocks"][:6]
    assert score(d)["R"] == 2.0 and score(d)["pairs"][3] is None
    d["blocks"] = d["blocks"][:5]
    assert score(d)["R"] is None
    d = make(20, 10)
    d["test_build"] = True
    assert score(d)["R"] is None
    d = make(20, 10)
    d["header"] = ["Chip: AOSP ranchu"]
    assert score(d)["R"] is None
    assert score({})["R"] is None
    d = make(20, 10)
    d["blocks"][1]["load"]["repack_loaded"] = False
    assert score(d)["flags"]
    d = make(20, 10)
    runs(d, 1)[0]["tokens"] = 31
    assert score(d)["flags"] and score(d)["blocks"][0]["valid"] == 3
    show(make(20, 10), score(make(20, 10)))
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) == 2:
        with open(sys.argv[1], encoding="utf-8") as fh:
            data = json.load(fh)
        sys.exit(show(data, score(data)))
    else:
        sys.exit(__doc__)
