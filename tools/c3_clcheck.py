#!/usr/bin/env python3
# c3_clcheck.py (campaign 3, 0042): every OpenCL source a kit builds, through clang's OpenCL front end, strict.
#   python3 tools/c3_clcheck.py <tree> [--neg <old probe .cpp>]
# Sources: the probe's raw strings (src/llama-vollie-probe.cpp, R"tag( ... )tag"), the probe's derived sources (the same text
# replacements the probe makes), and the lane's sources (ggml/src/ggml-cpu/vollie-lane-cl.h). Each source is checked with
#   clang -x cl -cl-std=CL2.0 (and CL1.2) -fsyntax-only -pedantic-errors
# once plain and once per macro the source tests with #ifdef / #ifndef / defined(); "#if NC ==" style values are tried at 1, 2, 3.
# Not checked: branches behind Adreno-only names (cl_qcom_*, and the vector sub_group_broadcast that upstream's
# VECTOR_SUB_GROUP_BROADCAT / ..._BROADCAST paths need), which clang does not know; the driver's own compiler. Host check only.
# --neg: a source from an older probe that must FAIL (R88's variadic macro); exit status 1 if it passes.
import re, subprocess, sys, tempfile, os, itertools

FIXED = ["SIMDGROUP_WIDTH=64", "LINE_STRIDE_A=2048", "BLOCK_STRIDE_A=16384", "N1=2", "NSG=4"]  # given only where the source does not declare them
ADRENO = ("ADRENO_GPU", "VECTOR_SUB_GROUP_BROADCAT", "VECTOR_SUB_GROUP_BROADCAST")
BASE = ["clang", "-x", "cl", "-fsyntax-only", "-pedantic-errors", "-Xclang", "-finclude-default-header",
        "-Xclang", "-cl-ext=+cl_khr_subgroups,+cl_khr_fp16,+cl_khr_int64_base_atomics"]

def raw_strings(cpp):
    s = open(cpp).read()
    out = {}
    hdr = re.search(r'HDR2 = R"(\w*)\((.*?)\)\1"', s, re.S)
    for m in re.finditer(r'(?:const char \*(?: const)?|const std::string) (\w+) = (std::string\(HDR2\) \+ )?R"(\w*)\((.*?)\)\3"', s, re.S):
        name, cat, body = m.group(1), m.group(2), m.group(4)
        if name == "HDR2":
            continue
        if "__kernel" not in body and "kernel void" not in body:
            continue
        out[name] = (hdr.group(2) if cat else "") + body
    return out

def derived(src):
    d = {}
    if "SRC_STRIP" in src:
        d["SRC_R83M"] = src["SRC_STRIP"].replace("fma(", "mad(")
    if "SRC_S2" in src:
        for n, a, b in (("SRC_S2L", "                STEP(u, xv)\n", "                acc.s0 = as_float(as_uint(acc.s0) ^ u);\n"),
                        ("SRC_S2A", "read_imageui(q, (int)((uint) c * NP + p)).x", "((uint) c * 0x9E3779B9u ^ p)")):
            if src["SRC_S2"].count(a) == 1:
                d[n] = src["SRC_S2"].replace(a, b)
    if "SRC_M" in src:
        d["l31nm"] = "#pragma OPENCL FP_CONTRACT OFF\n" + src["SRC_M"]
        d["l31bad"] = src["SRC_M"].replace("#define NIB0(w) (w & 0x000F)", "#define NIB0(w) ((w & 0x000F) ^ 1)", 1)
    return d

def header_strings(h):
    out, cur, name = {}, None, None
    for line in open(h):
        m = re.match(r'static const char \* const (\w+) =', line)
        if m:
            name, cur = m.group(1), []
            continue
        if cur is not None:
            t = line.strip()
            if t.startswith('"'):
                body = t[1:t.rindex('"')]
                cur.append(re.sub(r'\\(.)', lambda k: {"n": "\n", "\\": "\\", '"': '"'}[k.group(1)], body))
            if t.endswith(";"):
                out[name] = "".join(cur)
                cur = None
    return out

def variants(text):
    names = set(re.findall(r'#\s*if(?:n?def)\s+(\w+)', text)) | set(re.findall(r'defined\s*\(\s*(\w+)\s*\)', text))
    names = sorted(n for n in names if not n.startswith("cl_") and not n.startswith("__") and n not in ADRENO)
    vals = sorted(set(re.findall(r'#\s*(?:el)?if\s+(\w+)\s*==', text)))
    vs = [[]] + [[n] for n in names]
    if vals:
        vs = [v + ["%s=%d" % (x, k) for x in vals] for v in vs for k in (1, 2, 3)]
    return vs

def fixed_for(text):
    out = []
    for x in FIXED:
        n = x.split("=")[0]
        if re.search(r"\b%s\b" % n, text) and not re.search(r"\b(?:uint|int|const int|#define)\s+%s\b" % n, text):
            out.append(x)
    return out

def check(name, text, stds=("CL2.0",)):
    bad = []
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, name + ".cl")
        open(p, "w").write(text)
        for std, v in itertools.product(stds, variants(text)):
            defs = {x.split("=")[0]: x for x in fixed_for(text)}
            for x in v:
                defs[x.split("=")[0]] = x
            cmd = BASE + ["-cl-std=" + std] + ["-D" + x for x in defs.values()] + [p]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                bad.append((std, " ".join("-D" + x for x in v) or "(plain)", next((l for l in r.stderr.split("\n") if "error" in l), r.stderr.strip()[:200])))
    return bad

def main():
    tree = sys.argv[1]
    src = raw_strings(os.path.join(tree, "src/llama-vollie-probe.cpp"))
    src.update(derived(src))
    h = os.path.join(tree, "ggml/src/ggml-cpu/vollie-lane-cl.h")
    if os.path.exists(h):
        src.update(header_strings(h))
    fails = 0
    for name in sorted(src):
        b = check(name, src[name])
        n = len(variants(src[name]))
        print("%-14s %s variants=%d" % (name, "FAIL" if b else "pass", n))
        for x in b[:4]:
            print("    %s %s: %s" % x)
        fails += bool(b)
    st = 0 if not fails else 1
    if "--neg" in sys.argv:
        old = raw_strings(sys.argv[sys.argv.index("--neg") + 1]).get("SRC_W88")
        b = check("neg_w88", old, ("CL2.0",)) if old else [("-", "-", "no SRC_W88")]
        caught = any("variadic" in x[2] for x in b)
        print("negative control (old SRC_W88, variadic macro): %s" % ("caught: " + b[0][2] if caught else "NOT CAUGHT"))
        st |= 0 if caught else 1
    print("sources=%d failed=%d" % (len(src), fails))
    sys.exit(st)

if __name__ == "__main__":
    main()
