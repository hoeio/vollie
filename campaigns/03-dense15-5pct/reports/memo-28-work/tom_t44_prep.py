# T44 (memo-28 lane B) prep, host only: (1) dump two served Q4_0 tensors (raw 18-byte blocks) by mmap, no model load;
# (2) extract the device kernel sources strip v2 and r83m from the r84 probe source and check their sha256 against
# tom-r83-strip-defect.md section 3.
# usage: python -I tom_t44_prep.py <repo> <outdir>   (needs numpy; uses the lab tree's gguf-py, read only)
import sys, os, re, hashlib
repo, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, os.path.join(repo, 'lab/llama.cpp-c3r84/gguf-py'))
from gguf import GGUFReader

r = GGUFReader(os.path.join(repo, 'lab/c3/models/llama2-7b-q4_0.gguf'), 'r')   # np.memmap, read only
for name, fn in (('blk.0.ffn_up.weight', 'up.bin'), ('blk.0.ffn_down.weight', 'down.bin')):
    t = next(t for t in r.tensors if t.name == name)
    assert t.tensor_type.name == 'Q4_0', t.tensor_type
    b = t.data.tobytes()
    open(os.path.join(out, fn), 'wb').write(b)
    print('tensor %s shape=%s type=%s bytes=%d sha256=%s' % (name, list(t.shape), t.tensor_type.name, len(b), hashlib.sha256(b).hexdigest()))

src = open(os.path.join(repo, 'lab/llama.cpp-c3r84/src/llama-vollie-probe.cpp')).read()
def raw(var, delim):
    m = re.search(r'%s R"%s\((.*?)\)%s"' % (var, delim, delim), src, re.S); return m.group(1)
strip = raw('const char \\* const SRC_STRIP =', 'r46cl')
hdr2 = raw('const char \\* const HDR2 =', 'r84cl')
strip2 = hdr2 + raw('const std::string SRC_STRIP2 = std::string\\(HDR2\\) \\+', 'r84cl')
r83m = strip.replace('fma(', 'mad(')
want = {'strip2': '51abc9a9e84c1000238fdeee5420be0c1148b2e808f932a5a2d0ee1173f99d7b',
        'r83m': '061d3661196f39de5b34ed7bf3747049231d6a283c86f5658121e11f28a9ea1a'}
for k, s in (('strip2', strip2), ('r83m', r83m)):
    h = hashlib.sha256(s.encode()).hexdigest()
    open(os.path.join(out, k + '.cl'), 'w').write(s)
    print('source %s bytes=%d sha256=%s %s' % (k, len(s), h, 'match' if h == want[k] else 'MISMATCH'))
    assert h == want[k]
