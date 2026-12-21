# Campaign 3 memo-25 P1: the column rule's threshold table, a sidecar for the runtime's VOLLIE_C3_COL
# (patches/llama.cpp-c3/0032). Model-generic: every 2-D weight of the served file that tools/c3_colskip.py's KIND maps to
# an input group (qkv, o, gu, down) gets that group's threshold at <share> from a calibration table of
# `c3_colskip.py calib` (wikitext-2-raw train, ctx 512, on the served file), except the weights named in --dense, which
# read the unmasked input (c3_colskip.py's C3_DENSE_W). The threshold is stored as the float32 the tool compares in
# (NumPy compares a float32 array against a Python float in float32), as hex bits and as a decimal.
# The file names the served file's sha256 and ends with "table_sha256 <hex>", the sha256 of every byte before that line.
# usage: c3_col_table.py <model.gguf> <calib.npz> <share> <out> [--dense attn_k,attn_v] [--calib "<text>"]
#        c3_col_table.py --selftest
import sys, os, hashlib, struct, re, numpy as np

KIND = {'attn_q': 'qkv', 'attn_k': 'qkv', 'attn_v': 'qkv', 'attn_qkv': 'qkv', 'attn_output': 'o', 'ffn_gate': 'gu', 'ffn_up': 'gu', 'ffn_down': 'down'}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def build(names, npz, share, dense, head):
    z = np.load(npz); ql = list(z['qs'])
    if share not in ql: raise SystemExit('share %g not in the calibration table (levels %s)' % (share, ql))
    lines = list(head)
    n = 0
    for name in names:
        m = re.match(r'^blk\.(\d+)\.(\w+)\.weight$', name)
        if not m or m.group(2) not in KIND or m.group(2) in dense: continue
        t = np.float32(z['%s:%s' % (m.group(1), KIND[m.group(2)])][ql.index(share)])
        lines.append('w %s %08x %.9g' % (name, struct.unpack('<I', t.tobytes())[0], t)); n += 1
    lines.append('end %d' % n)
    body = ('\n'.join(lines) + '\n').encode()
    return body + ('table_sha256 %s\n' % hashlib.sha256(body).hexdigest()).encode(), n


def selftest():
    import tempfile
    d = tempfile.mkdtemp(); p = os.path.join(d, 't.npz')
    np.savez(p, qs=np.array([0.38, 0.4]), **{'0:qkv': np.array([0.1, 0.2]), '0:o': np.array([0.3, 0.4]), '0:gu': np.array([0.5, 0.6]), '0:down': np.array([0.7, 0.8])})
    names = ['blk.0.%s.weight' % k for k in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down')] + ['output.weight', 'blk.0.attn_norm.weight']
    out, n = build(names, p, 0.4, {'attn_k', 'attn_v'}, ['vollie-c3col 1'])
    txt = out.decode(); body, last = txt[:txt.rindex('table_sha256 ')], txt.splitlines()[-1]
    assert n == 5 and last == 'table_sha256 ' + hashlib.sha256(body.encode()).hexdigest()
    assert 'blk.0.attn_k' not in txt and 'w blk.0.attn_q.weight %08x' % struct.unpack('<I', np.float32(0.2).tobytes())[0] in txt
    x = np.array([0.19999999, 0.2, 0.2000001], np.float32)   # the tool's compare happens in float32
    assert list(np.abs(x) < 0.2) == list(np.abs(x) < np.float32(0.2))
    print('selftest ok')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']: selftest(); sys.exit()
    model, npz, share, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    opt = dict(zip(sys.argv[5::2], sys.argv[6::2]))
    dense = set(filter(None, opt.get('--dense', '').split(',')))
    import gguf
    names = [t.name for t in gguf.GGUFReader(model).tensors]
    head = ['vollie-c3col 1', 'model_sha256 %s' % sha256_file(model), 'model_file %s' % os.path.basename(model),
            'source %s %s' % (os.path.basename(npz), sha256_file(npz)),
            'calib %s' % opt.get('--calib', 'wikitext-2-raw train, 16 chunks, ctx 512, served file (tools/c3_colskip.py calib)'),
            'share %g' % share, 'dense %s' % (','.join(sorted(dense)) or '-'), 'generator tools/c3_col_table.py']
    data, n = build(names, npz, share, dense, head)
    open(out, 'wb').write(data)
    print('wrote %s: %d weights, sha256 %s' % (out, n, hashlib.sha256(data).hexdigest()))
