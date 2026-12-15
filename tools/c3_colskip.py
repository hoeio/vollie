# host, machine-independent numerics: input-side (column) sparsity on the dense mat-muls of a transformer block, scored
# exactly like llama-perplexity (ctx 512, BOS at the start of each chunk, second half scored). Zeroing the inputs with
# |x| < t (t per weight input, calibrated on a separate text) is what skipping their weight columns computes, so this
# is the PPL of the column lever without a kernel (campaign 3 memo-01 H3). Generalises tools/dense_colskip.py from
# Granite's groups to the four distinct inputs of a llama/qwen2 block:
#   qkv = attn_q/k/v input (attn_norm out), o = attn_output input, gu = ffn_gate/up input (ffn_norm out), down = ffn_down input.
# Also does H7 (sublayer ablation: the output of one attn_output or ffn_down mat-mul is zeroed, i.e. the sublayer
# adds nothing to the residual).
# usage:
#   calib: c3_colskip.py calib <libdir> <model> <train text> <n_chunks> <out.npz>
#   eval:  c3_colskip.py eval <libdir> <model> <test text> <n_chunks> <ub 512|1> <table.npz|-> <sparsity e.g. 0.4> <groups comma: qkv,o,gu,down|all> <dense_first_N> [threads]
#   ablate: c3_colskip.py ablate <libdir> <model> <test text> <n_chunks> <ub> <attn|ffn> <layer[,layer...]> [threads]
#   ffnskip: c3_colskip.py ffnskip <libdir> <model> <test text> <n_chunks> <ub> <table.npz> <oracle|prev> <skip fraction> [threads]
#     X4 (memo-03): per token, the FFN sublayer of layer L adds nothing when r = |ffn_out| / |ffn_inp| (L2 per token) is
#     below one global threshold, calibrated on train so that <skip fraction> of all (token, layer) pairs fall below it.
#     oracle: r of the same layer (known only after the FFN ran: an upper bound for any predictor);
#     prev: r of layer L-1 for the same token (causal, so the FFN of L need not be read). Layer 0 never skips under prev.
# eval with table '-' (or sparsity 0) reproduces llama-perplexity: the identity check of this tool.
# C3_BLOCK=32|64 (eval): H3b, block-granular sparsity, thresholds on the L2 norm of each input block (thr3 tables).
# memo-05 E2 (gate rule): group 'gate' zeroes neuron i of layer L (the ffn_down input, i.e. its up row and down column)
#   when |SiLU(g_i)| of the full ffn_gate output is under a train threshold ('L:gate' quantiles, from calib).
# memo-06 T1 (Ebony, groups of four FFN neurons): calib with C3_ACTDUMP=<out.npz> also saves the first 2048 rows of each
#   ffn_down input (a = act(g) x u) and writes <prefix>-file.npz / <prefix>-clustered.npz (tools/c3_grp4_table.py).
#   eval with C3_GRP4=<table.npz> and groups 'grp4': per token, the 4 neurons of a group are zeroed together when the
#   group's largest |a| is under the layer's train threshold at quantile <sparsity> (= skipping their 4 gate/up rows
#   and 4 down columns).
# memo-07 U1(b): C3_DENSE_W=attn_k,attn_v (weight names) keeps those mat-muls on the unedited input: they are not
#   targets, so the consumer plan restores the shared input before each of them and zeroes it again before the next
#   target reader (refused if they read before the first target).
# memo-05 T5: C3_KEEPSTAT=<out.npz> (eval, element rule) saves per input and column how often it was kept, and the mean
#   fraction of columns kept by at least one token of each 32-token window (the 32-token union).
import sys, os, re, time, json, ctypes as C, numpy as np, collections
mode, libdir, model_path, text_path, n_chunks = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dense_acts.py')).read(); exec(_src[_src.index('ggml = C.CDLL'):_src.index('# ---- stats')])
L.llama_get_logits.restype = C.POINTER(C.c_float); L.llama_get_logits.argtypes = [C.c_void_p]
L.llama_vocab_n_tokens.restype = C.c_int32; L.llama_vocab_n_tokens.argtypes = [C.c_void_p]
L.llama_vocab_get_add_bos.restype = C.c_bool; L.llama_vocab_get_add_bos.argtypes = [C.c_void_p]
L.llama_vocab_bos.restype = C.c_int32; L.llama_vocab_bos.argtypes = [C.c_void_p]
KIND = {'attn_q': 'qkv', 'attn_k': 'qkv', 'attn_v': 'qkv', 'attn_qkv': 'qkv', 'attn_output': 'o', 'ffn_gate': 'gu', 'ffn_up': 'gu', 'ffn_down': 'down',
        'channel_mix_key': 'cmix_k', 'channel_mix_value': 'cmix_v'}   # RWKV-7: cmix_v's input is relu(k)^2 (H4 counts its exact zeros)
CBLK = int(os.environ.get('C3_BLOCK', '0'))   # H3b: 0 = per element; 32 or 64 = whole input blocks (needs a table from this calib)
QS = (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.38, 0.4, 0.42, 0.45, 0.5, 0.6, 0.7, 0.8)   # tables store their own list as 'qs'
if mode == 'calib': UB, out_path, NT = 512, sys.argv[6], int(sys.argv[7]) if len(sys.argv) > 7 else 8
elif mode == 'eval':
    UB, tab, SP, GROUPS, NDENSE = int(sys.argv[6]), sys.argv[7], float(sys.argv[8]), sys.argv[9], int(sys.argv[10]); NT = int(sys.argv[11]) if len(sys.argv) > 11 else 8
    # groups: 'all', 'qkv,o', or per group levels 'qkv=0.5,o=0.5,gu=0.3,down=0.5' (then <sparsity> is only a label)
    GSP = {g: SP for g in (('qkv', 'o', 'gu', 'down') if GROUPS == 'all' else GROUPS.split(','))} if '=' not in GROUPS else {a.split('=')[0]: float(a.split('=')[1]) for a in GROUPS.split(',')}
    GROUPS = set(GSP) if '=' not in sys.argv[9] else {sys.argv[9]}
    THR = {}
    if tab != '-' and SP > 0:
        z = np.load(tab); ql = list(z['qs'] if 'qs' in z.files else (0.2, 0.3, 0.4, 0.5, 0.6))
        THR = {k: float(z[k][ql.index(GSP[k.split(':')[1]])]) for k in z.files if ':' in k and k.split(':')[1] in GSP and GSP[k.split(':')[1]] > 0}
        if CBLK: THR = {k: float(z['b%d:%s' % (CBLK, k)][ql.index(GSP[k.split(':')[1]])]) for k in THR}   # H3b: block-norm thresholds
elif mode == 'ablate': UB, AKIND, ALAYER = int(sys.argv[6]), sys.argv[7], sys.argv[8]; ASET = {'%s:%s' % (l, 'o' if AKIND == 'attn' else 'down') for l in ALAYER.split(',')}; NT = int(sys.argv[9]) if len(sys.argv) > 9 else 8
else:
    UB, tab, RULE, SKF = int(sys.argv[6]), sys.argv[7], sys.argv[8], float(sys.argv[9]); NT = int(sys.argv[10]) if len(sys.argv) > 10 else 8
    z = np.load(tab); rr = np.concatenate([z[k] for k in z.files if k.startswith('ratio:')]); RTHR = float(np.quantile(rr, SKF)) if SKF > 0 else -1.0
    FDENSE = int(os.environ.get('C3_DENSE_FIRST', '0'))   # positions < FDENSE never skip (attention-sink tokens)
    print('ffnskip %s: global ratio threshold %.5f for skip fraction %g (train)' % (RULE, RTHR, SKF), flush=True)
resin = {}; rprev = {}; ffn_in = {}; ratios = collections.defaultdict(list); gaten = {}; gmask = {}
G4 = os.environ.get('C3_GRP4') if mode == 'eval' else None; ADUMP = os.environ.get('C3_ACTDUMP') if mode == 'calib' else None; adump = collections.defaultdict(list)
if G4:
    _g = np.load(G4); _ql = list(_g['qs']); G4THR = {int(k[4:]): float(_g[k][_ql.index(SP)]) for k in _g.files if k.startswith('thr:')}; G4P = {l: _g['perm:%d' % l] for l in G4THR}
KEEP = os.environ.get('C3_KEEPSTAT'); kc = {}; kn = collections.Counter(); ku = collections.defaultdict(lambda: [0.0, 0])
def ptr(p): return C.cast(p, C.POINTER(ggml_tensor)).contents
DENSE_W = set(filter(None, os.environ.get('C3_DENSE_W', '').split(',')))
nodes = []; mmk = {}; XREST = set(); EV = collections.defaultdict(list); pend = {}; unedited = collections.Counter()
inp = {}; outn = {}; phase = ['discover']; pos0 = [0]; samp = collections.defaultdict(list); rng = np.random.default_rng(0)
cnt = collections.defaultdict(lambda: [0.0, 0])   # group -> [zeroed elements, elements]
def cb(t, ask, ud):
    tt = t.contents
    if phase[0] == 'discover':   # every node, in compute order: the consumer plan below needs the whole graph
        if ask: return True
        op = ggml.ggml_op_desc(t); nodes.append((C.cast(t, C.c_void_p).value, bytes(tt.name), op, [s for s in tt.src if s], tt.view_src))
        if op != b'MUL_MAT': return True
        s0 = ptr(tt.src[0]); m = re.match(rb'^blk\.(\d+)\.(\w+)\.weight$', s0.name)
        if m and m.group(2).decode() in KIND and m.group(2).decode() not in DENSE_W:
            k = '%s:%s' % (int(m.group(1)), KIND[m.group(2).decode()]); inp[bytes(ptr(tt.src[1]).name)] = k; outn[bytes(tt.name)] = k; mmk[len(nodes)-1] = (k, bytes(ptr(tt.src[1]).name))
            if k.endswith(':down'): resin[b'ffn_inp-%d' % int(m.group(1))] = int(m.group(1))
            if m.group(2) == b'ffn_gate': gaten[bytes(tt.name)] = int(m.group(1))
        return True
    name = tt.name
    if mode == 'eval' and (name, ggml.ggml_op_desc(t)) in EV:   # a shared input's toggles around its other readers
        if ask: return True
        for xn, act in EV[(name, ggml.ggml_op_desc(t))]:
            e = pend[xn]
            if act == 'rezero': e[0][...] = e[2]; continue   # a target reads next: the edited input again
            if e[2] is None: e[2] = e[0].copy()
            e[0][...] = e[1]   # an unedited reader runs next (restore), or the last target ran (last)
            if act == 'last': del pend[xn]
    if mode == 'ablate':
        if ask: return outn.get(name) in ASET   # one layer, or a comma list of layers
        C.memset(tt.data, 0, tt.nb[3] * tt.ne[3]); cnt['ablated'][1] += 1; return True
    if mode == 'ffnskip' or (mode == 'calib' and (name in resin or (outn.get(name) or '').endswith(':down'))):
        if name in resin:   # residual entering the FFN of layer L: remember its per-token norm
            if ask: return True
            ffn_in[resin[name]] = np.linalg.norm(np.ctypeslib.as_array(C.cast(tt.data, C.POINTER(C.c_float)), shape=(tt.ne[1], tt.ne[0])), axis=1)
            if mode == 'ffnskip' or name not in inp: return True   # post-norm blocks: ffn_inp is also the gate/up input, sample it below
        k = outn.get(name)
        if k is not None and k.endswith(':down'):
            if ask: return True
            l = int(k.split(':')[0]); y = np.ctypeslib.as_array(C.cast(tt.data, C.POINTER(C.c_float)), shape=(tt.ne[1], tt.ne[0]))
            r = np.linalg.norm(y, axis=1)/(ffn_in[l] + 1e-30)
            if mode == 'calib': ratios[l].append(r.astype(np.float32)); return True
            use = r if RULE == 'oracle' else rprev.get(l-1)
            rprev[l] = r
            if use is not None:
                m = use < RTHR; m[:max(0, FDENSE - pos0[0])] = False; y[m] = 0.0; cnt['ffn'][0] += m.sum()
            cnt['ffn'][1] += len(r); return True
        if mode == 'ffnskip': return not ask
    gl = gaten.get(name)
    if gl is not None and mode in ('calib', 'eval') and (mode == 'calib' or '%d:gate' % gl in THR):   # E2: |SiLU(gate)|
        if ask: return True
        g = np.ctypeslib.as_array(C.cast(tt.data, C.POINTER(C.c_float)), shape=(tt.ne[1], tt.ne[0])); a = np.abs(g / (1.0 + np.exp(-g)))
        if mode == 'calib': samp['%d:gate' % gl].append(a.ravel()[rng.integers(0, a.size, 32768)].astype(np.float32))
        else: gmask[gl] = a < THR['%d:gate' % gl]
        return True
    k = inp.get(name)
    if ask: return k is not None and (mode == 'calib' or k in THR or (G4 is not None and k.endswith(':down')) or (k.endswith(':down') and '%s:gate' % k.split(':')[0] in THR))
    if k is None: return True
    if tt.type != 0 or tt.nb[1] != tt.ne[0]*4 or tt.ne[2]*tt.ne[3] != 1: unedited[k.split(':')[1]] += 1; return True   # reported, never silent
    x = np.ctypeslib.as_array(C.cast(tt.data, C.POINTER(C.c_float)), shape=(tt.ne[1], tt.ne[0]))
    if mode == 'eval' and name in XREST: pend[name] = [x, x.copy(), None]
    if mode == 'calib':
        if ADUMP and k.endswith(':down') and sum(len(a) for a in adump[k]) < 2048: adump[k].append(x.astype(np.float16))
        ax = np.abs(x).ravel(); samp[k].append(ax[rng.integers(0, ax.size, 32768)].astype(np.float32))
        for bw in (32, 64):   # H3b: L2 norm of each input block of bw columns (the Q4_0 block is 32 inputs)
            if x.shape[1] % bw == 0: bn = np.sqrt((x.reshape(x.shape[0], -1, bw)**2).sum(2)).ravel(); samp['b%d:%s' % (bw, k)].append(bn[rng.integers(0, bn.size, 8192)].astype(np.float32))
        d = np.abs(x).reshape(x.shape[0], -1, 32).max(2, keepdims=True)/127; cnt[k.split(':')[1]][0] += ((np.abs(x).reshape(x.shape[0], -1, 32) < 0.5*d) | (x.reshape(x.shape[0], -1, 32) == 0)).sum(); cnt[k.split(':')[1]][1] += x.size
        z0 = (x == 0); cnt['exact0:' + k.split(':')[1]][0] += z0.sum(); cnt['exact0:' + k.split(':')[1]][1] += x.size
        cnt['exact0:' + k][0] += z0.sum(); cnt['exact0:' + k][1] += x.size
        return True
    first = max(0, NDENSE - pos0[0])   # rows of this ubatch at positions < NDENSE stay dense
    if first >= x.shape[0]: return True
    xs = x[first:]
    if k.endswith(':down') and int(k.split(':')[0]) in gmask:   # E2: the gate rule's neurons
        gm = gmask.pop(int(k.split(':')[0]))[first:]; np.putmask(xs, gm, 0.0); cnt['gate'][0] += gm.sum(); cnt['gate'][1] += gm.size
        if k not in THR: return True
    if G4 and k.endswith(':down'):   # T1: whole groups of four neurons
        l = int(k.split(':')[0]); P = G4P[l]; mg = np.abs(xs[:, P]).reshape(xs.shape[0], -1, 4).max(2) < G4THR[l]
        m = np.zeros(xs.shape, bool); m[:, P] = np.repeat(mg, 4, axis=1); np.putmask(xs, m, 0.0); cnt['grp4'][0] += mg.sum(); cnt['grp4'][1] += mg.size
        if k not in THR: return True
    if CBLK:   # H3b: zero whole input blocks whose L2 norm is below the threshold
        xb = xs.reshape(xs.shape[0], -1, CBLK); mb = np.sqrt((xb**2).sum(2)) < THR[k]; xb[mb] = 0.0; m = np.repeat(mb, CBLK, axis=1)
    else: m = np.abs(xs) < THR[k]; np.putmask(xs, m, 0.0)
    g = k.split(':')[1]; cnt[g][0] += m.sum(); cnt[g][1] += m.size
    if KEEP and not CBLK:   # T5: keep frequency per column, and the union over 32-token windows
        kp = ~m; kc[k] = kc.get(k, 0) + kp.sum(0); kn[k] += kp.shape[0]
        nw = kp.shape[0] // 32
        if nw: ku[k][0] += kp[:nw * 32].reshape(nw, 32, -1).any(1).mean(1).sum(); ku[k][1] += nw
    return True
cbf = CB(cb)
L.llama_backend_init()
model = L.llama_model_load_from_file(model_path.encode(), L.llama_model_default_params()); assert model
cp = L.llama_context_default_params(); assert cp.n_batch == 2048 and cp.n_ubatch == 512, 'llama.h struct layout differs from dense_acts.py'
cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = UB; cp.n_seq_max = 1; cp.n_threads = NT; cp.n_threads_batch = NT; cp.cb_eval = cbf; cp.no_perf = True
ctx = L.llama_init_from_model(model, cp); assert ctx
vocab = L.llama_model_get_vocab(model); nv = L.llama_vocab_n_tokens(vocab); text = open(text_path, 'rb').read()
toks = (C.c_int32 * (len(text)+16))(); ntok = L.llama_tokenize(vocab, text, len(text), toks, len(text)+16, True, False); assert ntok > 0
tk = np.ctypeslib.as_array(toks, shape=(ntok,)).copy(); add_bos = L.llama_vocab_get_add_bos(vocab); bos = L.llama_vocab_bos(vocab)
n_chunks = min(n_chunks, ntok // 512)
CHUNKS = [int(x) for x in os.environ['C3_CHUNKS'].split(',')] if os.environ.get('C3_CHUNKS') else range(n_chunks)   # memo-25 T-A1: 0-based chunk list (ignores <n_chunks>); unset = unchanged
b = L.llama_batch_init(512, 0, 1); mem = L.llama_get_memory(ctx); first = 256
def run_chunk(c):
    ids = tk[c*512:(c+1)*512].copy()
    if add_bos: ids[0] = bos
    L.llama_memory_clear(mem, True); out = np.empty((512, nv), np.float32)
    for s in range(0, 512, UB):
        b.n_tokens = UB; pos0[0] = s
        for i in range(UB): b.token[i] = int(ids[s+i]); b.pos[i] = s+i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1
        assert L.llama_decode(ctx, b) == 0
        out[s:s+UB] = np.ctypeslib.as_array(L.llama_get_logits(ctx), shape=(UB, nv))
    return out, tk[c*512:(c+1)*512]
# discovery: one throwaway ubatch of the same size records which named tensors feed (and leave) the block mat-muls
b.n_tokens = UB
for i in range(UB): b.token[i] = int(tk[i]); b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1
assert L.llama_decode(ctx, b) == 0; phase[0] = 'run'
# consumer plan (model-generic): zeroing an input in place is exact only if nothing but its target mat-muls reads it
# (true for pre-norm blocks). Otherwise (post-norm: the input is the residual; parallel blocks) the input is restored
# after its last target mat-mul, which is exact if every other reader runs later; if not, the tool refuses the model.
VIEWS = {b'VIEW', b'RESHAPE', b'PERMUTE', b'TRANSPOSE'}; byp = {n[0]: i for i, n in enumerate(nodes)}; cons = collections.defaultdict(list)
for i, n in enumerate(nodes):
    for sp in n[3]: cons[sp].append(i)
plan = collections.Counter(); FORCE = os.environ.get('C3_FORCE_RESTORE') == '1'   # test hook: restore path on every input
for xn in inp:
    ti = [i for i, kx in mmk.items() if kx[1] == xn]
    p = nodes[ti[0]][3][1]
    while p in byp and nodes[byp[p]][4]: p = nodes[byp[p]][4]   # base tensor of a view chain
    clo, q = {p}, [p]
    while q:
        for i in cons[q.pop()]:
            if nodes[i][2] in VIEWS and nodes[i][0] not in clo: clo.add(nodes[i][0]); q.append(nodes[i][0])
    rd = sorted({i for c in clo for i in cons[c] if nodes[i][2] not in VIEWS}); tg = [i for i in rd if i in mmk]; ot = [i for i in rd if i not in mmk]
    assert len({mmk[i][0] for i in tg}) == 1, 'input %s feeds mat-muls of different groups %s: unsupported block layout' % (xn, {mmk[i][0] for i in tg})
    if ot or FORCE:
        assert not ot or min(tg) < min(ot), 'input %s is read by %s before its first target mat-mul: unsupported' % (xn, nodes[ot[0]][1])
        # restore before each unedited reader, zero again before the next target, restore for good after the last target
        ev = [(a, 'restore' if a in mmk else 'rezero') for a, b in zip(rd, rd[1:]) if (a in mmk) != (b in mmk) and a != max(tg)] + [(max(tg), 'last')]
        for i, act in ev: EV[(nodes[i][1], nodes[i][2])].append((xn, act))
        XREST.add(xn); plan[('restore:' if len(ev) == 1 else 'toggle%d:' % len(ev)) + inp[xn].split(':')[1]] += 1
    else: plan['inplace:' + inp[xn].split(':')[1]] += 1
_kc = collections.Counter((n[1], n[2]) for n in nodes); assert all(_kc[k] == 1 for k in EV), 'toggle node not unique by (name, op)'
print('consumer plan: %s' % dict(sorted(plan.items())), flush=True)
print('discovered inputs: %d (%s); thresholds in use: %d' % (len(inp), dict(collections.Counter(v.split(':')[1] for v in inp.values())), len(THR) if mode == 'eval' else 0), flush=True)
t0 = time.time(); nll = []; line = []
for c in CHUNKS:
    lg, ids = run_chunk(c)
    assert not pend, 'inputs not restored: %s' % list(pend)
    if mode == 'calib':
        if (c+1) % 4 == 0: print('calib chunk', c+1, '%.0fs' % (time.time()-t0), flush=True)
        continue
    l = lg[first:511].astype(np.float64); mx = l.max(1); tgt = ids[first+1:512]
    nll.append(np.log(np.exp(l - mx[:, None]).sum(1)) + mx - l[np.arange(255), tgt])
    line.append('[%d]%.4f' % (c+1, np.exp(np.concatenate(nll).mean())))
    if (c+1) % 4 == 0 or c == n_chunks-1: print(','.join(line[-4:]), '%.0fs' % (time.time()-t0), flush=True)
if mode == 'calib':
    np.savez(out_path, **{k: np.quantile(np.concatenate(v), QS) for k, v in samp.items()}, **{'ratio:%d' % l: np.concatenate(v) for l, v in ratios.items()}, qs=np.array(QS))
    if ADUMP:   # T1 tables built in memory (the dump itself is about 2 GB per 7B model)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c3_grp4_table import table
        acts = {'act:%s' % k.split(':')[0]: np.concatenate(v)[:2048] for k, v in adump.items()}
        for o in ('file', 'clustered'): np.savez('%s-%s.npz' % (ADUMP, o), **table(acts, o)); print('wrote %s-%s.npz' % (ADUMP, o))
    print('wrote', out_path, len(samp), 'inputs; quantiles', QS, '; UNEDITED inputs %s' % dict(unedited) if unedited else '')
    print('stock exact Q8_0 zeros (|x| < d/2 in each 32-block), train: ' + ', '.join('%s %.4f' % (g, z/n) for g, (z, n) in sorted(cnt.items()) if ':' not in g))
    print('exact float zeros per group: ' + ', '.join('%s %.4f' % (g[7:], z/n) for g, (z, n) in sorted(cnt.items()) if g.count(':') == 1))
    print('exact float zeros per input: ' + ', '.join('%s %.4f' % (g[7:], z/n) for g, (z, n) in sorted(cnt.items(), key=lambda a: (a[0].split(':')[-1], int(a[0].split(':')[1]) if a[0].count(':') == 2 else -1)) if g.count(':') == 2))
else:
    per_chunk = [float(v.mean()) for v in nll]
    tag = ('sp %g groups %s dense_first %d%s%s' % (SP, ','.join(sorted(GROUPS)), NDENSE, ' block %d' % CBLK if CBLK else '', ' grp4 %s' % os.path.basename(G4) if G4 else '') + (' densew %s' % ','.join(sorted(DENSE_W)) if DENSE_W else '')) if mode == 'eval' else ('ablate %s layer %s' % (AKIND, ALAYER)) if mode == 'ablate' else ('ffnskip %s %g%s' % (RULE, SKF, ' dense_first %d' % FDENSE if FDENSE else ''))
    real = ', '.join('%s %.4f' % (g, z/max(n, 1)) for g, (z, n) in sorted(cnt.items()) if g != 'ablated')
    print('RESULT ub %d %s: PPL %.4f over %d chunks; realised zeroed fraction: %s%s' % (UB, tag, np.exp(np.concatenate(nll).mean()), n_chunks, real or '-', '; UNEDITED inputs %s' % dict(unedited) if unedited else ''))
    print('PERCHUNK ' + json.dumps({'ub': UB, 'tag': tag, 'nll': per_chunk}))
    if KEEP: np.savez(KEEP, **{'freq:' + k: v / kn[k] for k, v in kc.items()}, **{'union32:' + k: np.array(u[0] / max(u[1], 1)) for k, u in ku.items()}); print('wrote', KEEP)
