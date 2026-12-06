# memo-17 (bonnie): split of the per-token time outside the FFN, R80 device JSON.
# usage: python3 -I bonnie_rest.py <vollie-research-r44-...json>
# Per-token medians (tokens 2..32, valid gated runs) per model / A78 clock / arm of:
#   us (graph, thread 0), head, MUL_MAT total, GLU, gate/up/down (compute+wait),
#   attn = MUL_MAT - ffn - head (q,k,v,o + the two KV MUL_MATs), other = us - MUL_MAT - GLU (ops the line does not name)
# and per run: outside-graph = (duration - ttft - sum us[2..32]) / 31, sample_ms.
import json,re,sys,statistics as st
d=json.load(open(sys.argv[1]))
rx=re.compile(r'(gate|up|down) (\d+):(\d+)\+(\d+)')
med=lambda L: st.median(L)
P={};O={}
for r in d['runs']:
    if r['phase']!='on' or r.get('error'): continue
    s=0;clk=set()
    for l in r['prof']:
        t=int(re.search(r'tok=(\d+)',l).group(1))
        if t<2: continue
        m4=int(re.search(r'mhz=(\d+)/',l).group(1)); clk.add(m4)
        o={'us':int(re.search(r'us/token=(\d+)',l).group(1)),'head':int(re.search(r'head=(\d+)',l).group(1))}
        mm=re.search(r'MUL_MAT (\d+):(\d+)\+(\d+)',l); g=re.search(r'GLU (\d+):(\d+)\+(\d+)',l)
        o['mm']=int(mm.group(2))+int(mm.group(3)); o['mm_wait']=int(mm.group(3)); o['nmm']=int(mm.group(1))
        o['glu']=int(g.group(2))+int(g.group(3))
        o['nodes']=int(re.search(r'nodes=(\d+)',l).group(1)); o['barriers']=int(re.search(r'barriers=(\d+)',l).group(1))
        for k,n,c,w in rx.findall(l): o[k]=int(c)+int(w); o[k+'_w']=int(w)
        o['ffn']=o['gate']+o['up']+o['down']; o['ffn_wait']=o['gate_w']+o['up_w']+o['down_w']
        o['attn']=o['mm']-o['ffn']-o['head']; o['other']=o['us']-o['mm']-o['glu']; o['rest']=o['us']-o['ffn']
        s+=o['us']; P.setdefault((r['model'],m4,r['arm']),[]).append(o)
    us=[int(re.search(r'us/token=(\d+)',l).group(1)) for l in r['prof']]
    oth=[];mf=[]
    for l in r['prof']:
        mm=re.search(r'MUL_MAT (\d+):(\d+)\+(\d+)',l); g=re.search(r'GLU (\d+):(\d+)\+(\d+)',l)
        oth.append(int(re.search(r'us/token=(\d+)',l).group(1))-int(mm.group(2))-int(mm.group(3))-int(g.group(2))-int(g.group(3)))
        mf.append(int(re.search(r'majflt=(\d+)',l).group(1)))
    win=(r['duration_ms']-r['ttft_ms'])*1000  # the metric's window: decode_tps = 31 / win
    O.setdefault((r['model'],r['arm']),[]).append(((win-sum(us))/32, us[0]-med(us[1:]), oth[0]-med(oth[1:]), mf[0], med(us[1:])/31, r['sample_ms']/32*1000))
K=['us','ffn','rest','attn','head','other','glu','mm_wait','ffn_wait','nmm','nodes','barriers']
print('per-token medians, us (tokens 2..32); model clock arm n | '+' '.join(K))
for k in sorted(P):
    L=P[k]; print(k[0],k[1],k[2],len(L),'|',' '.join('%s=%d'%(q,med([x[q] for x in L])) for q in K))
print('\nrun level (the window duration - ttft holds 32 one-token graphs; the metric divides it by 31); medians over runs, us')
print('model arm | outside the graph per graph | first graph excess: whole, unnamed ops, its major faults | one median graph / 31 | sampler per token')
for k in sorted(O):
    L=O[k]; print(k[0],k[1],'|',' '.join('%d'%med([x[i] for x in L]) for i in range(6)))
