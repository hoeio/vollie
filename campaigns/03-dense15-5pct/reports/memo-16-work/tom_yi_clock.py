# clock-matched per-token op ratios, R80 device JSON
import json,re,sys,statistics as st
d=json.load(open(sys.argv[1]))
rx=re.compile(r'(gate|up|down) (\d+):(\d+)\+(\d+)')
P={}
for r in d['runs']:
    if r['phase']!='on' or r.get('error'): continue
    for l in r['prof']:
        if not l.startswith('cpu-prof'): continue
        if int(re.search(r'tok=(\d+)',l).group(1))<2: continue
        m4=int(re.search(r'mhz=(\d+)/',l).group(1))
        us=int(re.search(r'us/token=(\d+)',l).group(1))
        o={k:int(c)+int(w) for k,n,c,w in rx.findall(l)}
        o['us']=us; o['ffn']=o['gate']+o['up']+o['down']; o['rest']=us-o['ffn']
        P.setdefault((r['model'],m4,r['arm']),[]).append(o)
print('model mhz4 | n stock/nosub | ratio nosub/stock of per-token medians: gate up down ffn us rest(=us-ffn)')
for m in ['yi15-6b','llama2-7b','deepseek7b']:
    for c in sorted({k[1] for k in P if k[0]==m}):
        S=P.get((m,c,'stock'),[]);N=P.get((m,c,'nosub'),[])
        if not S or not N: print(m,c,len(S),len(N),'one arm only'); continue
        f=lambda L,k: st.median(x[k] for x in L)
        print(m,c,len(S),len(N),' '.join('%s=%.3f'%(k,f(N,k)/f(S,k)) for k in ['gate','up','down','ffn','us','rest']), ' stock gate %d down %d rest %d'%(f(S,'gate'),f(S,'down'),f(S,'rest')))
    # arm-pooled (as the parser does, ignoring clock)
    S=[x for k,v in P.items() if k[0]==m and k[2]=='stock' for x in v];N=[x for k,v in P.items() if k[0]==m and k[2]=='nosub' for x in v]
    f=lambda L,k: st.median(x[k] for x in L)
    print(m,'pooled',len(S),len(N),' '.join('%s=%.3f'%(k,f(N,k)/f(S,k)) for k in ['gate','up','down','ffn','us','rest']))
    print(m,'share of tokens at 1881: stock %.2f nosub %.2f'%(sum(1 for k,v in P.items() if k[0]==m and k[2]=='stock' and k[1]>1555 for x in v)/len(S), sum(1 for k,v in P.items() if k[0]==m and k[2]=='nosub' and k[1]>1555 for x in v)/len(N)))
