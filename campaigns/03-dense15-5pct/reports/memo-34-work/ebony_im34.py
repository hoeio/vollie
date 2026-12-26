import struct,numpy as np
def load(p):
    f=open(p,'rb'); n,=struct.unpack('<i',f.read(4)); d={}
    for _ in range(n):
        l,=struct.unpack('<i',f.read(4)); k=f.read(l).decode(); c,m=struct.unpack('<ii',f.read(8)); d[k]=np.frombuffer(f.read(4*m),'<f4').copy()/max(c,1)
    return d
if __name__=='__main__':
    import sys; d=load(sys.argv[1]); print(len(d))
    for k in ['attn_q','attn_output','ffn_gate','ffn_down']:
        for b in (0,1,4,12,20,28,31):
            v=d.get(f'blk.{b}.{k}.weight')
            if v is None: continue
            s=np.sort(v)[::-1]; c=s.cumsum()/s.sum(); print(k,b,len(v),'top1 %.3f top8 %.3f top64 %.3f top256 %.3f top1024 %.3f'%(c[0],c[7],c[63],c[255],c[1023]), np.argsort(v)[::-1][:4])
