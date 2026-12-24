Rg, tj = 24.23, 200e-6
q = 4096*4096*18/32/1e6; ff = 11008*4096*18/32/1e6; kvy = 4096*512*18/32/1e6
subj = {"Yi": (32, kvy, 64000), "Llama-2": (32, q, 32000), "DeepSeek": (30, q, 102400)}
for Rc in (12.95, 19.5):
    S = Rg + Rc; H = tj*Rg*Rc/S*1e3  # MB
    print(f"Rc {Rc}: base {Rg/S:.3f} joinMB {H:.2f}")
    for n, (L, kv, V) in subj.items():
        groups4 = [q+2*kv, q, 2*ff, ff]
        f = [Rg/S - H/B for B in groups4]
        copy = sum(fi*B for fi, B in zip(f, groups4))*L/1e3
        body = (2*q+2*kv+3*ff)
        def t(nj): return (body/S/1e3 + nj*tj*Rg/S)*L*1e3  # ms
        head = V*4096*210/256/1e6
        print(f"  {n}: f {[round(x,3) for x in f]} copy {copy:.2f} GB  t7 {t(7):.1f} t4 {t(4):.1f} t3 {t(3):.1f} t2 {t(2):.1f}  head {head:.0f} MB {head/S:.1f} ms  2j+head tok/s {1000/(t(2)+head/S):.2f}")
