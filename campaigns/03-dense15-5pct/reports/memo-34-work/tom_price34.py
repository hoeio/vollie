# B GB; head ms cool/hot; other(cool/hot) = graph - MUL_MAT (device R89 T runs); metric factor
M={'Yi':(3.114,10.2,11.9,9.6,11.2,1.043),'L2':(3.643,5.15,5.9,11.4,13.0,1.042),'DS':(3.42,15.7,18.9,11.9,13.8,1.055)}
N={'Yi':(128,96),'L2':(128,96),'DS':(120,90)}
def t(m,rate,j,hot=0,head=1,ff=0):
    B,hc,hh,oc,oh,f=M[m]; return 1000/((B/rate*1e3+N[m][ff]*j/1e3+(hh if hot else hc)*head+(oh if hot else oc))*f)
for nm,rate,j,hot in [('cool lane dense 19.9+19.9 (R87 Pb)',39.8,30,0),('cool, GPU 24.2 + dense CPU 20',44.2,30,0),('cool, GPU 19.9 + K1s 18 touched',19.9+18/.6425,30,0),('cool, GPU 24.2 + K1s 18',24.2+28,30,0),('cool, GPU 24.2+K1s 20.5',24.2+31.9,30,0),('hot, 14.8+16.9 dense',31.7,30,1),('hot 14.8 + K1s 13.0 = K1 as measured',14.8+20.2,30,1),('hot 14.8 + K1s 16',14.8+24.9,30,1),('hot 18.3+K1s 18',18.3+28,30,1),('CPU only K1 as measured 17.7 (cool)',27.5,0,0),('CPU only K1s 21 touched',32.7,0,0),('CPU only K1s 25',38.9,0,0),('CPU only hot b1s 23.5',23.5,0,1),('CPU only hot K1s 18',28,0,1),('CPU today b1s 27',27,0,0)]:
    print('%-42s'%nm,' / '.join('%.2f'%t(m,rate,j,hot) for m in M),' | FF, half head:',' / '.join('%.2f'%t(m,rate,j,hot,.5,1 if j else 0) for m in M))
