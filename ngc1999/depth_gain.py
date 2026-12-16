import numpy as np
L=lambda n:np.load('rcastro/stars_%s.npy'%n); a=L('2026-12-12_20'); D={'NGC 1999 Dec 2026':(a,6.3,446,20)}; print('depth = number of frames x (star flux / noise)^2, relative to the new stack')
D.update({'M 42 Mar 1 2026':(L('2026-03-01_30'),41.9,179,30),'M 42 Mar 3 2026':(L('2026-03-03_15'),36.7,100,15),'M 42 Feb 2025':(L('2025-02-25_15'),19.9,60,15)}); tot=1
for k,(b,n,N,t) in D.items():
    d=np.hypot((b[:,None,0]-a[None,:,0])*np.cos(.11),b[:,None,1]-a[None,:,1])*3600; j=d.argmin(1); ok=(d.min(1)<15); r=b[ok,2]/a[j[ok],2]; R=np.median(r); dep=N*(R/n)**2/(446*(1/6.3)**2); print('%-18s %3d frames x %d s, %3d shared stars, flux per frame %.2f x (scatter %.2f), depth %.3f'%(k,N,t,ok.sum(),R,1.4826*np.median(abs(r-R)),dep)); tot+=dep*(k[0]=='M')
print('combined depth %.2f -> signal to noise x %.2f in the overlap'%(tot,tot**.5))
