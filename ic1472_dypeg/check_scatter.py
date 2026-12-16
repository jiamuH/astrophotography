"""What drives the frame-to-frame scatter? Usage: python3 check_scatter.py"""
import numpy as np; z=np.load('photometry.npz'); L=np.load('lightcurves.npz'); R=L['R']; G=L['cat'][:,2]; rms=L['rms']; P=z['pos']; ok=np.isfinite(R).mean(0)>.9
for a,b in ((8,9),(9,10),(10,11),(11,12),(12,13)):
    g=ok&(G>=a)&(G<b)&(L['peak']<50000); d=np.diff(R[:,g],axis=0); pt=1.4826*np.nanmedian(abs(d-np.nanmedian(d,0)),0)/2**.5
    f=z['flux'][:,g,1,2]; ph=1.0857*np.sqrt(np.nanmedian(f,0)*.243*2+np.pi*25*np.nanmedian(z['noise'][:,g,1]*.243*2,0)**2)/(np.nanmedian(f,0)*.243*2); print('G %d-%d n %d total scatter %.4f frame-to-frame %.4f photon+sky expected %.4f'%(a,b,g.sum(),np.median(rms[g]),np.median(pt),np.median(ph)))
d=np.arange(len(R)); g=np.where(ok&(G>9)&(G<11)&(L['peak']<50000))[0]; Y=R[:,g]-np.nanmedian(R[:,g],0); j=np.r_[0,np.hypot(*np.diff(np.nanmedian(P[:,g],1),axis=0).T)*2]; print('dither jumps at frames',np.where(j>4)[0]+1)
s=np.split(d,np.where(j>4)[0]); print('scatter within a dither position %.4f, between positions %.4f'%(np.median([np.nanmedian(np.nanstd(Y[q],0)) for q in s if len(q)>4]),np.nanmedian(np.nanstd([np.nanmean(Y[q],0) for q in s if len(q)>4],0))))
fx,fy=P[:,g,0]%1,P[:,g,1]%1; q=np.isfinite(Y)&np.isfinite(fx); 
for n,v in (('x',fx),('y',fy)): print('residual versus position inside the 2-pixel cell,',n,[round(float(np.nanmean(Y[q&(v>=a)&(v<a+.2)])),4) for a in (0,.2,.4,.6,.8)])
