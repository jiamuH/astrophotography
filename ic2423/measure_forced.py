"""Brightness of OJ 287, IL Cancri and all catalogue stars at their known positions (no searching, so faint sources are not biased), weighted with a profile WIDE times broader than the stars (first argument, default 1.6), so the result hardly depends on where a star falls on the pixels.
Frame positions come from the centroids of bright stars in photometry.npz (run measure.py first). -> forced.npz: flux and noise [frame, star, red/green/blue]"""
import sys,time,numpy as np; WIDE=float(sys.argv[1]) if len(sys.argv)>1 else 1.6; sys.path.insert(0,'../v1162ori_lightcurve')
from concurrent.futures import ProcessPoolExecutor
from astropy.io import fits; from photometry import calibration
z=np.load('photometry.npz'); cat=z['cat']; G=cat[:,2]; T=lambda a:np.column_stack([a[:,0]**i*a[:,1]**j for i in range(4) for j in range(4-i)])
ra0,de0=np.radians([134.08,20.12]); ra,de=np.radians(cat[:,:2]).T; q=np.sin(de0)*np.sin(de)+np.cos(de0)*np.cos(de)*np.cos(ra-ra0); SKY=np.column_stack([np.cos(de)*np.sin(ra-ra0)/q,(np.cos(de0)*np.sin(de)-np.sin(de0)*np.cos(de)*np.cos(ra-ra0))/q])*40
def job(n):
    dark,flat,(hy,hx)=calibration(2); d=(fits.getdata(z['files'][n]).astype('f4')-dark)/flat; d[hy,hx]=np.median([d[hy-2,hx],d[hy+2,hx],d[hy,hx-2],d[hy,hx+2]],0)
    c=np.stack([d[0::2,0::2],(d[0::2,1::2]+d[1::2,0::2])/2,d[1::2,1::2]]); p=z['pos'][n]; g=np.isfinite(p).all(1)&(G<12.3)&(np.nanmax(z['peak'],0)<55000); A=T(SKY)
    for _ in range(5): C=np.linalg.lstsq(A[g],p[g],rcond=None)[0]; r=np.hypot(*(A@C-p).T); g=np.isfinite(r)&(G<12.3)&(r<max(.1,3*np.median(r[g])))
    P=A@C; w=np.median(z['width'][n][(G<11.5)&(G>9.5)&np.isfinite(z['width'][n])])/2.355; w=max(w,.6)*WIDE; F=np.full((len(G),3),np.nan); N=F.copy(); R=15
    for k,(u,v) in enumerate(P):
        i,j=int(round(v)),int(round(u))
        if i<R or j<R or i+R>=c.shape[1] or j+R>=c.shape[2]: continue
        Y,X=np.mgrid[i-R:i+R+1,j-R:j+R+1]; r=np.hypot(X-u,Y-v); ann=(r>9)&(r<15)
        for b in range(3): e=.25*(1-b); m=np.exp(-((X-u-e)**2+(Y-v-e)**2)/2/w**2)*(r<6); t=c[b,i-R:i+R+1,j-R:j+R+1]; s=np.median(t[ann]); sd=1.4826*np.median(abs(t[ann]-s)); s=np.mean(t[ann&(abs(t-s)<2.5*sd)]); F[k,b]=(m*(t-s)).sum()/(m*m).sum(); N[k,b]=sd/np.sqrt((m*m).sum())
    return F,N,w,int(g.sum())
if __name__=='__main__':
    t=time.time()
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(job,range(len(z['files']))))
    np.savez('forced.npz',flux=np.stack([r[0] for r in R]),noise=np.stack([r[1] for r in R]),width=[r[2] for r in R]); print('saved forced.npz, star width %.2f to %.2f binned pixels, position stars at least %d, %.0f s'%(min(r[2] for r in R),max(r[2] for r in R),min(r[3] for r in R),time.time()-t))
