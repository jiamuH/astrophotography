"""rcastro/duoband.fits -> rcastro/halpha_rayleigh.fits: noise reduced, stars removed, scaled to Rayleigh with the SHASSA survey (two numbers only: zero level and scale, plus a plane for the sky gradient)."""
import subprocess,numpy as np; from astropy.io import fits
u=fits.getdata('rcastro/duoband.fits').astype('f4'); cov=np.isfinite(u[0]); u=np.where(cov,u,np.nanmedian(u,(1,2),keepdims=True)); z=200.; F=65535.
fits.writeto('rcastro/duo_in.fits',((u+z)/F).clip(0,1).astype('f4'),overwrite=True); RC='/Applications/RC-Astro/CLI/rc-astro'
for p,s,d,q in (('nxt','duo_in','duo_dn',['--denoise','0.7']),('sxt','duo_dn','duo_sl',[])):
    r=subprocess.run([RC,'--no-banner',p,'rcastro/%s.fits'%s,'-o','rcastro/%s.fits'%d,'--overwrite',*q],capture_output=True,text=True); print(p,'finished' if r.returncode==0 else r.stdout+r.stderr); r.check_returncode()
a=fits.getdata('rcastro/duo_sl.fits')[0]*F-z; n=16; H,W=a.shape[0]//n,a.shape[1]//n; b=np.median(a[:H*n,:W*n].reshape(H,n,W,n).transpose(0,2,1,3).reshape(H,W,-1),2); m=np.load('rcastro/shassa_blocks.npy'); y,x=np.mgrid[:H,:W]; k=cov[:H*n:n,:W*n:n]&(y*n>900)&(y>0)
P=np.stack([np.ones(H*W),x.ravel()/W,y.ravel()/H,m.ravel()],1); g=k.ravel().copy()
for _ in range(8): q=np.linalg.lstsq(P[g],b.ravel()[g],rcond=None)[0]; r=b.ravel()-P@q; g=k.ravel()&(abs(r)<3*1.4826*np.median(abs(r[g])))
ny,nx=a.shape; Y,X=np.ogrid[:ny,:nx]; h=(a-(q[0]+q[1]*X/n/W+q[2]*Y/n/H))/q[3]; print('scale %.4f counts per Rayleigh; scatter against survey %.0f Rayleigh'%(q[3],1.4826*np.median(abs(r[g]))/q[3]))
fits.writeto('rcastro/halpha_rayleigh.fits',np.where(cov,h,np.nan).astype('f4'),overwrite=True); print('levels',np.nanpercentile(np.where(cov,h,np.nan),[1,50,95,99]).round(0))
