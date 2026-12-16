"""Which SDSS galaxies are detected in the IC 2423 stack? Prints the brightest with NED names and saves galaxies_detected.csv. Positions: Gaia stars mapped to stack pixels."""
import numpy as np,json,urllib.request as R,urllib.parse as P; from astropy.io import fits; from astropy.table import Table
z=np.load('photometry.npz'); cat=z['cat']; pos=z['pos'][54]*2+.5; RA0,DE0=133.70,20.22
def plane(ra,de): ra,de,a,d=np.radians(ra),np.radians(de),np.radians(RA0),np.radians(DE0); q=np.sin(d)*np.sin(de)+np.cos(d)*np.cos(de)*np.cos(ra-a); return np.cos(de)*np.sin(ra-a)/q*40,(np.cos(d)*np.sin(de)-np.sin(d)*np.cos(de)*np.cos(ra-a))/q*40
T=lambda u,v:np.column_stack([np.ravel(u)**i*np.ravel(v)**j for i in range(4) for j in range(4-i)])
A=T(*plane(cat[:,0],cat[:,1])); g=np.isfinite(pos).all(1)&(np.nanmax(z['peak'],0)<55000)
for _ in range(6): C=np.linalg.lstsq(A[g],pos[g],rcond=None)[0]; r=np.hypot(*(A@C-pos).T); g=np.isfinite(r)&(r<max(.3,3*np.median(r[g])))
topix=lambda ra,de:(T(*plane(np.atleast_1d(ra),np.atleast_1d(de)))@C).T   # x, y in stack pixels
if __name__=='__main__':
    print('position map: %d stars, median residual %.2f px'%(g.sum(),np.median(r[g]))); im=fits.getdata('ic2423_stack.fits').astype('f4').mean(0); ny,nx=im.shape; t=Table.read('sdss_galaxies.csv',format='ascii.csv',comment='#'); x,y=topix(t['ra'],t['dec']); Y,X=np.mgrid[-15:16,-15:16]; rr=np.hypot(X,Y)
    def sn(a,b): i,j=int(round(b)),int(round(a)); c=im[i-15:i+16,j-15:j+16]; k=c[(rr>10)]; m=np.median(k); s=1.4826*np.median(abs(k-m)); return (c[rr<4]-m).sum()/s/np.sqrt((rr<4).sum())
    inside=(x>40)&(x<nx-40)&(y>40)&(y<ny-40); t=t[inside]; t['x'],t['y']=x[inside],y[inside]; t['sn']=[sn(a,b) for a,b in zip(t['x'],t['y'])]; rng=np.random.default_rng(1); rnd=np.array([sn(*p) for p in zip(rng.uniform(40,nx-40,2000),rng.uniform(40,ny-40,2000))]); print(len(t),'SDSS galaxies r<17 inside frame;',(t['sn']>5).sum(),'above 5 sigma; random positions above 5 sigma: %.1f%%; background bias median %.2f'%(100*(rnd>5).mean(),np.median(rnd))); t.sort('petroMag_r'); t.write('galaxies_detected.csv',overwrite=True)
