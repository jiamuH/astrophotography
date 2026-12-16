"""Which catalogued galaxies (HyperLEDA, pgc.tsv) are detected in stack_field.fits? Writes detected_galaxies.csv"""
import numpy as np,warnings; warnings.filterwarnings('ignore'); from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord; from scipy.ndimage import gaussian_filter
h=fits.open('stack_field.fits'); im=h[0].data; wt=h[1].data[1]; w=WCS(h[0].header).celestial; L=np.nanmean(im,0); ok=np.isfinite(L)&(wt>30); L=np.where(ok,L,0); ny,nx=L.shape
rows=[r for r in ([c.strip() for c in l.rstrip('\n').split('\t')] for l in open('pgc.tsv') if l[0]!='#' and l.strip())][3:]; c=SkyCoord([r[1]+' '+r[2] for r in rows],unit=('hourangle','deg')); X,Y=w.all_world2pix(c.ra.deg,c.dec.deg,0); D=np.array([10**float(r[5])/10 if r[5] and float(r[5])<9 else 0 for r in rows])
yy,xx=np.mgrid[-25:26,-25:26]; rr=np.hypot(xx,yy)
def ap(x,y,r=4.5):
    i,j=int(round(y)),int(round(x))
    if i<30 or j<30 or i>ny-31 or j>nx-31 or not ok[i-25:i+26,j-25:j+26].all(): return np.nan
    t=L[i-25:i+26,j-25:j+26]; a=t[(rr>13)&(rr<25)]; return (t-np.median(a))[rr<r].sum()
rng=np.random.default_rng(1); B=np.array([ap(*p) for p in rng.uniform([0,0],[nx,ny],(9000,2))]); B=B[np.isfinite(B)]; m=np.median(B); lo=m-np.percentile(B,15.87); print('empty apertures',len(B),'noise %.0f'%lo)
S=np.array([(ap(x,y)-m)/lo for x,y in zip(X,Y)]); ins=np.isfinite(S); print('catalogued galaxies inside the stack:',ins.sum(),'| above 5 sigma:',(S>5).sum(),'| 3 to 5 sigma:',((S>3)&(S<=5)).sum()); f=(B-m)/lo; print('random positions above 5 sigma (chance alignments with stars): %.1f%%'%(100*(f>5).mean()))
g=[l.split('\t') for l in open('gaia_stars.tsv') if l[:15].isdigit()]; 
with open('detected_galaxies.csv','w') as o:
    o.write('pgc,ra,dec,diameter_arcmin,signal_to_noise,name\n')
    for k in np.argsort(-S):
        if ins[k] and S[k]>5: o.write('%s,%.5f,%.5f,%.2f,%.1f,%s\n'%(rows[k][0],c.ra.deg[k],c.dec.deg[k],D[k],S[k],' '.join(rows[k][8].split()[:1])))
