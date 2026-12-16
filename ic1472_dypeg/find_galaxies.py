"""Galaxies with a diameter above 0.6 arcmin, or NGC/IC names, inside the IC 1472 field on most frames"""
import numpy as np,warnings; warnings.filterwarnings('ignore'); from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord
z=np.load('photometry.npz'); W=[WCS(fits.getheader(z['files'][i])) for i in (0,80,160)]
T=lambda f:[r for r in ([c.strip() for c in l.rstrip('\n').split('\t')] for l in open(f) if l[0]!='#' and l.strip())][3:]; rows=T('pgc.tsv')
gl=[(float(r[3]),float(r[4]),r) for r in T('glade.tsv')]
out=[]
for r in rows:
    c=SkyCoord(r[1]+' '+r[2],unit=('hourangle','deg')); ra,de=round(c.ra.deg,5),round(c.dec.deg,5); d=10**float(r[5])/10 if r[5] and float(r[5])<9 else 0
    p=[w.all_world2pix(ra,de,0,quiet=True) for w in W]; e=min(min(x,6247-x,y,4175-y) for x,y in p)
    if e<60 or not(d>.6 or 'IC' in r[8] or 'NGC' in r[8]): continue
    m=[g for g in gl if np.hypot((g[0]-ra)*.955,g[1]-de)*3600<12]; out.append((-d,r[0],ra,de,r[4],round(d,2),r[6],r[7],r[8][:45],int(e),m[0][2][5:8] if m else ''))
for o in sorted(out): print(*o[1:],sep=' | ')
