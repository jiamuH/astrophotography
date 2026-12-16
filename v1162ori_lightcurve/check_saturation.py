"""Are the variable stars saturated in the 60 s gain 100 frames of 13 December? Raw peak pixel counts in single frames."""
import glob,warnings; warnings.filterwarnings('ignore'); import numpy as np; from astropy.io import fits; from astropy.wcs import WCS
from photometry import catalogue
ids,cat=catalogue(); z=np.load('photometry.npz'); F=sorted(glob.glob('/Volumes/Jiamu12/asiair_data/Dec_13_2026/Plan/Light/NGC 1999/Light*.fit')); print(len(F),'frames; header:',{k:fits.getheader(F[0]).get(k) for k in ('DATE-OBS','EXPTIME','GAIN','CCD-TEMP')},' with sky position:',sum('CRVAL1' in fits.getheader(f) for f in F[::20]),'of',len(F[::20]))
T={'V1162 Ori':3016425247889950080,'V1643 Ori':3016516610434284672}
for l in open('vsx.tsv'):
    q=l.split('\t')
    if q[0].strip() in ('BF Ori','ASAS J053121-0723.7'): T[q[0].strip()]=ids[np.argmin(np.hypot((cat[:,0]-float(q[1])),cat[:,1]-float(q[2])))]
for f in (F[2],F[60],F[90],F[130],F[175]):
    d,h=fits.getdata(f,header=True); w=WCS(h); out=[]
    for n,i in T.items():
        k=np.where(ids==i)[0][0]; x,y=[int(v) for v in w.all_world2pix(*cat[k,:2],0)]; c=d[y-14:y+15,x-14:x+15]; out.append('%s: peak %d, pixels above 60000: %d'%(n,c.max(),(c>60000).sum()) if c.size else n+' outside')
    print(f[-28:-4],' | '.join(out))
for n,i in T.items(): k=np.where(ids==i)[0][0]; print(n,'G %.2f, night 1 typical peak %.0f'%(cat[k,2],np.nanmedian(z['peak'][:,k])))
p=np.nanmedian(z['peak'],0); G=cat[:,2]; print('night 1 median peak by G:',[(g,round(float(np.nanmedian(p[abs(G-g)<.2])))) for g in (9,9.5,10,10.5,11,11.5,12)])
