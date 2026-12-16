"""Altitude and azimuth of candidate targets, 19:50 to 22:00 PST on 2026 December 12, from Santa Barbara."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, astropy.units as u, subprocess
from astropy.time import Time; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None; iers.conf.iers_degraded_accuracy='warn'
from astropy.coordinates import SkyCoord,EarthLocation,AltAz,get_body
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
L=location(); t=Time('2026-12-13T03:50')+np.array([0,40,80,130])*u.min
def q(src,c,r,out,*extra):
    a=['curl','-s','-m','60','-G','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv','--data-urlencode','-source='+src,'--data-urlencode','-c=%.5f %+.5f'%(c.ra.deg,c.dec.deg),'--data-urlencode','-c.rd=%g'%r,'--data-urlencode','-out='+out,'--data-urlencode','-out.max=3000']
    for e in extra: a+=['--data-urlencode',e]
    return [l.split('\t') for l in subprocess.run(a,capture_output=True,text=True).stdout.splitlines() if l.strip() and l[0]!='#'][3:]
m=get_body('moon',t[0],L); aa=m.transform_to(AltAz(obstime=t,location=L)); sun=get_body('sun',t[0],L); print('moon alt',aa.alt.deg.round(),'elongation %.0f'%m.separation(sun).deg)
C={'DY Peg':'23 08 51.2 +17 12 56','CY Aqr':'22 37 47.9 +01 32 04','GP And':'00 55 18.1 +23 09 49','3C 454.3':'22 53 57.7 +16 08 54','3C 48':'01 37 41.3 +33 09 35','UM 673':'01 45 16.6 -09 45 17','PG 0117+213':'01 20 17.3 +21 33 46','PKS 0237-233':'02 40 08.2 -23 09 16'}
for n,c in C.items():
    c=SkyCoord(c,unit=('hourangle','deg')); a=c.transform_to(AltAz(obstime=t,location=L)); print('%-13s alt %s az %s moon %.0f deg'%(n,a.alt.deg.round().astype(int),a.az.deg.round().astype(int),c.separation(SkyCoord(m.ra,m.dec)).deg))
    if n in ('DY Peg','CY Aqr','GP And'):
        for r in q('B/vsx/vsx',c,.01,'Name,Type,max,min,Epoch,Period'): print('    VSX',[x.strip() for x in r])
        k=[r for r in q('VII/294/catalog',c,1.4,'Name,RAJ2000,DEJ2000,Type,Rmag,Bmag,z') if r[4].strip() and float(r[4])<17.6 and r[3].strip()[:1] in 'QBA']
        for r in sorted(k,key=lambda r:float(r[4]))[:8]: print('    quasar/active galaxy',[x.strip() for x in r])
