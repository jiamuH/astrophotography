import glob,numpy as np,astropy.units as u; from astropy.io import fits; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,SkyCoord,get_sun
f=sorted(x for x in glob.glob('/Volumes/Jiamu12/asiair_data/Dec_1[23]_2026/**/Light_*2423*.fit',recursive=True)); print(len(f)); hs=[fits.getheader(x) for x in (f[0],f[-1])]
for x,h in zip((f[0],f[-1]),hs): print(x.split('/')[-1],{k:h.get(k) for k in ('EXPTIME','GAIN','SET-TEMP','RA','DEC','OBJECT')})
c=SkyCoord(hs[0]['RA'],hs[0]['DEC'],unit='deg'); T={'IC 2423 frame':c,'OJ 287':SkyCoord('8h54m48.9s +20d06m31s'),'IL Cnc':None}
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
print('OJ 287 from frame centre %.2f deg'%c.separation(T['OJ 287']).deg); L=location()
for h in (11,11.5,12,12.5,13,13.5,14):
    t=Time('2026-12-14')+h*u.hour; a=AltAz(obstime=t,location=L); s=' | '.join('%s alt %.0f az %.0f HA %+.1f'%(n,q.transform_to(a).alt.deg,q.transform_to(a).az.deg,(t.sidereal_time('mean',longitude=L.lon).hour-q.ra.hour+12)%24-12) for n,q in {'IC 2423':c,'NGC 1999':SkyCoord(84.1,-6.7,unit='deg')}.items()); print('%05.2f PST'%(h-8),s,'Sun %.0f'%get_sun(t).transform_to(a).alt.deg)
