"""NGC 7293 and DY Peg early evening: altitude, azimuth and Moon distance, last night and the next ones."""
import numpy as np,astropy.units as u; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,SkyCoord,get_body
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
L=location(); H=SkyCoord('22h29m38s -20d50m14s'); D=SkyCoord('23h08m51s +17d12m56s')
for d in (13,14,15,16):
    print('evening of December',d-1)
    for h in (2,2.5,3,3.5,4,5,5.5):
        t=Time('2026-12-%d'%d)+h*u.hour; f=AltAz(obstime=t,location=L); x=H.transform_to(f); y=D.transform_to(f); m=get_body('moon',t,L); print('  %05.2f PST Helix alt %2.0f az %3.0f | Moon %2.0f deg away, alt %3.0f | DY Peg alt %2.0f az %3.0f'%(h+16,x.alt.deg,x.az.deg,m.separation(H,origin_mismatch='ignore').deg,m.transform_to(f).alt.deg,y.alt.deg,y.az.deg))
