"""Altitude and side of the meridian tonight between 21:30 and 00:10 for candidate targets (negative hour angle = still east)."""
import numpy as np,astropy.units as u; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,SkyCoord
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
L=location(); t=Time(['2026-12-14T05:30','2026-12-14T06:00','2026-12-14T07:00','2026-12-14T08:10']); f=AltAz(obstime=t,location=L); lst=t.sidereal_time('mean',longitude=L.lon).hour
for n,c in {'M33':'1h33m51s +30d39m','M31':'0h42m44s +41d16m','NGC 1333':'3h29m +31d22m','IC 348':'3h44.5m +32d10m','California NGC 1499':'4h01m +36d25m','IC 342':'3h46.8m +68d06m','NGC 1360':'3h33m15s -25d52m','Heart IC 1805':'2h33m +61d27m','Soul IC 1848':'2h55m +60d25m','Double Cluster':'2h20.5m +57d08m'}.items():
    s=SkyCoord(c); ha=(lst-s.ra.hour+12)%24-12; print('%-20s'%n,' | '.join('%s alt %2.0f HA %+.1f h'%(x,a,h) for x,a,h in zip(('21:30','22:00','23:00','00:10'),s.transform_to(f).alt.deg,ha)))
