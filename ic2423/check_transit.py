"""Altitude and azimuth of the targets over the night of 13/14 December 2026, by astropy and by a hand formula for sidereal time."""
import numpy as np,astropy.units as u; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,SkyCoord
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
L=location()
for n,c in (('IC 2423',(134.08,20.12)),('NGC 1999',(84.1,-6.72))):
    for h in (8,9,10,11,11.25,11.5,12,12.5,13,13.5):
        t=Time('2026-12-14')+h*u.hour; a=SkyCoord(*c,unit='deg').transform_to(AltAz(obstime=t,location=L)); s=(280.46062+360.98564737*(t.jd-2451545)+LON)%360; H=(s-c[0]+180)%360-180
        alt=np.degrees(np.arcsin(np.sin(np.radians(LAT))*np.sin(np.radians(c[1]))+np.cos(np.radians(LAT))*np.cos(np.radians(c[1]))*np.cos(np.radians(H))))
        print('%-9s %05.2f PST  astropy alt %.0f az %.0f | by hand alt %.0f, hour angle %+.2f h'%(n,h-8,a.alt.deg,a.az.deg,alt,H/15))
