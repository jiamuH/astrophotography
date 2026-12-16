"""Altitude and azimuth of candidate supernova-search galaxies over the rest of tonight (night of 14-15 December 2026, PST), Santa Barbara."""
import astropy.units as u; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,SkyCoord
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
L=location(); T={'NGC 1084':(41.4996,-7.5786),'M77':(40.6696,-0.0133),'Perseus cluster (NGC 1275)':(49.9507,41.5117),'M74':(24.174,15.784),'M33':(23.462,30.660),'NGC 1300':(49.921,-19.411),'NGC 2903':(143.042,21.501),'Leo Triplet (M66)':(170.0625,12.9915),'NGC 1023':(40.100,39.063),'NGC 3184':(154.570,41.424),'M61':(185.479,4.474),'Virgo core (M84)':(186.265,12.887),'NGC 772':(29.832,19.008),'NGC 7331':(339.267,34.416),'NGC 925':(36.820,33.579),'NGC 253':(11.888,-25.288),'NGC 1232+1300 (one frame)':(48.68,-20.0),'NGC 1365':(53.402,-36.141),'Fornax (NGC 1316)':(50.674,-37.208),'NGC 1084':(41.4996,-7.5786)}
import sys; late='--late' in sys.argv
if late: T={'NGC 2683':(133.172,33.422),'NGC 2903':(143.042,21.501),'NGC 2775':(137.584,7.038),'NGC 2841':(140.511,50.976),'NGC 3115':(151.308,-7.719),'NGC 3184':(154.570,41.424),'NGC 3190 group':(154.52,21.83),'NGC 3344':(160.880,24.922),'M95+M96+M105 (one frame)':(161.4,12.2),'Leo Triplet (M66)':(170.0625,12.9915),'NGC 3521':(166.452,-0.036),'IC 2423 field':(133.85,20.10)}
hs=[27,27.5,28,28.5,29,29.5] if late else [18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24]; print('PST  '+'  '.join('%6.1f'%(h%24) for h in hs))
for n,c in T.items():
    s=SkyCoord(*c,unit='deg'); print('%-25s'%n,'  '.join('%2.0f/%3.0f'%(lambda a:(a.alt.deg,a.az.deg))(s.transform_to(AltAz(obstime=Time('2026-12-15 08:00')+(h-24)*u.hour,location=L))) for h in hs))
