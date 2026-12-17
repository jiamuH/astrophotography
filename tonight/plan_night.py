"""Plan a night: Sun and Moon, and when each target is west of the meridian and high enough, with its distance from the Moon.
  python3 tonight/plan_night.py --date 2026-12-16                    evening of that local date (PST), the default target list
  python3 tonight/plan_night.py --date 2026-12-16 --targets "NGC 1360" "NGC 7293" --step 30
Usable = past the meridian, above --min-alt and inside the clear azimuth range --az (east and north are blocked). Times are PST (UTC-8)."""
import warnings; warnings.filterwarnings('ignore')
import argparse,numpy as np,astropy.units as u
from astropy.time import Time; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None; iers.conf.iers_degraded_accuracy='warn'
from astropy.coordinates import SkyCoord,AltAz,get_body
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import location   # observing site, kept out of git
T={'NGC 1999':'05 36 25.3 -06 42 57','NGC 1360':'03 33 14.6 -25 52 18','NGC 7293 (Helix)':'22 29 38.5 -20 50 14','NGC 1514':'04 09 16.9 +30 46 33',
   'NGC 1499 (California)':'04 03 18 +36 25 18','IC 405 (Flaming Star)':'05 16 05 +34 27 50','M1 (Crab)':'05 34 31.9 +22 00 52','NGC 7635 (Bubble)':'23 20 48 +61 12 06',
   'NGC 281 (Pacman)':'00 52 59 +56 37 19','IC 1805 (Heart)':'02 33 22 +61 26 36','Sh2-240 (Simeis 147)':'05 39 06 +27 59 00','IC 443 (Jellyfish)':'06 17 13 +22 31 05',
   'NGC 247':'00 47 08.5 -20 45 37','NGC 253':'00 47 33.1 -25 17 18','NGC 1097':'02 46 19.1 -30 16 30','NGC 1365':'03 33 36.4 -36 08 25','Fornax A (NGC 1316)':'03 22 41.7 -37 12 30',
   'Veil (NGC 6992)':'20 56 24 +31 43 00','Veil (NGC 6960)':'20 45 38 +30 42 30','NGC 7000 (North America)':'20 59 17 +44 31 44','DY Peg (IC 1472 field)':'23 08 51.2 +17 12 56','M33':'01 33 50.9 +30 39 37',
   'M45 (Pleiades)':'03 47 24 +24 07 00','NGC 1333':'03 29 11 +31 25 00','NGC 891':'02 22 33.4 +42 20 57','NGC 1023':'02 40 24.0 +39 03 48','M77':'02 42 40.7 -00 00 48',
   'NGC 925':'02 27 16.9 +33 34 45','M74':'01 36 41.7 +15 47 01','NGC 7331':'22 37 04.1 +34 24 56','M76':'01 42 19.9 +51 34 31','IC 342':'03 46 48.5 +68 05 46'}
ap=argparse.ArgumentParser(); ap.add_argument('--date',required=True,help='local date of the evening, YYYY-MM-DD'); ap.add_argument('--targets',nargs='*',default=list(T))
ap.add_argument('--start',default='17:30'); ap.add_argument('--end',default='06:30'); ap.add_argument('--step',type=int,default=15,help='minutes'); ap.add_argument('--min-alt',type=float,default=25.)
ap.add_argument('--az',type=float,nargs=2,default=[120.,330.],help='clear azimuth range in degrees (north 0, east 90); ignored above 75 deg altitude')
o=ap.parse_args(); L=location()
t0=Time(o.date+'T'+o.start)+8*u.hour; t1=Time(o.date+'T'+o.end)+8*u.hour+(1*u.day if o.end<o.start else 0*u.day)
t=t0+np.arange(0,(t1-t0).to(u.min).value+1,o.step)*u.min; F=AltAz(obstime=t,location=L); pst=lambda x:(x-8*u.hour).iso[11:16]
sun=get_body('sun',t,L).transform_to(F).alt.deg; moon=get_body('moon',t,L); ma=moon.transform_to(F).alt.deg
dark=np.where(sun<-18)[0]; print('astronomical dark %s to %s'%(pst(t[dark[0]]),pst(t[dark[-1]])))
i=len(t)//2; el=get_body('moon',t[i],L).separation(get_body('sun',t[i],L)).deg; print('Moon: %.0f%% lit, %.0f deg from the Sun'%(50*(1-np.cos(np.radians(el))),el))
up=np.where(ma>0)[0]
if len(up): print('Moon above the horizon %s to %s (highest %.0f deg at %s)'%(pst(t[up[0]]),pst(t[up[-1]]),ma.max(),pst(t[ma.argmax()])))
lst=t.sidereal_time('mean',longitude=L.lon).hour
for n in o.targets:
    c=SkyCoord(T.get(n,n),unit=('hourangle','deg')); a=c.transform_to(F); ha=(lst-c.ra.hour+12)%24-12
    ok=(ha>=0)&(a.alt.deg>o.min_alt)&(sun<-18)&(((a.az.deg>=o.az[0])&(a.az.deg<=o.az[1]))|(a.alt.deg>75)); sep=c.separation(SkyCoord(moon.ra,moon.dec)).deg
    tr=t[np.argmin(abs(ha))] if abs(ha).min()<o.step/60 else None
    if ok.any(): k=np.where(ok)[0]; print('%-24s meridian %s; usable %s to %s (%.1f h), altitude %.0f->%.0f deg, Moon %.0f-%.0f deg away (Moon up during %.0f%% of it)'%(n,pst(tr) if tr is not None else ' --- ',pst(t[k[0]]),pst(t[k[-1]]),len(k)*o.step/60,a.alt.deg[k[0]],a.alt.deg[k[-1]],sep[k].min(),sep[k].max(),100*(ma[k]>0).mean()))
    else: print('%-24s meridian %s; not usable'%(n,pst(tr) if tr is not None else ' --- '))
