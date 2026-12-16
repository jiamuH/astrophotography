"""What the next nights add: rotation phase of TYC 5333-24-1, eclipses of the binary, Moon and altitudes."""
import numpy as np,astropy.units as u; from astropy.utils import iers; iers.conf.auto_download=False; iers.conf.auto_max_age=None
from astropy.time import Time; from astropy.coordinates import EarthLocation,AltAz,SkyCoord,get_body,get_sun
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); from pipeline.site import LAT,LON,location   # observing site, kept out of git
L=location(); F=[np.load('all_night%d.npz'%n) for n in (1,2)]; b0=float(F[0]['bjd0']); pst=lambda j:Time(j-8/24,format='jd').iso[5:16]
for f in F: print('observed (PST)',pst(float(f['bjd0'])),'to',pst(float(f['bjd0'])+f['t'][-1]/24))
now=Time.now(); print('now (PST)',pst(now.jd))
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from check_tyc5333_period import T,Y
P=.597; B=np.column_stack([np.ones(len(T)),np.sin(2*np.pi*T/24/P),np.cos(2*np.pi*T/24/P)]); c=np.linalg.lstsq(B,Y,rcond=None)[0]; p0=np.arctan2(-c[1],-c[2])/2/np.pi; ph=lambda j:((j-b0)/P-p0)%1
ngc=SkyCoord(84.1,-6.7,unit='deg'); T0={'NGC 1999':ngc,'DY Peg':SkyCoord('23h08m51s +17d12m56s'),'M45':SkyCoord('3h47m +24d07m'),'Geminid radiant':SkyCoord('7h28m +32d')}
d0=np.floor(now.jd-8/24-.5)+.5+8/24     # local midnight that began today
for k in range(4):
    j=d0+k+np.arange(17,31,.5)/24; t=Time(j,format='jd'); f=AltAz(obstime=t,location=L); s=get_sun(t).transform_to(f).alt.deg; m=get_body('moon',t,L); ma=m.transform_to(f).alt.deg; il=(1-np.cos(m.separation(get_sun(t)).rad))/2
    print('\nevening of',pst(d0+k+.7)[:5],'Moon lit %.0f%%, distance from NGC 1999 %.0f deg'%(100*il[10],m[10].separation(ngc).deg)); A={n:c_.transform_to(f).alt.deg for n,c_ in T0.items()}
    for i in range(0,len(j),2): print(pst(j[i])[6:],'Sun %4.0f Moon %4.0f |'%(s[i],ma[i]),' '.join('%s %.0f'%(n,a[i]) for n,a in A.items()),'| TYC phase %.2f | binary hours from mid-eclipse %+.1f'%(ph(j[i]),((j[i]-b0)*24-.76+.5174553*12)%(.5174553*24)-.5174553*12))
