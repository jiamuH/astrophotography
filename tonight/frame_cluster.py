"""Best pointing and camera angle to fit the most galaxies of a cluster or group into one frame.
  python3 tonight/frame_cluster.py --name perseus --centre "03 19 48.1 +41 30 42"
Galaxies from HyperLEDA (VizieR VII/237, Harvard mirror), cached in tonight/<name>_pgc.tsv. A galaxy counts if its D25 diameter is at least
--min-size arcmin. The frame is the ASI2600MC Duo at 374 mm: 3.60 x 2.40 deg; --margin keeps galaxies this far inside the edge."""
import os,argparse,subprocess,numpy as np
from astropy.coordinates import SkyCoord; import astropy.units as u
ap=argparse.ArgumentParser(); ap.add_argument('--name',required=True); ap.add_argument('--centre',required=True); ap.add_argument('--radius',type=float,default=3.)
ap.add_argument('--min-size',type=float,default=.5); ap.add_argument('--margin',type=float,default=.1); ap.add_argument('--width',type=float,default=3.60); ap.add_argument('--height',type=float,default=2.40); ap.add_argument('--search',type=float,default=1.,help='how far (deg) the centre may move')
o=ap.parse_args(); c0=SkyCoord(o.centre,unit=('hourangle','deg')); here=os.path.dirname(os.path.abspath(__file__)); fn=os.path.join(here,o.name+'_pgc.tsv')
if not os.path.exists(fn):
    q=['curl','-s','-m','90','-G','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv','--data-urlencode','-source=VII/237','--data-urlencode','-c=%.5f %+.5f'%(c0.ra.deg,c0.dec.deg),
       '--data-urlencode','-c.rd=%g'%o.radius,'--data-urlencode','-out=PGC,_RAJ2000,_DEJ2000,logD25,ANames','--data-urlencode','-out.max=20000']
    t=subprocess.run(q,capture_output=True,text=True).stdout; assert 'PGC' in t,'no answer from VizieR'; open(fn,'w').write(t)
R=[l.split('\t') for l in open(fn) if l.strip() and l[0]!='#'][3:]
R=[r for r in R if len(r)>=4 and r[3].strip()]; ra=np.array([float(r[1]) for r in R]); de=np.array([float(r[2]) for r in R]); D=10**np.array([float(r[3]) for r in R])/10   # arcmin
names=[(r[4].split()[0] if len(r)>4 and r[4].strip() else 'PGC '+r[0].strip()) for r in R]; k=D>=o.min_size; ra,de,D=ra[k],de[k],D[k]; names=[n for n,kk in zip(names,k) if kk]
print('%d galaxies at least %.1f arcmin across within %.1f deg'%(len(D),o.min_size,o.radius))
def inside(rc,dc,pa):
    x=(ra-rc)*np.cos(np.radians(dc)); y=de-dc; p=np.radians(pa)          # pa: long side of the frame, degrees east of north
    u_=x*np.sin(p)+y*np.cos(p); v=x*np.cos(p)-y*np.sin(p)
    return (abs(u_)<o.width/2-o.margin)&(abs(v)<o.height/2-o.margin)
best=(0,)
for dx in np.arange(-o.search,o.search+.01,.05):
    for dy in np.arange(-o.search,o.search+.01,.05):
        rc=c0.ra.deg+dx/np.cos(c0.dec.radian); dc=c0.dec.deg+dy
        for pa in range(0,180,5):
            m=inside(rc,dc,pa); s=(m*np.sqrt(D)).sum()          # weight bigger (brighter) galaxies more
            if s>best[0]: best=(s,rc,dc,pa,m.sum())
s,rc,dc,pa,n=best; c=SkyCoord(rc*u.deg,dc*u.deg)
print('best centre RA %s Dec %s (%.2f deg from the given centre); long side of the frame at %d deg east of north; %d galaxies inside'%(c.ra.to_string(u.hour,sep=' ',precision=0),c.dec.to_string(sep=' ',precision=0,alwayssign=True),c.separation(c0).deg,pa,n))
m=inside(rc,dc,pa); big=np.argsort(-D*m)[:12]; print('largest inside: '+', '.join('%s %.1f\''%(names[i],D[i]) for i in big if m[i]))
for p_ in (0,45,90,135): print('  same centre, long side at %3d deg: %d galaxies'%(p_,inside(rc,dc,p_).sum()))
