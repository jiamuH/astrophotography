"""Candidates for 3:20 a.m. to twilight on 2026 December 13 (PST), Santa Barbara."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from check_targets import *
t=Time('2026-12-13T11:20')+np.array([0,60,120])*u.min
g=Time('2026-12-13T12:30')+np.arange(0,150,2)*u.min; s=get_body('sun',g,L).transform_to(AltAz(obstime=g,location=L)).alt.deg
for lim in (-18,-12): print('sun reaches %d deg at'%lim,(g[np.argmax(s>lim)]-8*u.hour).iso[11:16],'PST')
C={'APM 08279+5255':'08 31 41.7 +52 45 17','OJ 287':'08 54 48.9 +20 06 31','Q0957+561':'10 01 20.8 +55 53 50','3C 273':'12 29 06.7 +02 03 09','AE UMa':'09 36 53.2 +44 04 00','VZ Cnc':'08 40 52.1 +09 49 27','SZ Lyn':'08 09 35.8 +44 28 18','AD Leo':'10 19 36.3 +19 52 12','NGC 2903':'09 32 10.1 +21 30 03','Leo Triplet':'11 19 40 +13 15 00','M95 M96 M105':'10 46 00 +12 05 00'}
for n,c in C.items():
    c=SkyCoord(c,unit=('hourangle','deg')); a=c.transform_to(AltAz(obstime=t,location=L)); print('%-15s alt %s az %s'%(n,a.alt.deg.round().astype(int),a.az.deg.round().astype(int)))
    if n in ('APM 08279+5255','OJ 287','Q0957+561','3C 273'):
        for r in q('I/355/gaiadr3',c,.0015,'Gmag,BPmag,RPmag')[:2]: print('    Gaia G,BP,RP',[x.strip() for x in r])
    if n in ('AE UMa','VZ Cnc','SZ Lyn','AD Leo'):
        for r in q('B/vsx/vsx',c,.003,'Name,Type,max,min,Epoch,Period')[:1]: print('    VSX',[x.strip() for x in r])
    if n in ('APM 08279+5255','OJ 287','AE UMa'):
        short=[r for r in q('B/vsx/vsx',c,1.2,'Name,RAJ2000,DEJ2000,Type,max,min,Period') if r[4].strip() and float(r[4])<13.5 and r[6].strip() and float(r[6])<.4]
        for r in sorted(short,key=lambda r:float(r[4]))[:6]: print('    short-period variable nearby',[x.strip() for x in r])
        k=[r for r in q('VII/294/catalog',c,1.2,'Name,RAJ2000,DEJ2000,Type,Rmag,Bmag,z') if r[4].strip() and float(r[4])<17.3 and r[3].strip()[:1]=='Q' and r[6].strip() and float(r[6])>.3]
        for r in sorted(k,key=lambda r:float(r[4]))[:6]: print('    quasar nearby',[x.strip() for x in r])
