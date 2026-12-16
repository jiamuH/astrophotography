"""Frames on Jiamu10 near Orion: settings, footprint on the NGC 1999 picture, star flux and noise. Frames without any position are counted."""
import warnings; warnings.filterwarnings('ignore')
import os,re,sys,glob,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack']
from astropy.io import fits; from astropy.wcs import WCS; from stack_neptune import debayer,detect
R='/Volumes/Jiamu10/ASI2600MC/'; n=no=0; near={}
for d,s,f in os.walk(R):
    if re.search(r'Flat|Dark|Bias|/c(/|$)|debayer',d): s[:]=[]; continue
    for q in f:
        if q.startswith('._') or not q.lower().endswith(('.fit','.fits')): continue
        n+=1
        try: h=fits.getheader(os.path.join(d,q)); ra,de=float(h.get('CRVAL1',h.get('RA'))),float(h.get('CRVAL2',h.get('DEC')))
        except Exception: no+=1; continue
        if abs(ra-84.2)<3.8 and abs(de+6.7)<3.2: near.setdefault(d[len(R):],[]).append(os.path.join(d,q))
print(n,'frames read,',no,'without a position; near Orion:',{k:len(v) for k,v in near.items()},flush=True)
w0=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); yy,xx=np.mgrid[0:4176:24,0:6248:24]; ra,de=w0.all_pix2world(xx,yy,0); a=np.load('rcastro/stars_2026-12-12_20.npy')
for k in sorted(set(near)|{'Dec_08_2024/M42_1-1','Dec_08_2024/M42_2-1'}):
    v=sorted(x for x in glob.glob(R+glob.escape(k)+'/*.fit*') if '/._' not in x); cov=np.zeros(xx.shape); m=0; print('==',k,len(v),'frames',os.path.basename(v[0]),'to',os.path.basename(v[-1]))
    for f in v[::4]:
        h=fits.getheader(f)
        if 'CRVAL1' not in h: print('  not solved',f[-24:],h.get('RA'),h.get('DEC')); continue
        w=WCS(h,naxis=2); x,y=w.all_world2pix(ra,de,0,quiet=True); cov+=(x>15)&(x<h['NAXIS1']-15)&(y>15)&(y<h['NAXIS2']-15); m+=1; g=f
    f=v[len(v)//2]; h=fits.getheader(f); d=fits.getdata(f).astype('f4'); print('  ',h['DATE-OBS'][:16],h['EXPTIME'],'s gain',h['GAIN'],'T',h.get('CCD-TEMP'),'filter',h.get('FILTER'),'size',d.shape,'sky RGB',[int(np.median(d[i::2,j::2])) for i,j in ((0,0),(0,1),(1,1))])
    if m:
        h=fits.getheader(g); w=WCS(h,naxis=2); c=w.all_pix2world(h['NAXIS1']/2,h['NAXIS2']/2,0); x,y=w.all_world2pix(84.106,-6.716,0,quiet=True); print('   centre %.2f %.2f'%tuple(map(float,c)),'covers %.0f%% of picture'%(100*(cov/m>.5).mean()),'NGC 1999 at pixel %.0f %.0f'%(x,y))
        d=fits.getdata(g).astype('f4')-500; G=d[1::2,0::2]; q=G[600:1400,800:2400]; noise=1.4826*np.median(abs(np.diff(q,axis=1)))/2**.5; st=detect(debayer(d)[1]-np.median(G),400); r,e=w.all_pix2world(st[:,0],st[:,1],0); D=np.hypot((r[:,None]-a[None,:,0])*.994,e[:,None]-a[None,:,1])*3600; j=D.argmin(1); ok=D.min(1)<15; F=np.median(st[ok,2]/a[j[ok],2]); print('   %d shared stars, flux per frame %.1f x, noise %.1f, depth of the set %.2f (new stack = 1)'%(ok.sum(),F,noise,len(v)*(F/noise)**2/(446/6.3**2)))
