"""Footprint of each broadband set on the NGC 1999 picture, and its depth relative to the new stack (star flux and sky noise measured on single frames)."""
import warnings; warnings.filterwarnings('ignore')
import sys,json,glob,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack','../ngc1360']
from astropy.io import fits; from astropy.wcs import WCS
f20=[f for f in sorted(glob.glob('/Volumes/Jiamu12/asiair_data/Jan_17_2026/IC434/Light_IC434_300.0s*')) if '20251219' in f or '20251220' in f]
for f in f20[::6]: h=fits.getheader(f); print('December file',f[-24:-4],'mount %.2f %.2f'%(h['RA'],h['DEC']),'solved',h.get('CRVAL1'),h.get('CRVAL2'))
w0=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); yy,xx=np.mgrid[0:4176:24,0:6248:24]; ra,de=w0.all_pix2world(xx,yy,0)
from stack_neptune import debayer,detect
def rate(f):
    d=fits.getdata(f).astype('f4'); h=fits.getheader(f); s=[float(np.median(d[i::2,j::2]))-500 for i,j in ((0,0),(0,1),(1,1))]; g=d[1::2,0::2][600:1400,800:2400]; n=1.4826*np.median(abs(np.diff(g,axis=1)))/2**.5; return s,n,h
G={}
for k,v in json.load(open('overlap_files.json')):
    if k[5] and float(k[2])<=30: G.setdefault((k[0],k[1],k[2],k[3]),[]).extend(v)
for k,v in G.items():
    if len(v)<40: continue
    v=sorted(v); cov=np.zeros(xx.shape); P=v[::max(1,len(v)//12)]
    for f in P:
        w=WCS(fits.getheader(f),naxis=2); x,y=w.all_world2pix(ra,de,0,quiet=True); cov+=(x>15)&(x<6233)&(y>15)&(y<4161)
    cov/=len(P); s,n,h=rate(v[len(v)//2]); w=WCS(h,naxis=2); x,y=w.all_world2pix(84.106,-6.716,0,quiet=True); c=w.all_pix2world(3124,2088,0); print(len(v),*k,'| centre %.2f %.2f'%tuple(map(float,c)),'| covers %.0f%% of picture, rows down to %d at left/%d middle/%d right'%(100*(cov>.5).mean(),*[24*int((cov[:,j]>.5).nonzero()[0].max()) if (cov[:,j]>.5).any() else -1 for j in (20,125,240)]),'| NGC 1999 at pixel %.0f %.0f of 6248 x 4176'%(x,y),'| sky RGB',np.round(s),'noise %.1f'%n)
    ny=fits.getdata(v[len(v)//2]).astype('f4')-500; st=detect((debayer(ny)[1]-np.median(ny[0::2,1::2])),400); r,d=w.all_pix2world(st[:,0],st[:,1],0); np.save('rcastro/stars_%s_%s.npy'%(k[1],k[2].strip('.')),np.c_[r,d,st[:,2]])
