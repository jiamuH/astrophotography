"""Stack a 15 arcmin region around the quasar J2308+1745 from all IC 1472 frames and measure it -> plots/quasar_stack.png
Usage: python3 quasar.py [--redo]"""
import os,sys,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../v1162ori_lightcurve'); import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord; import astropy.units as u; from scipy.ndimage import map_coordinates
Q=SkyCoord('23 08 45.67 +17 45 50.2',unit=('hourangle','deg')); N=110; FLAT='../calibration/masterflat_rgb_dec12_26.fits'
z=np.load('photometry.npz'); files=z['files']; cat=z['cat']; pos=z['pos']
if '--redo' in sys.argv or not os.path.exists('quasar_cube.npz'):
    flat=fits.getdata(FLAT).astype('f4'); cube=np.zeros((len(files),3,2*N+1,2*N+1),'f4'); gy,gx=np.mgrid[-N:N+1,-N:N+1]*4.0/3600   # output pixels: 4 arcsec, north up, east left
    sky=SkyCoord(Q.ra+(-gx/np.cos(Q.dec.rad))*u.deg,Q.dec+gy*u.deg)
    for n,f in enumerate(files):
        with fits.open(f,memmap=True,do_not_scale_image_data=True) as h:
            w=WCS(h[0].header); X,Y=w.world_to_pixel(sky); sx,sy=w.all_world2pix(cat[:,0],cat[:,1],0,quiet=True); g=np.hypot(sx-X[N,N],sy-Y[N,N])<900; off=np.nanmedian(pos[n][g]-np.column_stack([(sx-.5)/2,(sy-.5)/2])[g],0)
            x0,x1,y0,y1=int(X.min())//2*2-8,int(X.max())+8,int(Y.min())//2*2-8,int(Y.max())+8; assert x0>=0 and y0>=0; s=(slice(y0,y0+(y1-y0)//2*2),slice(x0,x0+(x1-x0)//2*2))
            d=(np.array(h[0].data[s]).astype('f4')+32768-500)/flat[s]
        cells=(d[::2,::2],(d[::2,1::2]+d[1::2,::2])/2,d[1::2,1::2]); cx,cy=(X-.5)/2+off[0]-x0/2,(Y-.5)/2+off[1]-y0/2
        for q in range(3): t=map_coordinates(cells[q],[cy,cx],order=1); cube[n,q]=t-np.median(t)
    np.savez('quasar_cube.npz',cube=cube)
cube=np.load('quasar_cube.npz')['cube']
def combine(c):
    m=np.median(c,0); s=1.4826*np.median(abs(c-m),0); return np.nanmean(np.where(abs(c-m)<3.5*s,c,np.nan),0)
G=[]
for l in open('quasar_gaia.tsv'):
    p=[v.strip() for v in l.split('\t')]
    if p[0].isdigit() and len(p)>6 and p[3] and p[4] and p[5]: G.append([float(p[1]),float(p[2]),float(p[3]),float(p[4]),float(p[5]),float(p[6] or 0)])
G=np.array(G); x=-(G[:,0]-Q.ra.deg)*np.cos(Q.dec.rad)*900+N; y=(G[:,1]-Q.dec.deg)*900+N; k=np.hypot(x-N,y-N).argmin(); print('quasar in Gaia: G %.2f BP-RP %.2f, quasar probability %.2f, offset %.1f arcsec'%(G[k,2],G[k,3]-G[k,4],G[k,5],4*np.hypot(x[k]-N,y[k]-N)))
sep=np.hypot(x[:,None]-x,y[:,None]-y)*4; np.fill_diagonal(sep,999); near=[(round(sep[k,j]),round(G[j,2],1)) for j in np.argsort(sep[k])[:4]]; print('nearest Gaia stars (arcsec, G)',near)
yy,xx=np.mgrid[:2*N+1,:2*N+1]
def phot(im,a,b,r=2.5):
    d=np.hypot(xx-a,yy-b); ann=im[(d>7)&(d<13)]; s=np.median(ann); return ((im-s)*np.clip(r+.5-d,0,1)).sum(),1.4826*np.median(abs(ann-s))
inside=(x>15)&(x<2*N-15)&(y>15)&(y<2*N-15); comp=np.where(inside&(G[:,2]<15.5)&(G[:,2]>11.5)&(sep.min(1)>25))[0]; comp=comp[comp!=k]
rng=np.random.default_rng(2); spots=[s for s in rng.uniform(15,2*N-15,(3000,2)) if np.hypot(x-s[0],y-s[1]).min()>7][:150]; print('empty sky spots',len(spots),'comparison stars',len(comp))
def measure(c,show=''):
    im=np.stack([combine(c[:,q]) for q in range(3)]); out=[]
    for q,name in enumerate(('red','green','blue')):
        fl=np.array([phot(im[q],x[i],y[i])[0] for i in comp]); ref=(G[comp,4],G[comp,2],G[comp,3])[q]; colr=G[comp,3]-G[comp,4]; v=ref+2.5*np.log10(fl.clip(1)); g=np.ones(len(v),bool)
        for _ in range(5): co=np.polyfit(colr[g],v[g],1); r=v-np.polyval(co,colr); g=abs(r)<3*max(.02,1.4826*np.median(abs(r[g])))
        f=phot(im[q],x[k],y[k])[0]; e=1.4826*np.median(abs((s:=np.array([phot(im[q],*p)[0] for p in spots]))-np.median(s))); f-=np.median(s)
        m=np.polyval(co,G[k,3]-G[k,4])-2.5*np.log10(max(f,1)); out.append((m,1.0857*e/f,f/e))
        if show: print('%-5s signal to noise %.1f, magnitude %.2f +/- %.2f on the Gaia %s scale (Gaia %.2f), comparison scatter %.3f'%(name,f/e,m,1.0857*e/f,('RP','G','BP')[q],(G[k,4],G[k,2],G[k,3])[q],r[g].std()))
    return im,out
im,_=measure(cube,'all')
for a in range(0,160,40): o=measure(cube[a:a+40])[1]; print('frames %d-%d:'%(a+1,a+40),', '.join('%s %.2f +/- %.2f'%(n,*v[:2]) for n,v in zip(('red','green','blue'),o)))
plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
rgb=[]
for q in range(3): s=1.4826*np.median(abs(im[q]-np.median(im[q]))); rgb.append(np.clip((np.arcsinh((im[q]-np.median(im[q]))/s/3)+.6)/4.2,0,1))
f=plt.figure(figsize=(10,10)); a=f.add_axes([0,0,1,1]); a.imshow(np.dstack(rgb),origin='lower',interpolation='bicubic'); a.axis('off'); c='#ff8fa3'
for s in (-1,1): a.plot([N+s*4,N+s*12],[N,N],color=c,lw=2)
a.text(N+14,N,r'$\rm Quasar~J2308{+}1745$',color=c,va='center'); a.plot([15,15+30],[12,12],'w',lw=3); a.text(30,15,r'$\rm 2~arcmin$',color='w',ha='center',va='bottom'); f.savefig('plots/quasar_stack.png',dpi=200)
