"""Are the faint light/dark patches real dust? Compare the plain stack (stars masked) with far-infrared maps of the same field."""
import warnings; warnings.filterwarnings('ignore')
import os,subprocess,numpy as np; from urllib.parse import urlencode; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter,map_coordinates,maximum_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=lambda n:fits.getdata('rcastro/%s.fits'%n).astype('f4')*120000-200
raw=R('0_linear'); less=R('3_starless'); den=R('2_denoised'); wb=np.load('rcastro/white.npy'); star=maximum_filter((den-less).mean(0)>.6,9)
n=16; H,W=raw.shape[1]//n,raw.shape[2]//n
def bl(a): b=a[:H*n,:W*n].reshape(H,n,W,n).transpose(0,2,1,3).reshape(H,W,-1); return np.nanmedian(b,2)
P=np.stack([bl(np.where(star,np.nan,c)) for c in raw]); Q=np.stack([bl(c) for c in less])
w=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); y,x=np.mgrid[:H,:W]; ra,dec=w.all_pix2world(x*n+n/2+40+5,y*n+n/2+40,0)
M={}
for k,h in {'AKARI 140 micron':'CDS/P/AKARI/FIS/WideL','AKARI 90 micron':'CDS/P/AKARI/FIS/WideS','Planck 350 micron':'CDS/P/PLANCK/R3/HFI/freq857'}.items():
    f='dust_%s.fits'%k.split()[0].lower()+k.split()[1]
    if not os.path.exists(f): subprocess.run(['curl','-s','-m','25','-o',f,'https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urlencode(dict(hips=h,width=600,height=450,fov=4.5,projection='TAN',coordsys='icrs',ra=84.1,dec=-6.8,format='fits'))])
    try: d=fits.open(f)[0]; i=WCS(d.header,naxis=2).all_world2pix(ra,dec,0); M[k]=map_coordinates(np.nan_to_num(np.squeeze(d.data).astype(float)),[i[1],i[0]],order=1); print(k,'ok',np.percentile(M[k],[5,50,95]).round(1))
    except Exception as e: print(k,'not available:',str(e)[:80]); os.path.exists(f) and os.remove(f)
pm=2.07*n/60   # arcmin per block
def band(a,lo,hi): b=np.where(np.isfinite(a),a,np.nanmedian(a)); return gaussian_filter(b,lo/pm/2.355)-gaussian_filter(b,hi/pm/2.355)
G=P.mean(0); ok=(y>60)&(y<H-8)&(x>8)&(x<W-8); regs={'left half':ok&(x<W*.45),'centre':ok&(x>=W*.4)&(x<W*.65),'right part':ok&(x>=W*.65)}
for k,m in M.items():
    for lo,hi in ((5,20),(10,45)):
        a,b=band(G,lo,hi),band(np.log(np.clip(m,np.percentile(m,1),None)),lo,hi)
        s=[]
        for r,c in regs.items():
            o=np.corrcoef(a[c],b[c])[0,1]; null=[np.corrcoef(a[c],np.roll(b[:,::-1] if f else b,(dy,dx),(0,1))[c])[0,1] for f in (0,1) for dy in range(30,H-30,30) for dx in range(40,W-40,40)]; s.append('%s %.2f (chance scatter %.2f)'%(r,o,np.std(null)))
        print('%-18s patches %d-%d arcmin: %s'%(k,lo,hi,'; '.join(s)))
for r,c in regs.items(): print(r,'patch brightness rms %.3f counts on a sky of 23'%band(G,5,20)[c].std())
f,ax=plt.subplots(1,1+len(M),figsize=(9*(1+len(M)),6))
for a,(k,m) in zip(np.atleast_1d(ax),[('your plain stack (stars masked)',G)]+[(k,np.log(np.clip(v,np.percentile(v,1),None))) for k,v in M.items()]):
    v=band(m,3,60); a.imshow(v,cmap='gray',vmin=np.percentile(v[60:],2),vmax=np.percentile(v[60:],98)); a.set_title(k,fontsize=20); a.axis('off')
plt.tight_layout(); plt.savefig('plots/check_dust.png',dpi=70)
