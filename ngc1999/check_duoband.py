"""Compare duo-band hydrogen-alpha with SHASSA and with the red of the new stack."""
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter,map_coordinates,maximum_filter,median_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
u=fits.getdata('rcastro/duoband.fits').astype('f4'); R=lambda n:fits.getdata('rcastro/%s.fits'%n).astype('f4')*120000-200; star=maximum_filter((R('2_denoised')-R('3_starless')).mean(0)>.4,13)
n=16; H,W=u.shape[1]//n,u.shape[2]//n; b=np.stack([np.nanmedian(np.where(star,np.nan,c)[:H*n,:W*n].reshape(H,n,W,n).transpose(0,2,1,3).reshape(H,W,-1),2) for c in u]); good=np.isfinite(b).all(0); cov=np.isfinite(u[0][:H*n:n,:W*n:n])
w=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); y,x=np.mgrid[:H,:W]; ra,dec=w.all_pix2world(x*n+n/2+40,y*n+n/2+40,0); d=fits.open('rcastro/map_SHASSA.fits')[0]; i=WCS(d.header,naxis=2).all_world2pix(ra,dec,0); m=map_coordinates(np.nan_to_num(np.squeeze(d.data).astype(float)),[i[1],i[0]],order=1)/10; np.save('rcastro/shassa_blocks.npy',m)
from scipy.ndimage import distance_transform_edt
def fill(a,g): k=distance_transform_edt(~g,return_distances=False,return_indices=True); return a[tuple(k)]
b=np.stack([median_filter(fill(c,good),5) for c in b]); pm=2.07*n/60; nb=np.load('rcastro/blocks.npy'); red=median_filter(nb[0]-nb[1],9)
print('levels RGB 5/50/95%',[np.percentile(c[cov],[5,50,95]).round(1) for c in b])
for nm,k in {'all below Orion':cov&(y*n>900),'far below Orion':cov&(y*n>1500)}.items():
    P=np.stack([np.ones(k.sum()),x[k]/W,y[k]/H,m[k]],1)
    for lab,c in (('duo red',b[0]),('duo green',b[1]),('duo blue',b[2])):
        q=np.linalg.lstsq(P,c[k],rcond=None)[0]; r=c[k]-P[:,:3]@q[:3]; mm=m[k]-P[:,:3]@np.linalg.lstsq(P[:,:3],m[k],rcond=None)[0]; cc=c[k]-P[:,:3]@np.linalg.lstsq(P[:,:3],c[k],rcond=None)[0]
        print('%-16s %-10s plane + slope %.4f counts/Rayleigh, correlation with survey %.2f, left-right tilt %.1f up-down %.1f'%(nm,lab,q[3],np.corrcoef(mm,cc)[0,1],q[1],q[2]))
    r=red[:H,:W][k]; r=r-P[:,:3]@np.linalg.lstsq(P[:,:3],r,rcond=None)[0]; print('   red excess of the new broadband stack vs survey %.2f'%np.corrcoef(mm,r)[0,1])
np.savez('rcastro/duo_blocks.npz',b=b,cov=cov)
f,ax=plt.subplots(1,3,figsize=(27,6))
for a,(t,v) in zip(ax,[('duo-band red channel',np.where(cov,b[0],np.nan)),('SHASSA survey',np.where(cov,m,np.nan)),('duo-band green channel',np.where(cov,b[1],np.nan))]): s=v[(y*n>700)&cov]; a.imshow(v,cmap='gray',vmin=np.percentile(s,1),vmax=np.percentile(s,97)); a.set_title(t,fontsize=20); a.axis('off')
plt.tight_layout(); plt.savefig('plots/check_duoband.png',dpi=70)
