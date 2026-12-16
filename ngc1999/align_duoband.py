"""Duo-band panel M42_3-1 (Feb 2025) -> pixel grid of the NGC 1999 picture: rcastro/duoband.fits (R = hydrogen-alpha, G and B = mostly oxygen)."""
import os,re,struct,subprocess,numpy as np; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import map_coordinates,gaussian_filter
S='/Volumes/Jiamu11/ASIAIR_data/Mar_02_2025/M42_2-1/integration-3.xisf'; D='rcastro/'
with open(S,'rb') as g: g.seek(8); n=struct.unpack('<I',g.read(4))[0]; g.seek(16); x=g.read(n).decode('utf8','ignore')
m=re.search(r'<Image [^>]*geometry="(\d+):(\d+):3"[^>]*>',x); W,H=int(m[1]),int(m[2]); loc=re.search(r'location="attachment:(\d+):(\d+)"',m[0]); print('planar' if 'pixelStorage' not in m[0] else m[0][:300]); im=np.memmap(S,'<f4','r',int(loc[1]),(3,H,W)); print(im.shape,[float(np.median(c[::7,::7])) for c in im])
if not os.path.exists(D+'duo.wcs'):
    fits.writeto(D+'duo.fits',(im[1]*65535).astype('f4'),overwrite=True); r=subprocess.run(['solve-field','--overwrite','--no-plots','--scale-units','arcsecperpix','--scale-low','1.9','--scale-high','2.2','--ra','84.7','--dec','-5.9','--radius','4','--downsample','2','--cpulimit','60','--tweak-order','3',D+'duo.fits'],capture_output=True,text=True); print(r.stdout[-400:])
w1=WCS(fits.getheader(D+'duo.wcs'),naxis=2); w0=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); h=fits.getheader('rcastro/0_linear.fits'); ny,nx=h['NAXIS2'],h['NAXIS1']
s=16; yy,xx=np.mgrid[0:ny+s:s,0:nx+s:s].astype(float); ra,dec=w0.all_pix2world(xx+40-5,yy+40,0)   # stored solution puts stars ~5 px too far left
X,Y=w1.all_world2pix(ra,dec,0,quiet=True); gy,gx=np.mgrid[:ny,:nx]; q=[gy/s,gx/s]; X=map_coordinates(X,q,order=1).astype('f4'); Y=map_coordinates(Y,q,order=1).astype('f4')
out=np.stack([map_coordinates(np.asarray(c),[Y,X],order=1,cval=np.nan) for c in im]).astype('f4')*65535; ok=np.isfinite(out[0])&(X>30)&(X<W-30)&(Y>30)&(Y<H-30); out[:,~ok]=np.nan; print('covers %.0f%% of the NGC 1999 picture'%(100*ok.mean()))
a=fits.getdata('rcastro/0_linear.fits')[1]*120000.
for y0,x0 in ((1900,2900),(700,1200),(700,4200),(2600,800),(2600,3000)):
    A=a[y0:y0+512,x0:x0+512]; B=out[1,y0:y0+512,x0:x0+512]
    if not np.isfinite(B).all(): print(y0,x0,'not covered'); continue
    u,v=[np.clip(c-gaussian_filter(c,8),0,np.percentile(c-gaussian_filter(c,8),99.7)) for c in (A,B)]; c=np.fft.ifft2(np.fft.fft2(u)*np.conj(np.fft.fft2(v))).real; p=np.array(np.unravel_index(c.argmax(),c.shape)); print('offset (y,x) near',y0,x0,(p+256)%512-256)
fits.writeto(D+'duoband.fits',out,overwrite=True)
