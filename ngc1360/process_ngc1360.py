"""Colour-calibrate and stretch ngc1360_stack.fits -> plots/ngc1360_full.png, plots/ngc1360_closeup.png, plots/ngc1398_closeup.png and a 16-bit TIFF.
Options: --soft (smaller = brighter faint parts), --saturation, --black (sky level in the result)"""
import warnings; warnings.filterwarnings('ignore')
import sys,argparse,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack']
from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter,median_filter
from PIL import Image
ap=argparse.ArgumentParser(); ap.add_argument('--input',default='ngc1360_stack.fits'); ap.add_argument('--soft',type=float,default=9); ap.add_argument('--top',type=float,default=80000); ap.add_argument('--saturation',type=float,default=1.35); ap.add_argument('--black',type=float,default=.09); o=ap.parse_args()
im,h=fits.getdata(o.input,header=True); im=im.astype('f4'); w=WCS(h,naxis=2); H,W=im.shape[1:]
from stack_ngc1360 import plane
im-=np.stack([plane(q) for q in im])
# white = a Sun-like star (Gaia BP-RP 0.82): fit star colours against Gaia colour
g=np.genfromtxt('gaia.tsv',delimiter='\t'); g=g[np.isfinite(g).all(1)]; x,y=w.all_world2pix(g[:,0],g[:,1],0); k=(x>60)&(x<W-60)&(y>60)&(y<H-60); g,x,y=g[k],x[k],y[k]; Y,X=np.mgrid[-14:15,-14:15]; fl=[]
for a,b in zip(x,y):
    i,j=int(b),int(a); G=im[1,i-14:i+15,j-14:j+15]; q=gaussian_filter(G,1); p=np.unravel_index(q.argmax(),q.shape); R=np.hypot(X-X[p],Y-Y[p]); fl.append([(c[i-14:i+15,j-14:j+15][R<6]).sum() for c in im]+[G.max()])
fl=np.array(fl); bp=g[:,3]-g[:,4]; ok=(fl[:,:3]>0).all(1)&(fl[:,3]<40000)&(bp>.4)&(bp<1.5); wb=np.ones(3)
for c in (0,2):
    v=2.5*np.log10(fl[ok,1]/fl[ok,c]); z=np.ones(ok.sum(),bool)
    for _ in range(6): P=np.polyfit(bp[ok][z],v[z],1); r=v-np.polyval(P,bp[ok]); z=abs(r)<3*1.4826*np.median(abs(r[z]))
    wb[c]=10**(.4*np.polyval(P,.82)); print('channel',c,'factor %.3f, scatter %.3f mag, %d stars'%(wb[c],1.4826*np.median(abs(r[z])),z.sum()))
full=gaussian_filter((im.max(0)>45000).astype('f4'),2.5); full=np.clip(full*3,0,1)   # stars truly saturated in the raw frames: colour unknown, so white
im*=wb[:,None,None].astype('f4')
L=im.mean(0); sg=1.4826*np.median(abs(L-np.median(L))); print('sky noise %.2f ADU per pixel'%sg)
# smooth colour and brightness where the signal is weak; keep full detail where it is strong
s1=gaussian_filter(L,1.2); s3=gaussian_filter(L,3); t=np.clip((s1/sg-1.5)/5,0,1); Ls=L*t+(.35*L+.65*s1)*(1-t)
C=np.stack([gaussian_filter(c,1.3)*t+gaussian_filter(c,4)*(1-t) for c in im]); u=np.clip((s1/sg-30)/100,0,1); C=np.stack([gaussian_filter(c,2.5) for c in im])*u+C*(1-u); Lc=C.mean(0)   # bright stars: one flux-weighted colour per star
ratio=(C+3*sg)/(Lc+3*sg); ratio=1+(ratio-1)*(o.saturation*(1-u)+.7*u); ratio=ratio.clip(0,3); ratio=1+(ratio-1)*(1-full)
S=lambda v:np.arcsinh(v.clip(-.6*o.soft)/o.soft)/np.arcsinh(o.top/o.soft)
I=(o.black+(1-o.black)*S(Ls)).clip(0); rgb=I*ratio; m=rgb.max(0); over=m>1; rgb=np.where(over,rgb/np.maximum(m,1e-6),rgb)   # keep the colour instead of clipping to white
rgb=rgb.clip(0,1).transpose(1,2,0)
m=12; rgb=rgb[m:H-m,m:W-m]; e=(rgb*255+.5).astype('u1'); Image.fromarray(e).save('plots/ngc1360_full.png')
import tifffile; tifffile.imwrite('ngc1360_full_16bit.tif',(rgb*65535).astype('u2'),photometric='rgb')
def crop(r,d,hw,hh,n,scale):
    a,b=[int(v)-m for v in w.all_world2pix(r,d,0)]; a=min(max(a,hw),e.shape[1]-hw); b=min(max(b,hh),e.shape[0]-hh); q=Image.fromarray(e[b-hh:b+hh,a-hw:a+hw]); q.resize((q.width*scale,q.height*scale),Image.LANCZOS).save('plots/'+n)
crop(53.311,-25.871,450,300,'ngc1360_closeup.png',3); crop(54.723,-26.338,450,300,'ngc1398_closeup.png',3)
