"""Full-field colour stack of the IC 1472 frames at 2.07 arcsec per pixel: every raw pixel is dropped onto the output grid in its own colour (Bayer drizzle).
Frames are aligned on the Gaia star positions in photometry.npz. Output: stack_field.fits (red, green, blue; north up). Usage: python3 stack_field.py [--every N] [--workers N]"""
import sys,time,argparse,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'../v1162ori_lightcurve')
from concurrent.futures import ProcessPoolExecutor
from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import maximum_filter,gaussian_filter,median_filter,zoom
SC=2.07; NX,NY=6900,5200; z=np.load('photometry.npz'); cat=z['cat']; pos=z['pos']; G=cat[:,2]; peak=np.nanmax(z['peak'],0)
out=WCS(naxis=2); out.wcs.ctype=['RA---TAN','DEC--TAN']; out.wcs.cdelt=[-SC/3600,SC/3600]; out.wcs.crpix=[NX/2+.5,NY/2+.5]; out.wcs.crval=[347.0,17.1]
cen=WCS(fits.getheader(z['files'][80])).all_pix2world([[3123.5,2087.5]],0)[0]; out.wcs.crval=list(cen); XY=np.column_stack(out.all_world2pix(cat[:,0],cat[:,1],0)); E=[(i,j) for i in range(4) for j in range(4-i)]
fx=z['flux'][:,:,1,2]; st=(G>8.5)&(G<11.5)&(peak<50000)&(np.isfinite(fx).mean(0)>.95); SCALE=np.nanmedian(np.nanmedian(fx[:,st],0)/fx[:,st],1); NOISE=np.nanmedian(z['noise'][:,:,1],1)*SCALE
def solve(n):
    p=pos[n]*2+.5; g=np.isfinite(p).all(1)&(peak<60000); u,v=(p[:,0]-3123.5)/3124,(p[:,1]-2087.5)/3124; A=np.column_stack([u**i*v**j for i,j in E])
    for _ in range(6): C=np.linalg.lstsq(A[g],XY[g],rcond=None)[0]; r=np.hypot(*(A@C-XY).T); g=np.isfinite(r)&(r<max(.3,3*np.median(r[g])))&(peak<60000)
    return C,np.median(r[g]),g.sum()
def blocks(n,K=8):
    """Flat-fielded frame in blocks of 8 x 8 pixels, divided by its smooth sky."""
    from photometry import calibration
    dark,flat,_=calibration(2); d=(fits.getdata(z['files'][n]).astype('f4')-dark)/flat; d=d.reshape(d.shape[0]//K,K,d.shape[1]//K,K).mean((1,3)); return d/median_filter(d,61,mode='nearest')
def dust(B):
    """Dust shadows missing from the flat: places that stay darker than their surroundings while the stars move (dithering). Only darkening is corrected, so galaxies are untouched."""
    m=gaussian_filter(np.median(np.stack(B),0),1.2); m/=np.median(m); s=1.4826*np.median(abs(m-1)); core=gaussian_filter((m<1-5*s).astype('f4'),2)>.15; np.save('dust.npy',np.where(core,np.minimum(m,1),1).astype('f4')); print('dust: normal ripple %.4f, deepest shadow %.3f, area corrected %.2f%%'%(s,1-m[8:-8,8:-8].min(),100*core.mean()),flush=True)
def prepare(n):
    """Calibrated frame with the smooth sky removed, output pixel of every raw pixel, and the pixels to use."""
    from photometry import calibration
    dark,flat,(hy,hx)=calibration(2); d=(fits.getdata(z['files'][n]).astype('f4')-dark)/flat/zoom(np.load('dust.npy'),8,order=1,grid_mode=True,mode='nearest'); H,W=d.shape; good=np.ones(d.shape,bool); good[hy,hx]=False
    v=(np.arange(H)-2087.5)/3124; u=(np.arange(W)-3123.5)/3124; C,res,ns=solve(n); P=[]
    for q in (0,1): m=np.zeros((4,4)); [m.__setitem__((j,i),C[k,q]) for k,(i,j) in enumerate(E)]; P.append((np.vander(v,4,increasing=True)@m@np.vander(u,4,increasing=True).T).astype('f4'))
    for a,b in ((0,0),(0,1),(1,0),(1,1)):     # sky of each colour: second-order surface through block medians
        s=d[a::2,b::2]; K=58; h,w=s.shape[0]//K,s.shape[1]//K; m=np.median(s[:h*K,:w*K].reshape(h,K,w,K).transpose(0,2,1,3).reshape(h,w,-1),2); Y,X=np.mgrid[:h,:w]; B=lambda x,y:np.column_stack([np.ones(x.size),x.ravel(),y.ravel(),x.ravel()**2,x.ravel()*y.ravel(),y.ravel()**2])
        x,y=X/w-.5,Y/h-.5; k=np.ones(m.size,bool)
        for _ in range(5): c=np.linalg.lstsq(B(x,y)[k],m.ravel()[k],rcond=None)[0]; r=m.ravel()-B(x,y)@c; k=abs(r)<2.5*1.4826*np.median(abs(r[k]))
        yy=((np.arange(s.shape[0])-K/2+.5)/K/h-.5)[:,None]; xx=((np.arange(s.shape[1])-K/2+.5)/K/w-.5)[None]; s-=(c[0]+c[1]*xx+c[2]*yy+c[3]*xx**2+c[4]*xx*yy+c[5]*yy**2).astype('f4')
    return d*SCALE[n],P,good,res,ns
def drop(d,P,good,S,Wt,w,ref=None,sig=None):
    for c,cells in enumerate((((0,0),),((0,1),(1,0)),((1,1),))):
        for a,b in cells:
            s=np.s_[a::2,b::2]; X=np.rint(P[0][s]).astype('i4'); Y=np.rint(P[1][s]).astype('i4'); g=good[s]&(X>=0)&(X<NX)&(Y>=0)&(Y<NY); i=(Y[g]*NX+X[g]); v=d[s][g]
            if ref is not None: R=ref[c][Y[g]//2,X[g]//2]; k=(v<6*sig+4*R)&(v>-6*sig); i,v=i[k],v[k]
            S[c]+=np.bincount(i,v*w,NX*NY).astype('f4'); Wt[c]+=np.bincount(i,minlength=NX*NY).astype('f4')*w
def run(a):
    idx,ref=a; S=np.zeros((3,NX*NY),'f4'); Wt=S.copy(); info=[]
    for n in idx: d,P,g,res,ns=prepare(n); drop(d,P,g,S,Wt,(NOISE.min()/NOISE[n])**2,ref,np.median(NOISE)*1.5); info.append((res,ns))
    return S,Wt,info
def coarse(n):
    from scipy.ndimage import uniform_filter
    d,P,g,_,_=prepare(n); S=np.zeros((3,NX*NY),'f4'); W=S.copy(); drop(d,P,g,S,W,1.); f=lambda q:q.reshape(3,NY//2,2,NX//2,2).sum((2,4)); S,W=f(S),f(W); S=np.stack([uniform_filter(q,3) for q in S]); W=np.stack([uniform_filter(q,3) for q in W]); return np.where(W>.05,S/np.maximum(W,.05),np.nan).astype('f4')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--every',type=int,default=1); p.add_argument('--workers',type=int,default=6); o=p.parse_args(); t=time.time(); N=np.arange(0,len(pos),o.every)
    with ProcessPoolExecutor(o.workers) as ex:
        dust(list(ex.map(blocks,range(0,161,7)))); ref=np.nan_to_num(np.nanmedian(np.stack(list(ex.map(coarse,N[np.linspace(0,len(N)-1,min(11,len(N))).astype(int)]))),0)); ref=np.stack([maximum_filter(q,3) for q in ref]).clip(0); print('reference %.0f s'%(time.time()-t),flush=True)
        S=0;W=0;I=[]
        for s,w,i in ex.map(run,[(q,ref) for q in np.array_split(N,o.workers)]): S=S+s; W=W+w; I+=i
    print('frames',len(N),'alignment residual median %.2f worst %.2f px, stars %d'%(np.median([i[0] for i in I]),max(i[0] for i in I),np.median([i[1] for i in I])),'%.0f s'%(time.time()-t))
    im=np.where(W>0,S/np.maximum(W,1e-6),np.nan).reshape(3,NY,NX).astype('f4'); h=out.to_header(); h['NCOMBINE']=len(N); h['EXPTIME']=45.*len(N); f='stack_field.fits' if o.every==1 else 'stack_field_test.fits'
    fits.writeto(f,im,h,overwrite=True); fits.append(f,W.reshape(3,NY,NX).astype('f4')); print('saved',f,'empty pixels in the middle R,G,B:',[round(float(np.isnan(q[1500:3500,2000:5000]).mean()),4) for q in im],'%.0f s'%(time.time()-t))
