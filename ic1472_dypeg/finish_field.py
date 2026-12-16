"""Finish the field picture with RC-Astro (BlurXTerminator, NoiseXTerminator, StarXTerminator; dust and stars are brightened separately) and mark the catalogued galaxies that are detected.
Output: plots/field_rcastro.png (clean) and plots/field_rcastro_galaxies.png (marked). Run count_galaxies.py first.
Options: --test (small area around NGC 7497 only), --restretch (skip RC-Astro, only redo the brightness and labels), --soft (smaller = brighter faint parts)"""
import sys,os,io,time,argparse,contextlib,subprocess
ap=argparse.ArgumentParser(); ap.add_argument('--test',action='store_true'); ap.add_argument('--restretch',action='store_true'); ap.add_argument('--soft',type=float,default=5.); ap.add_argument('--dust',type=float,default=.11,help='brightness of the dust; larger = stronger'); ap.add_argument('--sky',type=float,default=.145,help='brightness of the empty sky'); ap.add_argument('--noise-cut',type=float,default=1.15,help='how far structure must rise above the noise to be kept; larger = cleaner, smaller = more texture'); ap.add_argument('--grain',type=float,default=.3,help='fraction of fine texture kept everywhere, so the sky does not look artificially smooth'); ap.add_argument('--stars',type=float,default=1.,help='brightness of the stars; larger = brighter faint stars'); ap.add_argument('--denoise',default='0.85'); o=ap.parse_args(); sys.argv=sys.argv[:1]; t0=time.time()
import numpy as np; from astropy.io import fits; from scipy.ndimage import affine_transform,gaussian_filter,binary_fill_holes
from PIL import Image
RC='/Applications/RC-Astro/CLI/rc-astro'; PED,FULL=300.,100000.; T='_test' if o.test else ''; d='rcastro%s/'%T; os.makedirs(d,exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()): import plot_galaxies as g
plt,ny,nx=g.plt,g.ny,g.nx; print('colours measured, %.0f s'%(time.time()-t0),flush=True)
if o.test: x,y=map(int,g.w.all_world2pix(347.31,18.2,0)); Y0,Y1,X0,X1=y-650,min(ny,y+650),x-900,x+900
else: yy,xx=np.where(g.cov); Y0,Y1,X0,X1=yy.min()*2,yy.max()*2,xx.min()*2,xx.max()*2
cov=np.repeat(np.repeat(g.cov,2,0),2,1)[Y0:Y1,X0:X1]
if not o.restretch:
    out=[]
    for c in range(3):
        q=np.nan_to_num(g.im[c]); p=np.isnan(g.im[c]); q[p]=g.smooth(g.im[c],1.5)[p]
        if c!=1: a,b=g.D[c,1],g.D[c,0]; M=np.array([[1+a[2]/ny,a[1]/nx],[b[2]/ny,1+b[1]/nx]]); q=affine_transform(q,M,(a[0]-.5*a[1]-.5*a[2],b[0]-.5*b[1]-.5*b[2]),order=1)
        q=q[Y0:Y1,X0:X1]*g.bal[c]; q-=np.median(q[cov]); q[~cov]=0; out.append(q)
    fits.writeto(d+'0_linear.fits',((np.stack(out)+PED)/FULL).clip(0,1).astype('f4'),overwrite=True)
    for p,s,e,opt in (('bxt','0_linear','1_sharp',['--sharpen-stars','0.4','--sharpen-nonstellar','0.5']),('nxt','1_sharp','2_denoised',['--denoise',o.denoise]),('sxt','2_denoised','3_starless',[])):
        r=subprocess.run([RC,'--no-banner',p,d+s+'.fits','-o',d+e+'.fits','--overwrite',*opt],capture_output=True,text=True); print(p,'finished, %.0f s'%(time.time()-t0) if r.returncode==0 else r.stdout+r.stderr,flush=True); r.check_returncode()
from scipy.ndimage import binary_erosion,zoom
cov=binary_erosion(np.pad(cov,1)[::4,::4],iterations=12); cov=np.repeat(np.repeat(cov,4,0),4,1)[1:Y1-Y0+1,1:X1-X0+1]   # drop ~50 pixels of edge where fewer frames overlap
full=fits.getdata(d+'2_denoised.fits').astype('f4')*FULL-PED; less=fits.getdata(d+'3_starless.fits').astype('f4')*FULL-PED; z0=z=np.median(less[:,cov],1)[:,None,None]; stars=(full-less).clip(0); less-=z
def sm(q,s,n=1):   # smoothing that ignores the area outside the frame; n = do it on a smaller copy
    H,W=q.shape; h,v=H//n,W//n; k=cov[:h*n,:v*n].reshape(h,n,v,n).mean((1,3)); r=gaussian_filter((np.where(cov,q,0))[:h*n,:v*n].reshape(h,n,v,n).mean((1,3)),s/n)/np.maximum(gaussian_filter(k.astype('f4'),s/n),.02)
    return r if n==1 else np.pad(zoom(r,n,order=1,grid_mode=True,mode='nearest'),((0,H-h*n),(0,W-v*n)),mode='edge')
L=less.mean(0); big=np.stack([sm(q.clip(-2,3),450,8) for q in less]); less-=big; L=less.mean(0)      # slow gradient over the whole frame (scales above ~30 arcmin)
k=np.clip((sm(L,2.5)-2.2)/2.5,0,1)   # galaxies
# Dust: start from the picture before noise reduction, which had flattened real dust detail. Split it by size of structure and keep each size only where it rises above the noise of that size.
L=L+(fits.getdata(d+'1_sharp.fits').astype('f4')*FULL-PED-full).mean(0).clip(-25,25)*(1-np.clip(gaussian_filter(stars.mean(0),2)/30,0,1))
kw=np.clip(gaussian_filter((k>.05).astype('f4'),9)*8,0,1); free=1-kw; back=sm(L.clip(-30,30)*free,16,2)/np.maximum(sm(free,16,2),.02); gal=kw*(sm(less.mean(0),1.2)-back); gal=gal.clip(0)   # lift galaxies out, fill the hole from the surroundings, put them back at the end
L=free*L+kw*back; SZ=[2,4,8,16,32]; G=[sm(L.clip(-30,400),z) if z<16 else sm(L.clip(-30,400),z,4) for z in SZ]; rng=np.random.default_rng(0).normal(size=(1200,1200)); R=[gaussian_filter(rng,z) for z in SZ]; mad=lambda q:1.4826*np.median(abs(q-np.median(q)))
D=G[-1].copy(); flat=cov&(k<.01); unit=mad((G[0]-G[1])[flat])/(R[0]-R[1]).std()   # the finest size is almost pure noise: it sets the noise level of the others
for a,b,ra,rb,z in list(zip(G,G[1:],R,R[1:],SZ))[::-1]:
    q=a-b; n=unit*(ra-rb).std(); q=q.clip(-3.5*n,3.5*n) if z<16 else q; p=sm(np.minimum(q*q,12*n*n)*(k<.01),max(3.5*z,24),4)/np.maximum(sm((k<.01).astype('f4'),max(3.5*z,24),4),.1); w=np.clip(1-o.noise_cut*n*n/np.maximum(p,1e-9),0,1); w=np.maximum(w,o.grain); D+=q*w; print('structure of about %3.0f arcsec: noise %.2f, spread in picture %.2f counts, kept at more than half strength over %.0f%% of the frame'%(2.355*z*g.SC,n,mad(q[flat]),100*(w[flat]>.5).mean()))
f=lambda q:np.where(q>0,np.arcsinh(q/1.4),q/1.4).clip(-.75)
A=o.sky+o.dust*f(D)+.19*(f(D+gal)-f(D));   # galaxies keep their own brightness, whatever --dust is
A=np.where(A>.42,.42+.42*(1-np.exp(-(A-.42).clip(0)/.55)),A)   # keep detail in the bright galaxies
C=np.stack([sm(q,3) for q in less]); C=k*C+(1-k)*np.stack([sm(q.clip(-3,8),60,8) for q in less]); M=C.mean(0); A=A*(1+((C+4)/(M+4).clip(2)-1)*(.45+.45*k)).clip(.5,1.8)
raw=np.nan_to_num(g.im[:,Y0:Y1,X0:X1]); hot=binary_fill_holes(raw.max(0)>12000); hot=(gaussian_filter(hot.astype('f4'),3)*2.5).clip(0,1)   # cores of saturated stars: white
near=np.clip(gaussian_filter((stars.mean(0)>12).astype('f4'),2.5)*4,0,1)*(1-k); lin=fits.getdata(d+'0_linear.fits').astype('f4')*FULL-PED; stars=near*(lin-less-big-z0).clip(0)+(1-near)*stars; del lin   # stars at their natural size: taken from the picture before sharpening
S=stars.mean(0); S=np.maximum(S,gaussian_filter(stars.max(0),1.5)*hot); C=np.stack([gaussian_filter(q,1.5) for q in stars]); M=C.mean(0); col=(1+((C+12)/(M+12)-1)*1.15*(1-hot)).clip(0,3); S=(np.arcsinh(S/o.soft)/np.arcsinh(40000/o.soft)).clip(0,1)**(1/o.stars)*col
S/=np.maximum(S.max(0),1); A=(1-(1-A.clip(0,1))*(1-S.clip(0,1)))*((gaussian_filter(cov.astype('f4'),4)-.5)*2).clip(0,1); rgb=np.moveaxis(A,0,-1)[::-1]
P='plots/field_rcastro%s'%T; Image.fromarray((rgb.clip(0,1)*255+.5).astype('u1')).save(P+'.png')
H,W=cov.shape; f=plt.figure(figsize=(16,16*H/W)); a=f.add_axes([0,0,1,1]); a.imshow(rgb[::-1].clip(0,1),origin='lower',interpolation='antialiased'); a.axis('off'); k=W/3200; named=[(n,r,q,z) for n,r,q,z,*_ in g.L]; N=0
for l in open('detected_galaxies.csv').readlines()[1:]:
    v=l.split(','); r,q=float(v[1]),float(v[2])
    if any(np.hypot((r-b)*.954,q-c)<.01 for _,b,c,_ in named): continue
    x,y=g.w.all_world2pix(r,q,0); x-=X0; y-=Y0
    if 0<x<W and 0<y<H: N+=1; a.add_patch(plt.Circle((x,y),15*k,fill=False,color='#7fe3ff',lw=.8,alpha=.75))
for n,r,q,z,cl in [(*v,'#7fe3ff') for v in named]+[('DY~Pegasi',347.21329,17.21556,.3,'#ffd34d'),('Quasar',347.19028,17.76394,.3,'#ff8fa3')]:
    x,y=g.w.all_world2pix(r,q,0); x-=X0; y-=Y0
    if not(0<x<W and 0<y<H): continue
    m=max(z*60/g.SC*.8,24*k); up=cl=='#7fe3ff' and y<H-130*k; a.add_patch(plt.Circle((x,y),m,fill=False,color=cl,lw=1.8)); a.text(x,y+(m+8*k)*(1 if up else -1),r'$\rm %s$'%n,color=cl,ha='center',va='bottom' if up else 'top',fontsize=18)
a.set_xlim(0,W); a.set_ylim(0,H); f.savefig(P+'_galaxies.png',dpi=200); print('%d further galaxies marked; saved %s.png and %s_galaxies.png, %.0f s'%(N,P,P,time.time()-t0))
