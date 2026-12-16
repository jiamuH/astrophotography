"""Finish the IC 2423 stack with RC-Astro (BlurXTerminator, NoiseXTerminator, StarXTerminator), stars kept at their natural size -> plots/ic2423_rcastro.png
Method as ../ic1472_dypeg/finish_field.py, without the dust steps. Options: --restretch (skip RC-Astro), --sky, --soft (smaller = fainter galaxies brighter), --stars (larger = brighter faint stars), --grain, --stack, --balance (red,green,blue factors instead of the Gaia solar-colour stars, e.g. 1.47,1,1.65), --name (output name), --plain (the image before RC-Astro with the same stretch -> plots/<name>_linear.png; needs an earlier full run), --crop (pixels cut from each edge, default 12), --flex (smoothing width in 58-px blocks of a flexible correction added to the cubic sky surface, so it can bend near the edges; off by default), --galaxy (smoothed starless level above which stars come from the sharpened picture, so galaxy nuclei get no rings; off by default). Run from the folder of the stack."""
import os,time,argparse,subprocess,numpy as np
from astropy.io import fits; from scipy.ndimage import affine_transform,gaussian_filter,binary_fill_holes,maximum_filter,binary_dilation,map_coordinates; from PIL import Image
FLEX=None; RC='/Applications/RC-Astro/CLI/rc-astro'; PED,FULL=300.,100000.; d='rcastro/'
def colour_shift(im):
    """Red and blue position relative to green, linear across the frame, from star centroids."""
    ny,nx=im.shape[1:]; g=np.nan_to_num(im[1]); m=(g==maximum_filter(g,25))&(g>1500)&(g<20000); Y,X=np.mgrid[-5:6,-5:6]; R=[]
    for y,x in zip(*np.where(m)):
        if not(20<y<ny-20 and 20<x<nx-20): continue
        v=[x/nx-.5,y/ny-.5]
        for c in range(3): t=im[c,y-5:y+6,x-5:x+6]; t=(t-np.median(im[c,y-12:y+13,x-12:x+13])).clip(0)*(np.hypot(X,Y)<5); v+=[(t*X).sum()/t.sum(),(t*Y).sum()/t.sum()]
        R.append(v)
    R=np.array(R); R=R[np.isfinite(R).all(1)]; A=np.column_stack([np.ones(len(R)),R[:,:2]]); D={}
    for c in (0,2):
        for a in (0,1):
            q=R[:,2+2*c+a]-R[:,4+a]; k=np.ones(len(q),bool)
            for _ in range(8): p=np.linalg.lstsq(A[k],q[k],rcond=None)[0]; r=q-A@p; k=abs(r)<3*1.4826*np.median(abs(r[k]))
            D[c,a]=p
    return D,len(R)
def balance():
    """Factors that make an average star of the Sun's colour white (green = 1)."""
    z=np.load('photometry.npz'); f=np.nanmedian(np.load('forced.npz')['flux'],0); G=z['cat'][:,2]; col=z['cat'][:,3]-z['cat'][:,4]; k=(abs(col-.82)<.08)&(G>9)&(G<12.5)&(np.nanmax(z['peak'],0)<50000); return np.nanmedian(f[k,1:2]/f[k],0),k.sum()
def flatten(q,n=58):
    """Remove the smooth sky: third-degree surface through block medians, stars and galaxies rejected."""
    H,W=q.shape; h,w=H//n,W//n; v=np.nanmedian(q[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h,w,-1),2).ravel(); y,x=np.mgrid[:h,:w]; P=[(i,j) for i in range(4) for j in range(4-i)]; u=((x+.5)*n/W*2-1).ravel(); t=((y+.5)*n/H*2-1).ravel(); A=np.stack([u**i*t**j for i,j in P],-1); k=np.isfinite(v)
    for _ in range(10): c=np.linalg.lstsq(A[k],v[k],rcond=None)[0]; r=v-A@c; s=1.4826*np.median(abs(r[k])); k=np.isfinite(v)&(abs(r)<2.5*s)
    X=np.arange(W)/W*2-1; Y=np.arange(H)/H*2-1; model=sum((e*np.outer(Y**j,X**i)).astype('f4') for e,(i,j) in zip(c,P))
    if FLEX:   # what the cubic leaves, smoothed over FLEX blocks: lets the surface bend near the edges. Blocks next to rejected ones (galaxies, bright stars) are left out too.
        R=(v-A@c).reshape(h,w); K=k.reshape(h,w)&~binary_dilation(~k.reshape(h,w)); num=gaussian_filter(np.where(K,R,0),FLEX,mode='constant'); den=gaussian_filter(K.astype('f4'),FLEX,mode='constant')
        sm=(num/np.maximum(den,1e-3)).astype('f4'); model+=map_coordinates(sm,np.meshgrid((np.arange(H)+.5)/n-.5,(np.arange(W)+.5)/n-.5,indexing='ij'),order=3,mode='nearest').astype('f4')
    return q-model,s
def prepare(stack,given=None):
    im=fits.getdata(stack).astype('f4'); ny,nx=im.shape[1:]; D,n=colour_shift(im); bal,m=(np.array(given),0) if given else balance(); print('colour shift at the centre [pixels]: red %.2f %.2f, blue %.2f %.2f (%d stars); colour balance'%(D[0,0][0],D[0,1][0],D[2,0][0],D[2,1][0],n),np.round(bal,2),'from',m,'stars'); out=[]
    for c in range(3):
        q=np.where(np.isfinite(im[c]),im[c],np.nanmedian(im[c]))
        if c!=1: a,b=D[c,1],D[c,0]; q=affine_transform(q,np.array([[1+a[2]/ny,a[1]/nx],[b[2]/ny,1+b[1]/nx]]),(a[0]-.5*a[1]-.5*a[2],b[0]-.5*b[1]-.5*b[2]),order=1,mode='nearest')
        q,s=flatten(q); out.append(q*bal[c])
    out=np.stack(out); print('brightest pixel fits: %.0f'%out.max()); fits.writeto(d+'0_linear.fits',((out+PED)/FULL).clip(0,1).astype('f4'),overwrite=True); np.save(d+'saturated.npy',im.max(0)>50000)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); a=ap.add_argument; a('--restretch',action='store_true'); a('--stack',default='ic2423_stack.fits'); a('--sky',type=float,default=.13); a('--soft',type=float,default=4.); a('--stars',type=float,default=1.); a('--grain',type=float,default=.2); a('--balance',default=None); a('--name',default='ic2423'); a('--galaxy',type=float,default=None); a('--flex',type=float,default=None); a('--crop',type=int,default=12); a('--plain',action='store_true'); o=ap.parse_args(); t0=time.time(); os.makedirs(d,exist_ok=True); os.makedirs('plots',exist_ok=True); FLEX=o.flex
    if not o.restretch:
        prepare(o.stack,[float(v) for v in o.balance.split(',')] if o.balance else None)
        for p,s,e,opt in (('bxt','0_linear','1_sharp',['--sharpen-stars','0.2','--sharpen-nonstellar','0.5']),('nxt','1_sharp','2_denoised',['--denoise','0.85']),('sxt','2_denoised','3_starless',[])):
            r=subprocess.run([RC,'--no-banner',p,d+s+'.fits','-o',d+e+'.fits','--overwrite',*opt],capture_output=True,text=True); print(p,'finished, %.0f s'%(time.time()-t0) if r.returncode==0 else r.stdout+r.stderr,flush=True); r.check_returncode()
    rd=lambda n:fits.getdata(d+n+'.fits').astype('f4')*FULL-PED
    if o.plain: lin=rd('0_linear'); sharp=den=lin; less=lin.copy()      # before RC-Astro: everything goes through the background stretch, no star layer
    else: lin,sharp,den,less=map(rd,('0_linear','1_sharp','2_denoised','3_starless'))
    z=np.median(less,(1,2))[:,None,None]; less-=z
    stars=np.zeros_like(lin) if o.plain else (den-z-less).clip(0); near=np.clip(gaussian_filter((stars.mean(0)>6).astype('f4'),2.5)*4,0,1)
    if o.galaxy and not o.plain: near*=1-np.clip(gaussian_filter(less.mean(0),8)/o.galaxy-1,0,1)
    if not o.plain: stars=near*(lin-z-less).clip(0)+(1-near)*stars      # natural star size: from the picture before sharpening
    L=less.mean(0)+o.grain*(sharp-den).mean(0).clip(-15,15)*(1-near); f=lambda q:np.where(q>0,np.arcsinh(q/o.soft),q/o.soft).clip(-.6); A=o.sky+.14*f(L); A=np.where(A>.45,.45+.45*(1-np.exp(-(A-.45).clip(0)/.5)),A)
    k=np.clip((gaussian_filter(less.mean(0),2)-2)/4,0,1); C=np.stack([gaussian_filter(q,1.5) for q in less]); M=C.mean(0); A=A*(1+k*((C+3)/(M+3).clip(1.5)-1)).clip(.5,1.8)      # colour only where there is light
    hot=binary_fill_holes(np.load(d+'saturated.npy')); wide=(gaussian_filter(hot.astype('f4'),9)*25).clip(0,1); hot=(gaussian_filter(hot.astype('f4'),3)*2.5).clip(0,1); S=stars.mean(0); S=np.maximum(S,gaussian_filter(stars.max(0),1.5)*hot); C=np.stack([gaussian_filter(q,4.5) for q in stars]); M=C.mean(0); col=(1+((C+2)/(M+2)-1)*1.1*(1-.85*wide)).clip(.3,1.8)   # one colour per star, from its total light: no coloured rings or fringes
    S=(np.arcsinh(S/5)/np.arcsinh(40000/5)).clip(0,1)**(1/o.stars)*col; S/=np.maximum(S.max(0),1); A=1-(1-A.clip(0,1))*(1-S.clip(0,1)); e=o.crop; rgb=np.moveaxis(A,0,-1)[e:-e,e:-e]
    Image.fromarray((rgb*255+.5).astype('u1')).save('plots/%s_%s.png'%(o.name,'linear' if o.plain else 'rcastro')); g=rgb.mean(2)*255; print('levels: 0.1, 1, 50, 99 %% = %s; saved plots/%s_%s.png, %.0f s'%(np.percentile(g[::4,::4],[.1,1,50,99]).round(),o.name,'linear' if o.plain else 'rcastro',time.time()-t0))
