"""Colour-balance the stack, run the three RC-Astro tools, stretch nebula and stars separately -> plots/ngc1999_full.png, close-ups, 16-bit TIFF.
Options: --input, --restretch (skip the RC-Astro step, only redo the stretch), --soft (smaller = brighter faint parts), --star-soft (larger = smaller stars), --saturation, --black"""
import warnings; warnings.filterwarnings('ignore')
import os,argparse,subprocess,numpy as np,tifffile; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import maximum_filter,gaussian_filter; from PIL import Image
ap=argparse.ArgumentParser(); a=ap.add_argument; a('--input',default='ngc1999_both_nights.fits'); a('--restretch',action='store_true'); a('--patch-limit',type=float,default=0,help='fade small-scale structure fainter than this many counts; 0 keeps everything'); a('--patch-keep',type=float,default=.65,help='smallest fraction of the faint patches that is kept'); a('--faint-colour',type=float,default=1.1,help='extra colour strength for the faint dust; the bright nebula keeps --saturation'); a('--structure',type=float,default=.8,help='extra contrast for nebula structure of about 5-80 pixels, which both nights show; 0 = none'); a('--grain',type=float,default=0,help='fraction of the original grain put back after noise reduction'); a('--brightness',type=float,default=.72,help='power applied to the finished picture; smaller = brighter'); a('--halpha',type=float,default=0,help='strength of the duo-band hydrogen-alpha glow (try 0.45); the picture is cropped to the area it covers'); a('--halpha-zero',type=float,default=115,help='hydrogen-alpha level in Rayleigh that stays neutral; larger = less red'); a('--colour-floor',type=float,default=2,help='smaller = more colour in faint parts'); a('--shadow-lift',type=float,default=.55,help='soft floor for the darkest sky, in counts; larger = brighter shadows'); a('--green-limit',type=float,default=1,help='1 removes green excess from the faint sky, 0 leaves it'); a('--plain',action='store_true',help='leave out the RC-Astro tools (needs an earlier full run)'); a('--soft',type=float,default=.6); a('--top',type=float,default=2500); a('--star-soft',type=float,default=2.5); a('--sharpen-stars',default='0'); a('--saturation',type=float,default=1.8); a('--black',type=float,default=.01); o=ap.parse_args()
RC='/Applications/RC-Astro/CLI/rc-astro'; PED,FULL=200.,120000.; t='_test' if 'test' in o.input else ''; D='rcastro%s/'%t; os.makedirs(D,exist_ok=True); m=40; w=WCS(fits.getheader(o.input),naxis=2)
def white(im):
    g=np.genfromtxt('../v1162ori_lightcurve/gaia_stars.tsv',delimiter='\t',comments='#',invalid_raise=False); g=g[np.isfinite(g[:,1:6]).all(1)]; x,y=w.all_world2pix(g[:,1],g[:,2],0); k=(x>80)&(x<im.shape[2]-80)&(y>700)&(y<im.shape[1]-80)&(g[:,3]>9.5)&(g[:,3]<13); g,x,y=g[k],x[k],y[k]; Y,X=np.mgrid[-18:19,-18:19]; fl=[]
    for q,r in zip(x,y):
        i,j=int(r),int(q); c=im[:,i-18:i+19,j-18:j+19]; p=np.unravel_index(gaussian_filter(np.nan_to_num(c[1]),1).argmax(),X.shape); R=np.hypot(X-X[p],Y-Y[p]); fl.append([(v[R<6]-np.nanmedian(v[(R>10)&(R<15)])).sum() for v in c])
    fl=np.array(fl); b=g[:,4]-g[:,5]; ok=(fl>0).all(1)&(b>.4)&(b<1.5); wb=np.ones(3)
    for c in (0,2):
        v=2.5*np.log10(fl[ok,1]/fl[ok,c]); z=np.isfinite(v)
        for _ in range(6): P=np.polyfit(b[ok][z],v[z],1); r=v-np.polyval(P,b[ok]); z=abs(r)<3*1.4826*np.median(abs(r[z]))
        wb[c]=10**(.4*np.polyval(P,.82)); print('colour factor %.3f from %d stars, scatter %.3f mag'%(wb[c],z.sum(),1.4826*np.median(abs(r[z]))))
    return wb.astype('f4')[:,None,None]
if not o.restretch and not o.plain:
    im=fits.getdata(o.input).astype('f4'); wb=white(im); im=im[:,m:-m,m:-m]; im=np.where(np.isfinite(im),im,np.nanmedian(im,(1,2),keepdims=True))
    n=64; h,v=im.shape[1]//n,im.shape[2]//n; bl=np.median(im[:,:h*n,:v*n].reshape(3,h,n,v,n).transpose(0,1,3,2,4).reshape(3,h*v,-1)[:,:,::7],2); z=np.percentile(bl,3,axis=1); print('sky level removed (3rd percentile)',z.round(2))
    fits.writeto(D+'0_linear.fits',((im-z[:,None,None].astype('f4')+PED)/FULL).clip(0,1),fits.Header({'WB_R':float(wb[0,0,0]),'WB_B':float(wb[2,0,0])}),overwrite=True); np.save(D+'white.npy',wb)
    for p,s,d,q in (('bxt','0_linear','1_sharp',['--sharpen-stars',o.sharpen_stars,'--sharpen-nonstellar','0.5']),('nxt','1_sharp','2_denoised',['--denoise','0.85']),('sxt','2_denoised','3_starless',[])):
        r=subprocess.run([RC,'--no-banner',p,D+s+'.fits','-o',D+d+'.fits','--overwrite',*q],capture_output=True,text=True); print(p,'finished' if r.returncode==0 else r.stdout+r.stderr,flush=True); r.check_returncode()
R=lambda n:fits.getdata(D+n+'.fits').astype('f4')*FULL-PED; wb=np.load(D+'white.npy')
full=R('0_linear' if o.plain else '2_denoised'); less=full*wb if o.plain else R('3_starless')*wb
def flatten(c):
    # vertical stripes left by the missing gain 0 dark: narrow column pattern, same in all rows
    for i in range(3):
        col=np.median(c[i,900:],0); c[i]-=(col-gaussian_filter(col,60,mode='nearest')).astype('f4')
    # colour tilt across the field: a plane fitted to red-green and blue-green only, so brightness structure is untouched
    n=64; h,v=c.shape[1]//n,c.shape[2]//n; b=np.median(c[:,:h*n,:v*n].reshape(3,h,n,v,n).transpose(0,1,3,2,4).reshape(3,h,v,-1)[...,::9],3); y,x=np.mgrid[:h,:v]; A=np.stack([np.ones(h*v),x.ravel()/v-.5,y.ravel()/h-.5],-1); L=b.mean(0).ravel()
    for i in (0,2):
        d=(b[i]-b[1]).ravel(); k=(L<np.percentile(L,75))
        for _ in range(6): q=np.linalg.lstsq(A[k],d[k],rcond=None)[0]; e=d-A@q; k=(L<np.percentile(L,75))&(abs(e)<2*1.4826*np.median(abs(e[k])))
        print('colour tilt removed, channel',i,q.round(3)); H,W=c.shape[1:]; c[i]-=(q[0]+q[1]*(np.arange(W)/W-.5)[None]+q[2]*(np.arange(H)/H-.5)[:,None]).astype('f4')
    return c
raw=R('0_linear')*wb-less; stars=(full*wb-less).clip(0); less=flatten(less); hot=np.clip(3*gaussian_filter((full.max(0)>45000).astype('f4'),2),0,1)
# StarXTerminator takes the compact knots of HH 2 and HH 1 for stars: move their light back to the nebula layer
if not o.plain:
    for r0,d0 in [(84.10421, -6.78845), (84.08688, -6.76127)]:
        x,y=[float(v)-m for v in w.all_world2pix(r0,d0,0)]; i,j=int(y)-20,int(x)-20; Y,X=np.mgrid[i:i+41,j:j+41]; k=np.clip((11-np.hypot(X-x,Y-y))/3,0,1).astype('f4'); b=np.s_[:,i:i+41,j:j+41]; less[b]+=k*stars[b]; stars[b]*=1-k; raw[b]*=1-k
if o.patch_limit and not o.plain:
    from scipy.ndimage import zoom,median_filter
    n=16; h,v=-(-less.shape[1]//n),-(-less.shape[2]//n); pad=np.pad(less,((0,0),(0,h*n-less.shape[1]),(0,v*n-less.shape[2])),mode='edge')
    b=np.median(pad.reshape(3,h,n,v,n).transpose(0,1,3,2,4).reshape(3,h,v,-1),3); S=np.stack([zoom(gaussian_filter(median_filter(q,9),5),n,order=1,grid_mode=True,mode='nearest')[:less.shape[1],:less.shape[2]] for q in b]).astype('f4')   # the sky on scales above ~6 arcmin
    d=less-S; e=abs(gaussian_filter(d.mean(0),5)); yy,xx=np.ogrid[:less.shape[1],:less.shape[2]]; near=np.exp(-(((xx-3150)/900)**2+((yy-1650)/900)**2)**2).astype('f4')   # around NGC 1999 the patches match infrared dust (check_dust.py): keep most of them
    lim=o.patch_limit; keep=gaussian_filter(np.maximum(np.clip((e-lim)/(1.5*lim),0,1),np.maximum(.85*near,o.patch_keep)),4); faint=S.mean(0)<3; d=np.where(faint&(d<-.3),-.3,d)
    less=S+d*keep; print('fraction of the picture where faint small-scale patches were faded: %.0f%%'%(100*(keep<.8).mean()))
if o.grain and not o.plain:
    g=(R('1_sharp')-R('2_denoised'))*wb; g=.7*g.mean(0)+.3*g; g*=1-np.clip(gaussian_filter(maximum_filter(stars.mean(0),9),2)/12-.5,0,1)   # around bright stars this difference is left-over star light, not grain
    less+=o.grain*g.clip(-1.5,1.5)   # mostly grey grain, little colour speckle
def stretch(c,soft,top,sat,blur,floor,white=0,colour=None):
    L=c.mean(0); C=np.stack([gaussian_filter(q,blur) for q in (c if colour is None else colour)]); M=C.mean(0); r=(1+((C+floor)/(M+floor).clip(floor/2)-1)*sat*(1-white)).clip(0,3); return np.arcsinh(L.clip(-.5*soft)/soft)/np.arcsinh(top/soft)*r
def star_layer(c,raw,hot):
    """One steady colour per star. The telescope blurs blue light into a ring 6-17 pixels from bright stars, so brightness follows green only and the colour comes from the whole star."""
    near=np.stack([gaussian_filter(q,4) for q in raw]); wide=np.stack([gaussian_filter(q*(1-hot),12) for q in c]); k=np.clip(np.log10(wide.mean(0).clip(1e-3)/8)/1.2,0,1); C=(1-k)*(near+3).clip(1)+k*(wide+3).clip(1)
    C=np.stack([np.clip(C[0]/C[1],.72,3),np.ones_like(k),np.clip(C[2]/C[1],.2,1.5)]); p=(np.minimum(C[0],C[2])-1).clip(0); C[0]-=p; C[2]-=p; C/=C.mean(0); s=np.arcsinh(c[1].clip(0)/o.star_soft)/np.arcsinh(60000/o.star_soft)
    w=np.clip((s-.55)/.4,0,1); w=w*w*(3-2*w); w=np.maximum(w,gaussian_filter(hot,2)); return s*(1+(C-1)*1.1*(1-w))
if o.green_limit and not o.plain:
    C=np.stack([gaussian_filter(q,6) for q in less]); x=(C[1]-(C[0]+C[2])/2).clip(0)/(1+(C.mean(0).clip(0)/15)**2)*o.green_limit; less[1]-=x; less+=x/3
    C=np.stack([gaussian_filter(q,6) for q in less]); x=(C[1]-C[0]).clip(0)/(1+(C.mean(0).clip(0)/4)**2)*o.green_limit; less[0]+=.67*x; less[1]-=.33*x; less[2]-=.34*x   # teal comes from too little red: bring red up to green; blue dust stays blue
    # same brightness, no green tint; the bright nebula is untouched
if o.shadow_lift and not o.plain:
    L=less.mean(0); N=.5*(L+np.sqrt(L*L+o.shadow_lift**2)); less+=N-L   # smooth floor in place of a cut to black
A=o.black+(1-o.black)*stretch(less,o.soft,o.top,o.saturation*(1+(0 if o.plain else o.faint_colour)/(1+(gaussian_filter(less.mean(0),6).clip(0)/3)**2)),1.5 if o.colour_floor>=3 else 6,o.colour_floor); 
if o.structure and not o.plain:
    L=A.mean(0); d=gaussian_filter(L,3)-gaussian_filter(L,60); d=.06*np.tanh(d*o.structure/.06); A*=((L+d).clip(.2*L)/L.clip(1e-3))   # same colours, more local contrast; limited so that bright edges get no halos
S=stretch(stars,o.star_soft,60000,1.1,4,3,hot,raw) if o.plain else star_layer(stars,raw,hot)   # star colours from the unsharpened stack
if o.plain:   # stars are still in this image: fade overexposed cores to white and use one smooth colour near them
    k=np.maximum(A.max(0),1); f=np.clip((gaussian_filter(less.mean(0),2)-40)/150,0,1); f[:500]*=np.clip((gaussian_filter(less.mean(0)[:500],2)-1.3*gaussian_filter(less.mean(0)[:500],12))/40,0,1)
    L=A.mean(0).clip(0,1); C=np.stack([gaussian_filter(q,5) for q in less]); r=1+(C/C.mean(0).clip(1)-1)*.6*(1-hot); A=(1-f)*(A/k)+f*(1-(1-L)**1.5)*r.clip(0,1.6)/np.maximum(r.clip(0,1.6).max(0),1)
if o.halpha:
    h=np.nan_to_num(fits.getdata(D+'halpha_clean.fits')); g=o.halpha*np.arcsinh((h-o.halpha_zero).clip(0)/150)/np.arcsinh(3000/150)/(1+(gaussian_filter(less.mean(0),4).clip(0)/2.5)**2)   # the bright nebula keeps its own colours
    A=A/np.maximum(A.max(0),1); A=1-(1-A.clip(0,1))*(1-np.array([1,.22,.28],'f4')[:,None,None]*g.clip(0,1)); t+='_halpha'
for q in (A,S): q/=np.maximum(q.max(0),1)
if o.halpha: A,S=A[:,:2400,:4690],S[:,:2400,:4690]
rgb=(1-(1-A.clip(0,1))*(1-S.clip(0,1))).transpose(1,2,0); k=rgb.max(2,keepdims=True).clip(1e-4,1); rgb*=k**(o.brightness-1); e=(rgb*255+.5+np.random.default_rng(0).normal(0,.8,rgb.shape[:2])[...,None]).clip(0,255).astype('u1');   # fine grain against banding
TRIM=60; rgb=rgb[TRIM:-TRIM,TRIM:-TRIM]; e=e[TRIM:-TRIM,TRIM:-TRIM]; m+=TRIM   # ragged border where fewer frames overlap
t+='_plain'*o.plain; P='plots/ngc1999%s_'%t; Image.fromarray(e).save(P+'full.png'); tifffile.imwrite('ngc1999%s_full_16bit.tif'%t,(rgb*65535).astype('u2'),photometric='rgb')
for n,r,d,hw,hh in (('closeup',84.106,-6.716,600,400),('orion_nebula',83.82,-5.39,1200,800)):
    x,y=[int(v)-m for v in w.all_world2pix(r,d,0)]; print(n,'at pixel',x,y); x=min(max(x,hw),e.shape[1]-hw); y=min(max(y,hh),e.shape[0]-hh); q=Image.fromarray(e[y-hh:y+hh,x-hw:x+hw]); q.resize((2400,1600),Image.LANCZOS).save(P+n+'.png')
