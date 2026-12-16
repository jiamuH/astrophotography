"""Find new or changed point sources (supernovae, variable stars, asteroids) by subtracting a reference stack from a new stack on the same pixel grid.
  python3 -m pipeline.difference NEW.fits REFERENCE.fits --label LABEL [--astrometry STACK] [--galaxies pgc.tsv] [--grid 3] [--snr 5]
Both stacks must share one pixel grid: stack the new frames with pipeline.stack --reference <the reference stack's REFFRAME>.
Steps (on the sum of red, green and blue):
 1. a convolution kernel (9 x 9 pixels plus a constant) is fitted by least squares on isolated unsaturated stars, separately in each cell of a
    --grid x --grid layout (star shapes change across the field); the sharper stack is convolved with it so both match in shape and brightness;
    the cell results are blended with smooth weights;
 2. difference = new - reference (after matching), smooth sky difference removed;
 3. filtered with a Gaussian of the star width; signal-to-noise from the local scatter of the filtered difference (32-px blocks);
 4. peaks above --snr are candidates. Flagged: near saturated stars or empty pixels, a negative peak beside a positive one (left-over of a
    badly matched star), a star already present in the reference (variable star), within 100 px of the edge.
Magnitudes: zero point from Gaia G of reference stars (aperture 6 px) -> approximate G; the 5-sigma limit of the difference is printed.
Output: <folder of NEW>/<label>_candidates.csv, <folder>/plots/<label>_candidates.png (new, reference matched, difference for the best 24)
and <label>_difference.fits (difference and signal-to-noise planes)."""
import os,sys,csv,argparse,numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter,maximum_filter,minimum_filter,binary_dilation,zoom
from scipy.signal import fftconvolve
from .core import detect,blocks,smooth
from .astrometry import load,gaia

def kernel(src,dst,stars,h=4,R=10):
    """Least-squares kernel K (and constant) with K * src ~ dst on stamps around the stars; stars with large residuals rejected."""
    A=[];B=[];idx=[]
    for n,(x,y) in enumerate(stars):
        x,y=int(round(x)),int(round(y)); t=dst[y-R:y+R+1,x-R:x+R+1]
        cols=[src[y-R-dy:y+R+1-dy,x-R-dx:x+R+1-dx].ravel() for dy in range(-h,h+1) for dx in range(-h,h+1)]
        A.append(np.column_stack(cols+[np.ones(t.size)])); B.append(t.ravel()); idx.append(np.full(t.size,n))
    A=np.vstack(A); B=np.concatenate(B); idx=np.concatenate(idx); keep=np.ones(len(stars),bool)
    for _ in range(4):
        m=keep[idx]; c=np.linalg.lstsq(A[m],B[m],rcond=None)[0]; res=B-A@c; rs=np.array([np.sqrt(np.mean(res[idx==n]**2)) for n in range(len(stars))])
        keep=rs<3*np.median(rs[keep])
    return c[:-1].reshape(2*h+1,2*h+1),c[-1],keep.sum(),float(np.median(rs[keep]))

def run():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); a=ap.add_argument
    a('new'); a('reference'); a('--label',required=True); a('--astrometry'); a('--galaxies'); a('--grid',type=int,default=3); a('--snr',type=float,default=5.); a('--show',type=int,default=24); a('--inject',type=int,default=0); a('--seed',type=int,default=1); o=ap.parse_args()
    N=fits.getdata(o.new).astype('f4').sum(0); Rf=fits.getdata(o.reference).astype('f4').sum(0); H,W=N.shape; bad=~np.isfinite(N)|~np.isfinite(Rf)
    sat=binary_dilation((np.nan_to_num(fits.getdata(o.new).astype('f4')).max(0)>45000)|(np.nan_to_num(fits.getdata(o.reference).astype('f4')).max(0)>45000),iterations=12)
    N=np.where(bad,0,N); Rf=np.where(bad,0,Rf); N-=np.median(N[~bad]); Rf-=np.median(Rf[~bad])
    # star widths decide which stack is convolved
    S=detect(Rf,600); S=S[(S[:,0]>150)&(S[:,0]<W-150)&(S[:,1]>150)&(S[:,1]<H-150)]
    S=S[[not sat[int(y),int(x)] and not bad[int(y)-12:int(y)+13,int(x)-12:int(x)+13].any() for x,y,_ in S]]
    d=np.hypot(*(S[:,None,:2]-S[None,:,:2]).transpose(2,0,1)); np.fill_diagonal(d,99); S=S[d.min(1)>20]
    Y,X=np.mgrid[-8:9,-8:9]
    def width(img):
        w=[]
        for x,y,_ in S[:150]:
            x,y=int(round(x)),int(round(y)); t=img[y-8:y+9,x-8:x+9].clip(0); w.append(np.sqrt((t*(X**2+Y**2)).sum()/t.sum()/2))
        return np.median(w)
    wn,wr=width(N),width(Rf); conv_ref=wr<=wn; src,dst=(Rf,N) if conv_ref else (N,Rf)
    print('%d isolated stars; star width (Gaussian sigma) new %.2f px, reference %.2f px: the %s is convolved'%(len(S),wn,wr,'reference' if conv_ref else 'new stack'),flush=True)
    # zero point from Gaia
    folder=os.path.dirname(os.path.abspath(o.new)); topix,tosky=load(o.astrometry or o.reference); ast=os.path.dirname(os.path.abspath(o.astrometry or o.reference))
    gg=np.array([[float(v) for v in r] for r in list(csv.reader(open(os.path.join(ast,'gaia_bright.csv'))))[1:]]); gx,gy=topix(gg[:,0],gg[:,1]); rr=np.hypot(Y,X); zp=[]
    for x,y,m in zip(gx,gy,gg[:,2]):
        x,y=int(round(x)),int(round(y))
        if 150<x<W-150 and 150<y<H-150 and not sat[y,x] and 10<m<13: zp.append(m+2.5*np.log10(Rf[y-8:y+9,x-8:x+9][rr<=6].sum()))
    nzp=len(zp); zp=np.median(zp)
    pg=[]
    if o.galaxies and os.path.exists(o.galaxies):
        for l in open(o.galaxies):
            p=l.rstrip('\n').split('\t')
            if l[:1]!='#' and p[0].strip().isdigit() and p[4].strip(): pg.append((p[0].strip(),float(p[1]),float(p[2]),10**float(p[4])/10,' '.join(p[7].split()[:1])))
    fakes=[]
    if o.inject:   # artificial stars (the new stack's own average star shape) half on the largest galaxies, half on random sky
        rng=np.random.default_rng(o.seed); P=np.zeros((17,17))
        for x,y,_ in S[:100]:
            x,y=int(round(x)),int(round(y)); t=N[y-8:y+9,x-8:x+9]-np.median(N[y-20:y+21,x-20:x+21]); P+=t/t[rr<=6].sum()
        P/=len(S[:100]); big=sorted(pg,key=lambda g:-g[3])[:6]; c0_=topix(*tosky(W/2,H/2)); c1_=topix(float(tosky(W/2,H/2)[0][0]),float(tosky(W/2,H/2)[1][0])+.1); scale=float(np.hypot(*(c1_-c0_)[:,0]))/6    # pixels per arcmin
        for n_ in range(o.inject):
            m=rng.uniform(15,18.5)
            if n_%2==0 and big:
                g=big[n_//2%len(big)]; gx0,gy0=topix(g[1],g[2])[:,0]; a_=rng.uniform(0,2*np.pi); rad=rng.uniform(.1,.6)*g[3]/2*scale; x,y=int(gx0+rad*np.cos(a_)),int(gy0+rad*np.sin(a_)); where='galaxy'
            else: x,y=int(rng.uniform(200,W-200)),int(rng.uniform(200,H-200)); where='sky'
            if not(20<x<W-20 and 20<y<H-20) or sat[y,x] or bad[y-10:y+11,x-10:x+11].any(): continue
            N[y-8:y+9,x-8:x+9]+=(P*10**(-.4*(m-zp))).astype('f4'); fakes.append((x,y,m,where))
        print('%d artificial stars added to the new stack (G 15 to 18.5)'%len(fakes),flush=True)
    # kernels per grid cell, blended with smooth weights
    G=o.grid; cx=(np.arange(G)+.5)*W/G; cy=(np.arange(G)+.5)*H/G; M=np.zeros_like(src); wsum=np.zeros_like(src)
    yy=np.arange(H)[:,None]; xx=np.arange(W)[None,:]
    for i in range(G):
        for j in range(G):
            k=(abs(S[:,0]-cx[j])<W/G)&(abs(S[:,1]-cy[i])<H/G)       # stars within one cell width of the cell centre
            K,c0,n,rs=kernel(src,dst,S[k,:2][:120]); wt=(np.exp(-.5*((xx-cx[j])/(W/G*.5))**2)*np.exp(-.5*((yy-cy[i])/(H/G*.5))**2)).astype('f4')
            M+=wt*(fftconvolve(src,K,mode='same').astype('f4')+c0); wsum+=wt
            print('  cell %d,%d: %d stars used, kernel sum (brightness ratio) %.3f, star residual %.1f'%(i,j,n,K.sum(),rs),flush=True)
    M/=wsum
    D=(dst-M) if not conv_ref else (N-M); D=D if conv_ref else -D        # positive = brighter in the new stack
    newm,refm=(N,M) if conv_ref else (M,Rf)
    D-=smooth(blocks(np.where(bad|sat,np.nan,D),48),D.shape,48,2)
    # matched filter and local noise
    sg=min(wn,wr) if not conv_ref else wn; F=gaussian_filter(D,max(sg,1.)); F[bad|sat]=np.nan
    n=32; h,w=H//n,W//n; B=F[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h,w,-1); noise=1.4826*np.nanmedian(abs(B-np.nanmedian(B,2,keepdims=True)),2)
    noise=np.nan_to_num(noise,nan=np.nanmedian(noise)); noise=np.pad(zoom(noise,n,order=1),((0,H-h*n),(0,W-w*n)),mode='edge')[:H,:W]; SN=F/noise
    psf_sum=2*np.pi*max(sg,1.)**2; lim=zp-2.5*np.log10(5*np.nanmedian(noise)*psf_sum*2)   # flux of a point source giving filtered S/N 5 (approximate)
    print('zero point from %d Gaia stars (G 10-13); 5-sigma limit of the difference about G %.1f in quiet sky'%(nzp,lim),flush=True)
    # candidates
    pk=(np.nan_to_num(SN)==maximum_filter(np.nan_to_num(SN),9))&(SN>o.snr); ys,xs=np.where(pk); k=(xs>=20)&(xs<W-20)&(ys>=20)&(ys<H-20); ys,xs=ys[k],xs[k]; C=[]; near_bad=binary_dilation(sat|bad,iterations=6); print('%d peaks above S/N %g'%(len(xs),o.snr),flush=True)
    ring=np.hypot(*np.mgrid[-14:15,-14:15])
    for x,y in zip(xs,ys):
        ra,de=tosky(x,y); ra,de=float(ra[0]),float(de[0]); flux=D[y-8:y+9,x-8:x+9][rr<=6].sum()
        neg=np.nanmin(SN[max(y-5,0):y+6,max(x-5,0):x+6]); st=gaussian_filter(Rf[y-14:y+15,x-14:x+15],max(sg,1.)); ref_pt=st[14,14]-np.median(st[(ring>=8)&(ring<=14)]); ref_noise=np.nanmedian(noise)   # point source in the reference: light above its surroundings, so galaxy light does not count
        flags=[]
        if x<100 or x>W-100 or y<100 or y>H-100: flags.append('edge')
        if near_bad[y,x]: flags.append('saturated or empty nearby')
        if neg<-.5*SN[y,x]: flags.append('positive-negative pair')
        if ref_pt>max(5*ref_noise,.5*F[y,x]): flags.append('star in reference')
        gal=''
        if pg:
            dd=[(np.hypot((g[1]-ra)*np.cos(np.radians(de)),g[2]-de)*60/(g[3]/2),g) for g in pg]; q,g=min(dd)
            if q<1.5: gal='%s (%.1f of its radius)'%(g[4] or 'PGC'+g[0],q)
        C.append(dict(x=int(x),y=int(y),ra=round(ra,5),dec=round(de,5),snr=round(float(SN[y,x]),1),mag=round(zp-2.5*np.log10(flux),2) if flux>0 else '',galaxy=gal,flags='; '.join(flags)))
    if fakes:
        got=[]
        for x,y,m,where in fakes:
            hit=[c for c in C if abs(c['x']-x)<=3 and abs(c['y']-y)<=3]; got.append((m,where,'found' if hit and not hit[0]['flags'] else ('flagged: '+hit[0]['flags'] if hit else 'missed')))
        for where in ('galaxy','sky'):
            for lo in (15,16,17,18):
                q=[g for g in got if g[1]==where and lo<=g[0]<lo+1 if True]
                if q: print('artificial stars on %-6s G %d-%d: %2d of %2d found unflagged; %s'%(where,lo,lo+1,sum(g[2]=='found' for g in q),len(q),'; '.join(sorted({g[2] for g in q if g[2]!='found'}))))
        C=[c for c in C if not any(abs(c['x']-x)<=3 and abs(c['y']-y)<=3 for x,y,_,_ in fakes)]
    C.sort(key=lambda c:(c['flags']!='',-c['snr'])); fn=os.path.join(folder,o.label+'_candidates.csv')
    with open(fn,'w',newline='') as f: w=csv.DictWriter(f,list(C[0]) if C else ['x']); w.writeheader(); w.writerows(C)
    clean=[c for c in C if not c['flags']]; print('%d peaks above S/N %g, %d without flags; saved %s'%(len(C),o.snr,len(clean),fn))
    for c in clean[:15]: print('  x %5d y %5d  RA %.5f Dec %+.5f  S/N %5.1f  G about %s  %s'%(c['x'],c['y'],c['ra'],c['dec'],c['snr'],c['mag'],c['galaxy']))
    fits.writeto(os.path.join(folder,o.label+'_difference.fits'),np.stack([D,SN]).astype('f4'),overwrite=True)
    # stamps
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.size':14}); show=(clean+[c for c in C if c['flags']])[:o.show]
    if show:
        rows=len(show); fig,ax=plt.subplots(rows,3,figsize=(6,2*rows)); ax=np.atleast_2d(ax)
        for r_,c in enumerate(show):
            x,y=c['x'],c['y']; s=np.nanmedian(noise)*3
            for k,(img,t) in enumerate(((newm,'new'),(refm,'reference'),(D,'difference'))):
                st=img[max(y-25,0):y+26,max(x-25,0):x+26]; v=ax[r_,k]; v.imshow(np.arcsinh(st/s) if k<2 else st,cmap='gray',origin='upper',vmin=(-1 if k<2 else -5*s),vmax=(np.arcsinh(st.max()/s) if k<2 else 5*s)); v.set_xticks([]); v.set_yticks([])
                if r_==0: v.set_title(r'$\rm %s$'%t,fontsize=14)
            ax[r_,0].set_ylabel(r'$\rm S/N~%.0f$'%c['snr']+('\n'+r'$\rm flagged$' if c['flags'] else ''),fontsize=11)
        os.makedirs(os.path.join(folder,'plots'),exist_ok=True); plt.subplots_adjust(left=.12,right=.99,top=.97,bottom=.01,wspace=.03,hspace=.06); pn=os.path.join(folder,'plots',o.label+'_candidates.png'); fig.savefig(pn,dpi=200); print('saved',pn)
if __name__=='__main__': run()
