"""Combine panel stacks into one mosaic on a common sky grid (north up, east left, the panels' pixel scale).
  python3 -m pipeline.mosaic virgo        every <ROOT>/virgo/<panel>/<panel>_stack.fits -> virgo/virgo_mosaic.fits and virgo/virgo_mosaic_hours.fits
Make the panels first with python3 -m pipeline.stack TARGET --mosaic virgo (one call per panel).
Each panel: sky<->pixel map from Gaia (pipeline.astrometry, solved once and saved in the panel folder); resampled onto the mosaic grid
(cubic spline). Panels are added deepest first (lowest noise); each later panel's brightness scale, sky offset and sky tilt (per colour) are
fitted to the mosaic built so far in their overlap, so the deepest panel sets the brightness and sky level. Panels are combined weighted by
1/noise^2, and each panel's weight tapers to zero over --feather pixels at its edge, so seams do not show.
Check: aperture photometry of Gaia stars in each overlap, every panel measured separately after matching (printed).
Options: --test (use the *_stack_test.fits panels), --feather (default 300 px), --rows (rows resampled at a time)."""
import os,glob,argparse,numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates,spline_filter,distance_transform_edt
from . import ROOT
from .astrometry import solve,load,plane,unplane,gaia

def noise_of(g):
    return 1.4826*np.nanmedian(abs(np.diff(g[::5,::5],axis=1)))/2**.5

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); a=ap.add_argument
    a('name'); a('--test',action='store_true'); a('--feather',type=float,default=300.); a('--rows',type=int,default=800); o=ap.parse_args()
    folder=os.path.join(ROOT,o.name); tail='_stack_test.fits' if o.test else '_stack.fits'
    P=sorted(p for p in glob.glob(os.path.join(folder,'*','*'+tail)) if o.test or not p.endswith('_test.fits')); assert P,'no panels in '+folder
    pan=[]
    for p in P:
        if not os.path.exists(os.path.join(os.path.dirname(p),'astrometry.npz')): solve(p)
        h=fits.getheader(p); d=fits.getdata(p).astype('f4'); topix,tosky=load(p); Hp,Wp=d.shape[1:]
        pan.append(dict(path=p,name=os.path.basename(os.path.dirname(p)),h=h,d=d,topix=topix,tosky=tosky,W=Wp,H=Hp,noise=noise_of(d[1]),hours=h.get('EXPTIME',0)/3600))
        print('%-20s %d frames, %.1f h, noise %.2f'%(pan[-1]['name'],h.get('NCOMBINE',0),pan[-1]['hours'],pan[-1]['noise']),flush=True)
    scale=pan[0]['h'].get('XPIXSZ',3.76)*1e-3/pan[0]['h'].get('FOCALLEN',374)*57.29578      # degrees per pixel
    # mosaic grid: gnomonic about the mean panel centre
    C=[q['tosky'](q['W']/2,q['H']/2) for q in pan]; v=np.mean([[np.cos(np.radians(d))*np.cos(np.radians(r)),np.cos(np.radians(d))*np.sin(np.radians(r)),np.sin(np.radians(d))] for (r,),(d,) in C],0)
    ra0=np.degrees(np.arctan2(v[1],v[0]))%360; de0=np.degrees(np.arcsin(v[2]/np.linalg.norm(v)))
    X=[]
    for q in pan:
        e=np.linspace(0,1,21); bx=np.r_[e*q['W'],np.full(21,q['W']),e*q['W'],np.zeros(21)]; by=np.r_[np.zeros(21),e*q['H'],np.full(21,q['H']),e*q['H']]
        u,w=plane(*q['tosky'](bx,by),ra0,de0); q['outline']=(-u/scale,w/scale); X.append(q['outline'])
    xmin=min(x.min() for x,_ in X)-5; xmax=max(x.max() for x,_ in X)+5; ymin=min(y.min() for _,y in X)-5; ymax=max(y.max() for _,y in X)+5
    W,H=int(xmax-xmin),int(ymax-ymin); print('mosaic %d x %d px (%.2f x %.2f deg) centred on RA %.4f Dec %+.4f'%(W,H,W*scale,H*scale,ra0,de0),flush=True)
    top=np.zeros((3,H,W),'f4'); wsum=np.zeros((H,W),'f4'); hours=np.zeros((H,W),'f4')
    pix2sky=lambda xx,yy:unplane(-(xx+xmin)*scale,(yy+ymin)*scale,ra0,de0)
    pan.sort(key=lambda q:q['noise'])
    for i,q in enumerate(pan):
        d=q['d']; good=np.isfinite(d).all(0); edge=np.minimum(distance_transform_edt(good)/o.feather,1).astype('f4')
        S=[spline_filter(np.where(good,d[c],np.nanmedian(d[c])).astype('f8')) for c in range(3)]
        x,y=q['outline']
        x0,x1=int(max(x.min()-xmin-2,0)),int(min(x.max()-xmin+3,W)); y0,y1=int(max(y.min()-ymin-2,0)),int(min(y.max()-ymin+3,H))
        R=np.zeros((3,y1-y0,x1-x0),'f4'); E=np.zeros((y1-y0,x1-x0),'f4')
        for r0 in range(y0,y1,o.rows):
            r1=min(r0+o.rows,y1); yy,xx=np.mgrid[r0:r1,x0:x1]; px,py=q['topix'](*pix2sky(xx.ravel().astype('f8'),yy.ravel().astype('f8')))
            px=px.reshape(yy.shape); py=py.reshape(yy.shape); inside=(px>=2)&(px<=q['W']-3)&(py>=2)&(py<=q['H']-3)
            e=map_coordinates(edge,[py,px],order=1,cval=0.)*inside; E[r0-y0:r1-y0]=e
            for c in range(3): R[c,r0-y0:r1-y0]=np.where(e>0,map_coordinates(S[c],[py,px],order=3,prefilter=False,cval=0.),0)
        sl=(slice(y0,y1),slice(x0,x1)); n=q['noise']
        if i>0:     # match to the mosaic so far: panel = a*mosaic + b + c*x + d*y, per colour, where both are well inside
            ov=(wsum[sl]>0)&(E>.5); k=np.where(ov.ravel())[0][::7]
            if len(k)<1000: print('%s: overlap too small to match (%d px), added unmatched'%(q['name'],len(k)))
            else:
                yy,xx=np.unravel_index(k,ov.shape); xs,ys=(xx-xx.mean())/W,(yy-yy.mean())/H; rep=[]
                for c in range(3):
                    m=(top[c][sl].ravel()[k]/wsum[sl].ravel()[k]); p_=R[c].ravel()[k]; A=np.column_stack([m,np.ones_like(m),xs,ys]); ok=np.isfinite(m)
                    for _ in range(8):
                        cf=np.linalg.lstsq(A[ok],p_[ok],rcond=None)[0]; res=p_-A@cf; s=1.4826*np.median(abs(res[ok])); ok=abs(res)<3*s
                    R[c]=np.where(E>0,(R[c]-cf[1]-cf[2]*((np.arange(x1-x0)[None]-xx.mean())/W)-cf[3]*((np.arange(y1-y0)[:,None]-yy.mean())/H))/cf[0],0)
                    rep.append('scale %.3f offset %+.1f'%(cf[0],cf[1]))
                    if c==1: n=q['noise']/cf[0]
                print('%s matched in %d overlap pixels: %s (red, green, blue)'%(q['name'],ov.sum(),'; '.join(rep)),flush=True)
        wt=E/n**2; top[(slice(None),)+sl]+=R*wt; wsum[sl]+=wt; hours[sl]+=(E>0)*q['hours']; q.update(R=R,E=E,sl=sl)
    img=np.where(wsum>0,top/np.maximum(wsum,1e-30),np.nan).astype('f4')
    h=fits.Header(); h['CTYPE1'],h['CTYPE2']='RA---TAN','DEC--TAN'; h['CRVAL1'],h['CRVAL2']=ra0,de0; h['CRPIX1'],h['CRPIX2']=-xmin+1,-ymin+1
    h['CDELT1'],h['CDELT2']=-scale,scale; h['NPANELS']=len(pan)
    for q in pan: h.add_history('%s: %s, %.1f h'%(q['name'],os.path.basename(q['path']),q['hours']))
    out=os.path.join(folder,o.name+('_mosaic_test' if o.test else '_mosaic')); fits.writeto(out+'.fits',img,h,overwrite=True); fits.writeto(out+'_hours.fits',hours,h,overwrite=True)
    print('saved %s.fits and %s_hours.fits (exposure hours per pixel, %.1f h at most)'%(out,out,hours.max()),flush=True)
    # independent check: aperture photometry of Gaia stars in each overlap, each matched panel on its own
    G=gaia(ra0,de0,np.hypot(W,H)/2*scale*1.05,13,os.path.join(folder,'gaia_mosaic.csv')); gx,gy=plane(G[:,0],G[:,1],ra0,de0); gx=-gx/scale-xmin; gy=gy/scale-ymin
    Y,Xg=np.mgrid[-8:9,-8:9]; rr=np.hypot(Y,Xg)
    def flux(q,x,y):
        y0,x0=q['sl'][0].start,q['sl'][1].start; xi,yi=int(round(x))-x0,int(round(y))-y0
        if not (8<=xi<q['E'].shape[1]-8 and 8<=yi<q['E'].shape[0]-8) or q['E'][yi-8:yi+9,xi-8:xi+9].min()<.5: return None
        t=q['R'][1][yi-8:yi+9,xi-8:xi+9]; return (t[rr<=5]-np.median(t[(rr>6)&(rr<=8)])).sum()
    for i in range(len(pan)):
        for j in range(i+1,len(pan)):
            f=[(flux(pan[i],x,y),flux(pan[j],x,y)) for x,y,m in zip(gx,gy,G[:,2]) if 10<m<13]; f=np.array([a for a in f if a[0] and a[1] and a[0]>0 and a[1]>0])
            if len(f)>=5: print('check, %s against %s: %d shared Gaia stars, flux ratio %.3f (spread %.3f)'%(pan[j]['name'],pan[i]['name'],len(f),np.median(f[:,1]/f[:,0]),1.4826*np.median(abs(f[:,1]/f[:,0]-np.median(f[:,1]/f[:,0])))))

if __name__=='__main__': main()
