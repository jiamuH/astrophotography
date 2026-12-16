"""Does the flat fit the frames? Background (green, 64-px block medians, stars and galaxies rejected) of calibrated single frames against distance
from the frame centre, averaged per night; a tilt (plane) is removed first, since sky gradients are not the flat's fault.
Usage: python3 pipeline/check_flat_match.py "TARGET" [--per-night N] [--flat FILE]   (FILE overrides the flat the index chooses)"""
import sys,os,argparse,numpy as np; from astropy.io import fits
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from pipeline.stack import find,frames; from pipeline import calibration as cal
ap=argparse.ArgumentParser(); ap.add_argument('target'); ap.add_argument('--per-night',type=int,default=6); ap.add_argument('--flat'); o=ap.parse_args()
F,H=frames(find(o.target)); nights=sorted({H[f]['DATE-OBS'][:10] for f in F}); n=64; R=None
for d in nights:
    G=[f for f in F if H[f]['DATE-OBS'][:10]==d]; G=G[::max(len(G)//o.per_night,1)][:o.per_night]; P=[]
    for f in G:
        c=cal.choose(H[f]);
        if o.flat: c['flat']=o.flat
        sub,flat,_=cal.load_masters(c); r=(fits.getdata(f).astype('f4')-sub)/flat; g=(r[0::2,1::2]+r[1::2,0::2])/2
        h,w=g.shape[0]//n,g.shape[1]//n; b=np.median(g[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h,w,-1)[:,:,::5],2)
        y,x=np.mgrid[:h,:w]; A=np.column_stack([np.ones(b.size),x.ravel(),y.ravel()]); k=np.ones(b.size,bool)
        for _ in range(6): p=np.linalg.lstsq(A[k],b.ravel()[k],rcond=None)[0]; res=b.ravel()-A@p; s=1.4826*np.median(abs(res[k])); k=abs(res)<3*s
        res[~k]=np.nan; P.append(res.reshape(h,w)/p[0]*100)     # percent of the sky level
    m=np.nanmedian(P,0); h,w=m.shape; y,x=np.mgrid[:h,:w]; rr=np.hypot((x-(w-1)/2)/((w-1)/2),(y-(h-1)/2)/((w-1)/2))
    edges=np.linspace(0,np.nanmax(rr),9); prof=[np.nanmedian(m[(rr>=a)&(rr<b)]) for a,b in zip(edges,edges[1:])]
    print('%s (%d frames, flat %s): background minus tilt [%% of sky] from centre to corner: %s'%(d,len(G),os.path.basename(c['flat']),' '.join('%+.2f'%v for v in prof)))
