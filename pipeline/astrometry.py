"""Sky position <-> stack pixel map for any stack, from Gaia DR3 stars (ESA archive): no plate solver needed.
  python3 -m pipeline.astrometry m96/m96_stack.fits      solve, save <stack folder>/astrometry.npz and gaia_bright.csv, print the residual
In code: from pipeline.astrometry import load; topix,tosky=load('m96/m96_stack.fits'); x,y=topix(ra,dec)
Method: stars detected in the stack's green plane; Gaia stars (G < 13) around the header pointing projected onto the sky plane at the
pixel scale from FOCALLEN and XPIXSZ; every rotation (0.5 degree steps, both mirror orientations) tried, and the one where most star
pairs share one offset kept; then a cubic map is fitted to the matched stars with outliers rejected (both directions), and stars are matched again with that map
(five rounds), so the fit covers the whole frame and not only where the first guess (a pure rotation) was close."""
import os,sys,csv,urllib.request,urllib.parse,numpy as np
from astropy.io import fits
from .core import detect
def gaia(ra,de,r,gmax,fn):
    if not os.path.exists(fn):
        q='SELECT ra,dec,phot_g_mean_mag FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE(%.5f,%.5f,%.3f)) AND phot_g_mean_mag<%g'%(ra,de,r,gmax)
        t=urllib.request.urlopen('https://gea.esac.esa.int/tap-server/tap/sync',urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q)).encode(),timeout=120).read().decode()
        open(fn,'w').write(t)
    return np.array([[float(v) for v in r] for r in list(csv.reader(open(fn)))[1:]])
def plane(ra,de,ra0,de0):
    """Gnomonic projection, degrees on the sky plane."""
    ra,de,a,d=map(np.radians,(ra,de,ra0,de0)); q=np.sin(d)*np.sin(de)+np.cos(d)*np.cos(de)*np.cos(ra-a)
    return np.degrees(np.cos(de)*np.sin(ra-a)/q),np.degrees((np.cos(d)*np.sin(de)-np.sin(d)*np.cos(de)*np.cos(ra-a))/q)
def unplane(u,v,ra0,de0):
    """Inverse of plane()."""
    x,y,a,d=np.radians(u),np.radians(v),np.radians(ra0),np.radians(de0); r=np.maximum(np.hypot(x,y),1e-12); c=np.arctan(r)
    de=np.arcsin(np.cos(c)*np.sin(d)+y*np.sin(c)*np.cos(d)/r); ra=a+np.arctan2(x*np.sin(c),r*np.cos(d)*np.cos(c)-y*np.sin(d)*np.sin(c))
    return np.degrees(ra)%360,np.degrees(de)
T=lambda u,v:np.column_stack([np.ravel(u)**i*np.ravel(v)**j for i in range(4) for j in range(4-i)])
def solve(stack):
    h=fits.getheader(stack); g=np.nan_to_num(fits.getdata(stack)[1].astype('f4')); g-=np.median(g); H,W=g.shape; ra0,de0=h['RA'],h['DEC']
    scale=h.get('XPIXSZ',3.76)*1e-3/h.get('FOCALLEN',374)*57.29578        # degrees per pixel
    S=detect(g,400); folder=os.path.dirname(os.path.abspath(stack)); G=gaia(ra0,de0,np.hypot(H,W)/2*scale*1.15,13,os.path.join(folder,'gaia_bright.csv'))
    u,v=plane(G[:,0],G[:,1],ra0,de0); o=np.argsort(G[:,2]); P=np.column_stack([u,v])[o[:350]]/scale; s=S[:150,:2]-[W/2,H/2]; best=(0,)
    for par in (1,-1):
        for th in np.radians(np.arange(0,360,.5)):
            c,si=np.cos(th),np.sin(th); Q=np.column_stack([c*P[:,0]-si*P[:,1],(si*P[:,0]+c*P[:,1])*par])
            d=(s[:,None]-Q[None]).reshape(-1,2); d=d[(abs(d)<1500).all(1)]; hst,a,b=np.histogram2d(d[:,0],d[:,1],bins=375,range=[[-1500,1500]]*2); j=np.unravel_index(hst.argmax(),hst.shape)
            if hst[j]>best[0]: best=(hst[j],par,th,a[j[0]]+4,b[j[1]]+4)
    n,par,th,dx,dy=best; c,si=np.cos(th),np.sin(th)
    U,V=plane(G[:,0],G[:,1],ra0,de0); Pall=np.column_stack([U,V])/scale; Q=np.column_stack([c*Pall[:,0]-si*Pall[:,1],(si*Pall[:,0]+c*Pall[:,1])*par])+[W/2+dx,H/2+dy]
    X=S[:,:2]
    for it in range(5):     # match, fit, and match again with the fitted map, so stars where the first guess is off get matched too
        if it: Q=T(U,V)@C
        D=np.hypot(*(S[:,None,:2]-Q[None]).transpose(2,0,1)); m=D.argmin(1); lim=6 if it==0 else 3; k=D.min(1)<lim; A=T(U[m],V[m])
        for _ in range(8):
            C=np.linalg.lstsq(A[k],X[k],rcond=None)[0]; r=np.hypot(*(A@C-X).T); k=(D.min(1)<lim)&(r<max(.3,3*np.median(r[k])))
    B=np.linalg.lstsq(T(X[k,0]/W-.5,X[k,1]/H-.5),np.column_stack([U[m],V[m]])[k],rcond=None)[0]
    back=np.hypot(*((T(X[k,0]/W-.5,X[k,1]/H-.5)@B)-np.column_stack([U[m],V[m]])[k]).T)/scale
    np.savez(os.path.join(folder,'astrometry.npz'),C=C,B=B,ra0=ra0,de0=de0,W=W,H=H)
    print('%s: %d of %d stars matched; rotation %.1f deg%s; residual sky->pixel %.2f px, pixel->sky %.2f px'%(os.path.basename(stack),k.sum(),len(S),np.degrees(th),', mirrored' if par<0 else '',np.median(r[k]),np.median(back)))
def load(stack):
    z=np.load(os.path.join(os.path.dirname(os.path.abspath(stack)),'astrometry.npz')); C,B,ra0,de0,W,H=z['C'],z['B'],float(z['ra0']),float(z['de0']),int(z['W']),int(z['H'])
    topix=lambda ra,de:(T(*plane(np.atleast_1d(ra),np.atleast_1d(de),ra0,de0))@C).T
    tosky=lambda x,y:unplane(*(T(np.atleast_1d(x)/W-.5,np.atleast_1d(y)/H-.5)@B).T,ra0,de0)
    return topix,tosky
if __name__=='__main__': solve(sys.argv[1])
