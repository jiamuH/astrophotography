"""Are the faint features in the RC-Astro picture present in the untouched stack? Median brightness in small boxes compared with empty-sky boxes."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS
L=fits.getdata('rcastro/0_linear.fits').astype('f4')*66000-500; w=WCS(fits.getheader('ngc1360_stack.fits'),naxis=2); N=fits.getdata('rcastro/2_denoised.fits').astype('f4')*66000-500; G=L.mean(0); D=N.mean(0)
def org(r,d): x,y=[int(v)-14 for v in w.all_world2pix(r,d,0)]; return max(x,450)-450,min(y,G.shape[0]-300)-300
k=2700/2353/3; med=lambda A,x,y,h:np.median(A[y-h:y+h+1,x-h:x+h+1])
rng=np.random.default_rng(1)
def test(name,o,p,h,ref=None):
    x,y=int(o[0]+p[0]*k),int(o[1]+p[1]*k); v=med(G,x,y,h); vd=med(D,x,y,h)
    e=[med(G,x+int(a),y+int(b),h) for a,b in rng.uniform(-420,420,(600,2)) if np.hypot(a,b)>260 and 20<x+a<G.shape[1]-20 and 20<y+b<G.shape[0]-20]; s=1.4826*np.median(abs(np.array(e)-np.median(e))); z=np.median(e)
    print('%-46s original %.2f  processed %.2f  (sky %.2f, scatter %.2f) -> %.1f sigma'%(name,v,vd,z,s,(v-z)/s)); return v,s
a=org(53.311,-25.871); b=org(54.723,-26.338)
test('nebula: faint extension, upper left',a,(930,450),11); test('nebula: faint extension, further out',a,(880,430),11); test('nebula: same distance, lower left (comparison)',a,(930,1080),11); test('nebula: faint outer right side',a,(1450,760),11); test('nebula: below lower right end',a,(1390,1090),11)
v1,s=test('NGC 1398: blue arm on the right',b,(1372,775),3); v0,_=test('NGC 1398: gap just inside that arm',b,(1325,775),3); v2,_=test('NGC 1398: just outside that arm',b,(1420,775),3); print('arm minus inside %.1f sigma, arm minus outside %.1f sigma'%((v1-v0)/s/2**.5,(v1-v2)/s/2**.5))
# along the arm: ring profile in an angular wedge, untouched stack
cx,cy=b[0]+1207*k,b[1]+783*k; Y,X=np.mgrid[int(cy)-110:int(cy)+111,int(cx)-110:int(cx)+111]; R=np.hypot(X-cx,Y-cy); T=np.degrees(np.arctan2(Y-cy,X-cx)); m=(T>-20)&(T<25)
for r in range(40,84,4): q=m&(R>=r)&(R<r+4); print('  radius %d-%d px: original %.2f +- %.2f   processed %.2f'%(r,r+4,np.median(G[Y[q],X[q]]),1.25*G[Y[q],X[q]].std()/q.sum()**.5,np.median(D[Y[q],X[q]])))
