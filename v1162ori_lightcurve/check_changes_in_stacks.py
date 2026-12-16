"""Confirm night-to-night changes found in the light curves by measuring the two stacked images with three aperture sizes. Saves confirmed_variables.npz."""
import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): from find_all_variables import *
I=[fits.getdata('../ngc1999/'+f) for f in ('ngc1999_newflat.fits','ngc1999_night2.fits')]; x,y=w.all_world2pix(a['pos'][:,0],a['pos'][:,1],0); x=x+5; R0=(6,9,12); ny,nx=I[0].shape[1:]
def ap(q,i):
    k,l=int(round(y[i])),int(round(x[i])); e=q[1][k-6:k+7,l-6:l+7]; m,n=np.unravel_index(np.nanargmax(e),e.shape); k+=m-6; l+=n-6; Y,X=np.mgrid[-28:29,-28:29]; R=np.hypot(X,Y); v=q[:,k-28:k+29,l-28:l+29]
    return np.array([[np.nansum(c[R<r0])-np.nanmedian(c[(R>18)&(R<27)])*(R<r0).sum() for c in v] for r0 in R0])
inside=(x>60)&(x<nx-60)&(y>60)&(y<ny-60); D={}
def dm(i):
    if i not in D:
        with np.errstate(all='ignore'): D[i]=-2.5*np.log10(ap(I[1],i)/ap(I[0],i))
    return D[i]
cand=[i for i in range(len(ids)) if G[i]>8.95 and inside[i] and S[i,:,0].min()>.9 and score[i,0]>6 and abs(r[i])>.02]; dist=np.hypot(x[:,None]-x[None],y[:,None]-y[None]); out=[]
print(len(cand),'candidates. Columns: light-curve change | stack change green, radius 6/9/12 | red, blue | nearby scatter | verdict')
for i in sorted(cand,key=lambda i:-abs(r[i])):
    near=[k for k in np.argsort(dist[i]) if inside[k] and abs(G[k]-G[i])<1 and k!=i and k not in cand and k not in lab][:25]; q=np.array([dm(k) for k in near]); m=np.nanmedian(q,0); s=1.4826*np.nanmedian(abs(q-m),0); v=dm(i)-m; g=v[:,1]
    ok=abs(g[1])>5*s[1,1] and np.ptp(g)<max(.3*abs(g[1]),.015) and abs(g[1]-r[i])<max(.25*abs(r[i]),.012) and np.sign(v[1,0])==np.sign(v[1,2])==np.sign(r[i]); nm=lab[i][0] if i in lab else 'Gaia DR3 %d (uncatalogued)'%ids[i]
    nb=dist[i].copy(); nb[i]=1e9; print('%-42s G %.2f %+.3f | %+.3f %+.3f %+.3f | %+.3f %+.3f | %.3f | nearest measured star %.0f px | %s %s'%(nm[:42],G[i],r[i],*g,v[1,0],v[1,2],s[1,1],nb.min(),'CONFIRMED' if ok else 'not confirmed',lab[i][3]+' P '+lab[i][6] if i in lab else ''))
    if ok: out.append(i)
np.savez('confirmed_variables.npz',index=out,ids=ids[out],change=r[out],name=[lab[i][0] if i in lab else 'Gaia DR3 %d'%ids[i] for i in out],vtype=[lab[i][3] if i in lab else '' for i in out],trend=(A@c)[out]); print(len(out),'confirmed')
