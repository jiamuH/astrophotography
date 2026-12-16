"""Light curve of a contact binary from Roche geometry: both stars fill one shared surface of equal potential.
Ray-traces the surface, with linear limb darkening and gravity darkening (T ~ g^0.08), equal temperatures. Builds contact_grid.npz."""
import sys,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq
LIMB=.6; GRAV=.36        # green intensity ~ g^0.36 near 6000 K
def pot(x,y,z,q): return 1/np.sqrt(x*x+y*y+z*z)+q/np.sqrt((x-1)**2+y*y+z*z)-q*x+(1+q)/2*(x*x+y*y)
def grad(x,y,z,q):
    a=(x*x+y*y+z*z)**-1.5; b=q*((x-1)**2+y*y+z*z)**-1.5; return np.array([-x*a-(x-1)*b-q+(1+q)*x,-y*a-y*b+(1+q)*y,-z*a-z*b])
def points(q):
    f=lambda x:grad(x,0.,0.,q)[0]; return brentq(f,.02,.98),brentq(f,1.02,2.5),brentq(f,-2.5,-.02)
def flux(q,inc,fill,ph,n=.014):
    """Relative flux at orbital phases ph; phase 0: star 2 (the lighter, smaller one) behind star 1."""
    l1,l2,l3=points(q); o1,o2=pot(l1,0,0,q),pot(l2,0,0,q); oc=o1-fill*(o1-o2); i=np.radians(inc); cm=q/(1+q); out=[]
    u=np.arange(-1.25,1.25,n); v=np.arange(-.65,.65,n); s=np.arange(1.35,-1.35,-.02); U,V_=np.meshgrid(u,v,indexing='ij'); U=U.ravel(); V_=V_.ravel()
    def inside(x,y,z):
        r1=np.sqrt(x*x+y*y+z*z); r2=np.sqrt((x-1)**2+y*y+z*z); return np.where((x>l3)&(x<l2)&((r1<.8)|(r2<.8))&(abs(y)<.75),pot(x,y,z,q)-oc,-1.)
    for p in ph:
        a=2*np.pi*p; los=np.array([-np.cos(a)*np.sin(i),np.sin(a)*np.sin(i),np.cos(i)]); e1=np.array([np.sin(a),np.cos(a),0.]); e2=np.cross(los,e1)
        at=lambda s_,k:np.array([cm,0,0])[:,None]+e1[:,None]*U[k]+e2[:,None]*V_[k]+los[:,None]*s_
        hit=np.full(len(U),np.nan); live=np.arange(len(U)); prev=np.full(len(U),-1.)
        for s_ in s:
            g=inside(*at(s_,live)); h=g>0; hit[live[h]]=s_; live=live[~h]
            if not len(live): break
        k=np.where(np.isfinite(hit))[0]; lo=hit[k].copy(); hi=lo+.02
        for _ in range(9): m=(lo+hi)/2; h=inside(*at(m,k))>0; lo=np.where(h,m,lo); hi=np.where(h,hi,m)
        gr=grad(*at(lo,k),q); gg=np.sqrt((gr**2).sum(0)); mu=np.clip(-(gr*los[:,None]).sum(0)/gg,0,1); out.append((gg**GRAV*(1-LIMB+LIMB*mu)).sum()*n*n)
    return np.array(out)
PH=np.concatenate([np.linspace(0,.13,14),np.linspace(.15,.27,7)]); QS=[.08,.11,.15,.2,.27,.36,.5,.7]; INC=[66,70,74,78,82,86,90]; FILL=[.1,.5,.9]
def job(a): q,i,f=a; return np.stack([flux(q,i,f,PH),flux(q,i,f,PH+.5)])
if __name__=='__main__':
    if len(sys.argv)>1: t=time.time(); r=job((.2,82,.5)); print('one model %.1f s'%(time.time()-t)); m=-2.5*np.log10(r); print(np.round(m-m.min(),3)); raise SystemExit
    A=[(q,i,f) for q in QS for i in INC for f in FILL]; t=time.time()
    with ProcessPoolExecutor(8) as ex: R=np.array(list(ex.map(job,A)))
    np.savez('contact_grid.npz',flux=R.reshape(len(QS),len(INC),len(FILL),2,len(PH)),q=QS,inc=INC,fill=FILL,phase=PH); print('%d models %.0f s'%(len(A),time.time()-t))
