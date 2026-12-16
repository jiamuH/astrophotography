"""V1162 Ori on both nights, folded on one pulsation period fitted to both -> plots/v1162ori_two_nights.png
Needs v1162ori_lightcurve_night1.csv and _night2.csv from lightcurve.py. Usage: python3 two_nights.py [--test]"""
import sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from scipy.optimize import least_squares
e='_test' if '--test' in sys.argv else ''; D=[np.loadtxt('v1162ori_lightcurve_night%d%s.csv'%(n,e),delimiter=',',skiprows=1) for n in (1,2)]; t0=D[0][0,0]; H=lambda x:np.column_stack([g(2*np.pi*k*x) for k in (1,2,3) for g in (np.sin,np.cos)])
t=np.concatenate([(d[:,0]-t0)*24 for d in D]); y=np.concatenate([d[:,1] for d in D]); night=np.concatenate([np.full(len(d),i) for i,d in enumerate(D)]); S=[1.4826*np.median(abs(np.diff(d[:,1])-np.median(np.diff(d[:,1]))))/2**.5 for d in D]; s=np.array(S)[night]
def solve(P,m=slice(None)):
    A=np.column_stack([night==0,night==1,H(t/P)]).astype(float); c=np.linalg.lstsq(A[m]/s[m][:,None],y[m]/s[m],rcond=None)[0]; return c,(y-A@c)/s
grid=np.linspace(1.75,2.03,2801); X=np.array([np.clip(solve(P)[1],-4,4).__pow__(2).sum() for P in grid]); P=grid[X.argmin()]; loc=[i for i in range(1,len(X)-1) if X[i]<X[i-1] and X[i]<X[i+1]]
print('best periods (hours) and chi2 above the best:',[(round(float(grid[i]),4),round(float(X[i]-X.min()),1)) for i in sorted(loc,key=lambda i:X[i])[:4]])
rng=np.random.default_rng(1); r=solve(P)[1]; near=grid[abs(grid-P)<.03]; bs=[]; c0=solve(P)[0]; A0=np.column_stack([night==0,night==1,H(t/P)])@c0; y_=y.copy()
for _ in range(100):   # errors from shuffling 8-frame blocks of residuals within each night
    q=[]
    for i in (0,1): v=r[night==i]; b=min(8,len(v)//2); q.append(np.concatenate([v[a:a+b] for a in rng.integers(0,len(v)-b+1,len(v)//b+1)])[:len(v)])
    y=A0+np.concatenate(q)*s; bs.append(near[::4][np.argmin([(solve(p)[1]**2).sum() for p in near[::4]])])
y=y_; print('period from both nights %.4f +/- %.4f h (published 1.8885 h), assuming the same shape on both nights'%(P,np.std(bs)))
x=np.linspace(0,2,2001); amp=[]
for i in (0,1):
    m=night==i; A=np.column_stack([np.ones(m.sum()),H(t[m]/P)[:,:4]]); c=np.linalg.lstsq(A,y[m],rcond=None)[0]; f=np.column_stack([np.ones(1001),H(x[:1001])[:,:4]])@c; print('night %d: full range %.3f mag, mean V %.3f, scatter per frame %.4f mag, %d frames'%(i+1,np.ptp(f),c[0],(y[m]-A@c).std(),m.sum()))
shape=H(x)@c0[2:]; x0=x[shape[:1000].argmin()]
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(11,7))
for i,colr,lab,n in ((0,'C0',r'$\rm 12~December$',5),(1,'C3',r'$\rm 13~December$',2)):
    m=night==i; T,V=t[m],y[m]; ph=lambda a:(a/P-x0+.25)%1-.25
    n=1 if e else n; k=len(T)//n; tb,vb=T[:k*n].reshape(k,n).mean(1),V[:k*n].reshape(k,n).mean(1); er=np.full(k,S[i]/n**.5)
    for j in (0,1): w=ph(tb)+j; g=w<1.25; ax.errorbar(w[g],vb[g],yerr=er[g],fmt='o',color=colr,ms=6,capsize=3,elinewidth=1.5,label=lab if j==0 else None)
p=np.linspace(-.25,1.25,600); ax.plot(p,np.average(c0[:2],weights=[(night==0).sum(),(night==1).sum()])+H(p+x0)@c0[2:],'k-',lw=2,label=r'$\rm Fit~to~both~nights$',zorder=5)
ax.set_xlim(-.25,1.25); ax.invert_yaxis(); ax.set_xlabel(r'$\rm Pulsation~phase~(0=maximum~light)$'); ax.set_ylabel(r'$V~\rm [mag]$'); ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14)
plt.tight_layout(); plt.savefig('plots/v1162ori_two_nights%s.png'%e,dpi=200); print('saved plots/v1162ori_two_nights%s.png'%e)
