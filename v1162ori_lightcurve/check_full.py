"""Check the full light curve: early rejected frames, residual pattern, correlated noise, cycle-to-cycle match, harmonics."""
import sys; sys.argv=['x']
from lightcurve import *
print('---')
for i in np.where(~ok)[0][:8]: print(z['date'][i][11:19],'solved',z['solved'][i],'blocked %.2f loss %.3f spread %.3f width %.2f'%(blocked[i],loss[i],spread[i],np.nanmedian(z['width'][i,pool])),'air fit excess','target move px',np.round(xy[i,k]-ref[k],1))
print('typical spread %.3f width %.2f'%(np.nanmedian(spread[ok]),np.nanmedian(z['width'][ok][:,pool])),'target position scatter',np.nanstd(xy[ok,k],0),'peak max',np.nanmax(peak[ok,k]))
for n in (1,5,10,20):
    for nm,v in (('target residual',rr),('check star',yc[ok]-np.mean(yc[ok]))):
        a=v[:len(v)//n*n].reshape(-1,n).mean(1); print('bin %2d %s scatter %.4f (white noise %.4f)'%(n,nm,a.std(),v.std()/n**.5))
c_=np.corrcoef(rr,air[ok])[0,1]; print('residual vs airmass corr %.2f'%c_, 'vs x,y',[round(np.corrcoef(rr,xy[ok,k,j])[0,1],2) for j in (0,1)])
# fixed published period and bootstrap blocks for a realistic period error and time of maximum
rng=np.random.default_rng(1); B=15; nb=len(T)//B; per=[];tm=[]
for _ in range(400):
    e=np.concatenate([rr[s:s+B] for s in rng.integers(0,len(rr)-B,nb+1)])[:len(T)]
    try: q,_c=curve_fit(model,T,model(T,*pf)+e,p0=pf)
    except Exception: continue
    per.append(q[0]); gg=grid[(grid>1)&(grid<1.9)]; tm.append(gg[np.argmin(model(gg,*q))])
print('period block bootstrap %.4f +/- %.4f h; time of maximum %.4f +/- %.4f h = BJD %.5f +/- %.5f'%(pf[0],np.std(per),np.mean(tm),np.std(tm),bjd[0]+np.mean(tm)/24,np.std(tm)/24)); print('last time %.3f h'%T[-1])
