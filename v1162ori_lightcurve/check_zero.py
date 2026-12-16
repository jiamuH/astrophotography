"""Why does the V zero point scatter between stars? Reuses lightcurve.py."""
import sys; sys.argv=['x','--test']
from lightcurve import *
print('std %.3f robust %.3f'%(res.std(),1.4826*np.median(abs(res-np.median(res)))))
idx=np.where(use)[0]
rad=np.hypot(ref[:,0]-1562,ref[:,1]-1044)[idx]
for a,b in ((0,400),(400,800),(800,1200),(1200,1600),(1600,2000)):
    g=(rad>=a)&(rad<b); print('radius %d-%d: n %d median %.3f'%(a,b,g.sum(),np.median(res[g]) if g.any() else np.nan))
for j in np.argsort(-abs(res))[:8]: print(ids[idx[j]],'G %.2f col %.2f res %.2f'%(G[idx[j]],col[idx[j]],res[j]),'pos',ref[idx[j]].round(),'peak',np.nanmax(peak[:,idx[j]]))
