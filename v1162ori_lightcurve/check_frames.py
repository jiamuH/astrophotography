"""Per-frame check of the calibration. Reuses lightcurve.py."""
import sys; sys.argv=['x','--test']
from lightcurve import *
for i in range(len(y)):
    g=use&np.isfinite(mag[i,:,1]); q=(R[i]-np.nanmedian(R[ok],0))[g]
    print(z['date'][i][11:19],'kept',ok[i],'V %.3f check %.3f'%(y[i],yc[i]),'ensemble residual median %.3f scatter %.3f'%(np.median(q),1.4826*np.median(abs(q-np.median(q)))),'loss %.3f spread %.3f'%(loss[i],spread[i]),'n',g.sum())
