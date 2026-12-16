"""Time lag between the blue, green and red light curves from the phase of the main pulsation (period fixed at 1.8885 h).
The three channels share frames, so residual blocks are resampled together. Also an injection test of the method."""
import numpy as np
d=np.genfromtxt('v1162ori_lightcurve_rgb.csv',delimiter=',',names=True); t=(d['BJD_TDB']-d['BJD_TDB'][0])*24; P=1.8885; w=2*np.pi*t/P
A=np.column_stack([np.ones(len(t)),np.sin(w),np.cos(w),np.sin(2*w),np.cos(2*w)]); Y=np.column_stack([d[c+'_relative_mag'] for c in ('blue','green','red')])
pinv=np.linalg.pinv(A)
def par(Y): s=pinv@Y; return np.arctan2(s[2],s[1]),np.hypot(s[1],s[2])
def stats(Y):
    p,a=par(Y); lag=lambda i,j:-((p[j]-p[i]+np.pi)%(2*np.pi)-np.pi)/(2*np.pi)*P*60     # minutes, positive: j peaks later than i
    return [lag(0,1),lag(1,2),lag(0,2),a[0]/a[1],a[2]/a[1],a[0]/a[2]]
M=A@(pinv@Y); R=Y-M; rng=np.random.default_rng(3); n=len(t)
for B in (5,15,40):
    S=np.array([stats(M+R[np.concatenate([np.arange(a,a+B) for a in rng.integers(0,n-B,n//B+1)])[:n]]) for _ in range(2000)]); v=stats(Y); e=S.std(0)
    print('block %2d: green after blue %.2f+/-%.2f min, red after green %.2f+/-%.2f, red after blue %.2f+/-%.2f; amplitude ratios blue/green %.3f+/-%.3f red/green %.3f+/-%.3f blue/red %.3f+/-%.3f'%(B,*[x for q in zip(v,e) for x in q]))
g=pinv@Y[:,1]; w2=2*np.pi*(t-3/60)/P; A2=np.column_stack([np.ones(n),np.sin(w2),np.cos(w2),np.sin(2*w2),np.cos(2*w2)]); Z=Y.copy(); Z[:,2]=A2@g*.8+R[:,2]; Z[:,0]=A@g*1.2+R[:,0]
print('injected red after blue 3.00 min, recovered %.2f'%stats(Z)[2])
for a,b in ((0,n//2),(n//2,n)):
    pass
