"""Recover the J0341+1720 spectrum of Schindler et al. (2021, ApJ 906, 12) from the vector figure in the arXiv source.
The figure file is J0341+1720_optnir.pdf from arXiv:2010.14433, saved here as schindler2021_spectrum_figure.pdf."""
import re, zlib, numpy as np
raw=open('schindler2021_spectrum_figure.pdf','rb').read(); drawing=''
for m in re.finditer(rb'stream\r?\n(.*?)endstream',raw,re.S):
    try: d=zlib.decompress(m.group(1)).decode('latin1')
    except zlib.error: continue
    if d.count(' l\n')>200: drawing=d; break
subs=[];cur=[];paths=[]
for ln in drawing.split('\n'):
    t=ln.split()
    if len(t)==3 and t[-1]=='m': cur=[]; subs.append(cur); cur.append((float(t[0]),float(t[1])))
    elif len(t)==3 and t[-1]=='l' and subs: cur.append((float(t[0]),float(t[1])))
    elif t and t[-1] in ('S','s','f','B','b','n','h'): paths.append(subs); subs=[]; cur=[]
def big(p,n): return sum(map(len,p))==n
flux=next(p for p in paths if big(p,6708)); err=next(p for p in paths if big(p,2582))
xt=np.array([106.37,177.91,249.44,320.97,392.50,464.04,535.57,607.10]); yt=np.array([92.16,117.21,142.26,167.31,192.36,217.41,242.46,267.51])
px=np.polyfit(xt,5000+2500*np.arange(8),1); py=np.polyfit(yt,20.*np.arange(8),1)
print('axis calibration residuals: %.2f A, %.3f flux units'%(abs(np.polyval(px,xt)-5000-2500*np.arange(8)).max(),abs(np.polyval(py,yt)-20.*np.arange(8)).max()))
rows=[]
for i,s in enumerate(flux):
    a=np.array(s); w=np.polyval(px,a[:,0]); f=np.polyval(py,a[:,1]); print('segment',i,len(a),'%.0f-%.0f A'%(w.min(),w.max()),'monotonic',bool((np.diff(w)>=-.2).all())); rows+=[(p,q,i) for p,q in zip(w,f)]
e=np.array([q for s in err for q in s]); o=np.argsort(e[:,0],kind='stable'); rows=np.array(rows)
er=np.interp(rows[:,0],np.polyval(px,e[o,0]),np.polyval(py,e[o,1]))
np.savetxt('published_spectrum.txt',np.column_stack([rows[:,0],rows[:,1],er,rows[:,2]]),fmt='%.3f %.4f %.4f %d',header='J0341+1720, Schindler et al. 2021 (ApJ 906, 12; arXiv:2010.14433), recovered from the vector version of the spectrum figure\nobserved wavelength [A], flux density [1e-17 erg/s/cm^2/A], uncertainty, segment')
