"""Which catalogued variables lie in the field, which of them we measured, and which measured stars change (within a night or between the nights)."""
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS
F=[np.load('all_night%d.npz'%n) for n in (1,2)]; N=[np.load('field_variables_night%d.npz'%n) for n in (1,2)]; a,b=N; f=F[0]; G=f['G']; ids=a['ids']; assert (ids==f['ids']).all()
P='../ngc1999/ngc1999_newflat.fits'; h=fits.getheader(P); w=WCS(h,naxis=2); V=[]
for l in open('vsx.tsv'):
    q=[x.strip() for x in l.rstrip('\n').split('\t')]
    try: r,d=float(q[1]),float(q[2])
    except (ValueError,IndexError): continue
    x,y=w.all_world2pix(r,d,0)
    if 0<x<h['NAXIS1'] and 0<y<h['NAXIS2']: V.append((q[0],r,d,q[3],q[4],q[5],q[6] if len(q)>6 else ''))
print('catalogued variables inside the picture:',len(V),'| stars measured:',len(ids),'G %.1f to %.1f'%(G.min(),G.max()))
mx=np.array([float(v[4]) if v[4] else 99 for v in V]); print('by catalogued maximum: brighter than 10: %d, 10-12: %d, 12-14: %d, 14-16: %d, fainter/unknown: %d'%tuple(((mx>=p)&(mx<q)).sum() for p,q in ((-9,10),(10,12),(12,14),(14,16),(16,100))))
# change between nights
d=b['med']-a['med']; A=np.column_stack([np.ones(len(d)),a['col']-.8,a['pos']-a['pos'].mean(0)]); g=a['use']&b['use']&np.isfinite(d)
for _ in range(6): c=np.linalg.lstsq(A[g],d[g],rcond=None)[0]; r=d-A@c; g=a['use']&b['use']&np.isfinite(d)&(abs(r)<3*1.4826*np.median(abs(r[g])))
def stats(n,i):
    y=F[n]['y'][:,i]; ok=np.isfinite(y).mean(); t=F[n]['t']; y=y-np.nanmedian(y); s=1.4826*np.nanmedian(abs(y)); y=np.where(abs(y)<6*s,y,np.nan); nb=(20,8)[n]; K=len(y)//nb; m=np.nanmean(y[:K*nb].reshape(K,nb),1); return ok,np.nanstd(m)
S=np.array([[stats(n,i) for n in (0,1)] for i in range(len(ids))]); lab={}
for v in V:
    q=np.hypot((a['pos'][:,0]-v[1])*np.cos(np.radians(v[2])),a['pos'][:,1]-v[2])*3600; i=q.argmin()
    if q[i]<5: lab[i]=v
score=np.zeros((len(ids),3))
for i in range(len(ids)):
    like=np.argsort(abs(G-G[i]))[1:61]
    for k,x in enumerate((abs(r),S[:,0,1],S[:,1,1])): z=x[like]; m=np.nanmedian(z); score[i,k]=(x[i]-m)/(1.4826*np.nanmedian(abs(z-m)))
def show(i): v=lab.get(i); print('%d RA %.4f Dec %.4f G %.2f | night change %+.3f (%.1f) | scatter of averages %.4f (%.1f) %.4f (%.1f) | usable %.2f %.2f | %s'%(ids[i],*a['pos'][i],G[i],r[i],score[i,0],S[i,0,1],score[i,1],S[i,1,1],score[i,2],S[i,0,0],S[i,1,0],v[0]+' '+v[3]+' max '+v[4]+' min/range '+v[5]+' P '+v[6] if v else 'not in catalogue'))
print('--- catalogued variables that we measured'); [show(i) for i in sorted(lab,key=lambda i:G[i])]
print('--- uncatalogued, standing out (changed >0.02 mag and score >6 between nights, or score >6 in both nights)')
for i in np.argsort(-np.nan_to_num(score[:,0])):
    if i not in lab and S[i,:,0].min()>.9 and ((score[i,0]>6 and abs(r[i])>.02) or (score[i,1]>6 and score[i,2]>6)): show(i)
print('--- catalogued, maximum brighter than 13, not measured'); m_=[lab[i][0] for i in lab]; [print(*v) for v in sorted(V,key=lambda v:float(v[4] or 99)) if v[0] not in m_ and v[4] and float(v[4])<13]
