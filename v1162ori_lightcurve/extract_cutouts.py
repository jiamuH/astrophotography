"""Aligned, brightness-corrected RGB cutouts around V1162 Ori from every good frame -> cutouts.npz (reads only the needed rows)."""
import sys; N_TEST=int(sys.argv[1]) if len(sys.argv)>1 else 0; sys.argv=['x']
import time; from lightcurve import *; from scipy.ndimage import affine_transform
HALF=150; PAD=14; files=z['files']; good=np.where(ok)[0]; print('--- cutouts')
tr=np.stack([mag[:,k,c]-E[c][0][:,k] for c in range(3)],1); tr-=np.nanmedian(tr[ok],0)         # frame dimming at the target, magnitudes
near=np.where((np.hypot(*(ref-ref[k]).T)<500)&np.isfinite(ref[:,0])&(G<12))[0]; inb=np.where((abs(ref-ref[k])<HALF-5).all(1))[0]
for i in inb: print(ids[i],'G %.2f'%G[i],'offset',(ref[i]-ref[k]).round(),'variable' if vari[i] else '','CHECK' if i==check else '','V1643' if ids[i]==3016516610434284672 else '')
def raw(f,y0,y1):
    with open(f,'rb') as h:
        n=0
        while True:
            b=h.read(2880); n+=2880
            if any(b[j:j+80].startswith(b'END     ') for j in range(0,2880,80)): break
        h.seek(n+2*6248*2*y0); return (np.frombuffer(h.read(2*6248*2*(y1-y0)),'>i2').astype('f4')+32768).reshape(-1,6248)
out=[];t0=time.time()
for c_,i in enumerate(good[:N_TEST] if N_TEST else good):
    p0=xy[i,near]; g=np.isfinite(p0[:,0]); q0=ref[near]-ref[k]; A=np.column_stack([q0,np.ones(len(q0))])
    for _ in range(4):
        s=np.linalg.lstsq(A[g],p0[g],rcond=None)[0]; r=np.hypot(*(A@s-p0).T); g=np.isfinite(r)&(r<max(.2,3*np.nanmedian(r[g])))
    cx,cy=s[2]; y0=int(cy)-HALF-PAD; x0=int(cx)-HALF-PAD; m_=2*(HALF+PAD); d=raw(files[i],y0,y0+m_)[:,2*x0:2*x0+2*m_]
    im=np.stack([d[0::2,0::2],(d[0::2,1::2]+d[1::2,0::2])/2,d[1::2,1::2]]); L=s[:2].T   # (x,y) matrix
    M=[[L[1,1],L[1,0]],[L[0,1],L[0,0]]]; off=np.array([cy-y0,cx-x0])-np.array(M)@[HALF,HALF]
    o_=[affine_transform(im[c]-np.median(im[c]),M,offset=off,output_shape=(2*HALF+1,)*2,order=3)*10**(.4*tr[i,c]) for c in range(3)]; out.append(np.array(o_,'f4'))
    if (c_+1)%50==0: print('%d frames %.0f s'%(c_+1,time.time()-t0),flush=True)
print('%d frames in %.0f s; alignment stars %d, residual %.3f px'%(len(out),time.time()-t0,g.sum(),np.median(r[g])))
if not N_TEST: np.savez('cutouts.npz',cut=np.array(out),hours=(bjd[good]-bjd[0])*24,width=np.nanmedian(z['width'][good][:,use],1),V=y[good],fit_t=grid,fit_v=c_fit if 'c_fit' in globals() else model(grid,*pf),offs=(ref[inb]-ref[k]),ids=ids[inb]); print('saved')
