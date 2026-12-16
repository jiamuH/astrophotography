"""Photometry of the IC 1472 / DY Pegasi frames from 12 December 2026 (evening), reusing ../v1162ori_lightcurve/photometry.py.
Constant zero level (no 45 s dark) and the 12 December flat. Usage: python3 measure.py [--every N] [--workers N]"""
import sys,glob,time,argparse,numpy as np; sys.path.insert(0,'../v1162ori_lightcurve')
from photometry import job,catalogue,RADII
from concurrent.futures import ProcessPoolExecutor
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--every',type=int,default=1); p.add_argument('--workers',type=int,default=4); o=p.parse_args()
    F=sorted(glob.glob('/Volumes/Jiamu12/asiair_data/Dec_13_2026/Plan/Light/IC 1472/Light*.fit')); files=F[::o.every]; ids,cat=catalogue(); t=time.time(); R=[]
    with ProcessPoolExecutor(o.workers) as ex:
        for i,r in enumerate(ex.map(job,[(f,cat[:,:2],F[0],1) for f in files])):
            R.append(r)
            if (i+1)%20==0: print(i+1,'of',len(files),'%.0f s'%(time.time()-t),flush=True)
    out='photometry.npz' if o.every==1 else 'photometry_test.npz'
    np.savez(out,ids=ids,cat=cat,radii=RADII,files=files,date=[r[0] for r in R],solved=[r[1] for r in R],**{k:np.stack([r[i] for r in R]) for i,k in enumerate(('flux','peak','pos','sky','noise','width'),2)}); print('saved',out,'%.0f s'%(time.time()-t))
