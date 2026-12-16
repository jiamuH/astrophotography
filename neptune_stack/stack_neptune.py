"""Align on stars and combine the ten 1 s Neptune frames at full resolution -> neptune_stack.fits (R,G,B planes, ADU per 1 s)."""
import warnings; warnings.filterwarnings('ignore')
import sys,glob,numpy as np; sys.path.insert(0,'../quasar_photo')
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits; from astropy.wcs import WCS
from scipy.ndimage import affine_transform,convolve,gaussian_filter,maximum_filter
from stack_frames import background,centroid
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..'))   # the astrophotography folder, for the pipeline package
from pipeline.core import debayer,detect,KC,KG
D='/Volumes/Jiamu12/asiair_data/Dec_12_2026/Autorun/Light/Neptune/'
F=sorted(glob.glob(D+'Light*.fit'))
def load(f):
    c=debayer(fits.getdata(f).astype('f4')); return np.stack([q-background(q,128) for q in c])
if __name__=='__main__':
    with ThreadPoolExecutor(4) as ex: C=list(ex.map(load,F))
    S=[detect(c[1]) for c in C]; ref=S[0]; out=[]; sh=[]
    for i,(f,c,s) in enumerate(zip(F,C,S)):
        # rough shift: most common offset between the two star lists; then affine fit
        dx=(s[:,None,:2]-ref[None,:,:2]).reshape(-1,2); dx=dx[(abs(dx)<150).all(1)]
        h,a,b=np.histogram2d(dx[:,0],dx[:,1],bins=100,range=[[-150,150]]*2); j=np.unravel_index(h.argmax(),h.shape); t=np.array([a[j[0]]+1.5,b[j[1]]+1.5])
        d=np.hypot(*(s[:,None,:2]-ref[None,:,:2]-t).transpose(2,0,1)); m=d.argmin(0); k=d.min(0)<6
        A=np.column_stack([ref[:,:2],np.ones(len(ref))]); T=s[m,:2]
        for _ in range(6):
            p=np.linalg.lstsq(A[k],T[k],rcond=None)[0]; r=np.hypot(*(A@p-T).T); k=(d.min(0)<6)&(r<max(.4,3*np.median(r[k])))
        fl=np.median(ref[k,2]/s[m][k,2]); M=[[p[1,1],p[0,1]],[p[1,0],p[0,0]]]
        out.append([affine_transform(q,M,offset=[p[2,1],p[2,0]],order=3,cval=np.nan,output='f4')*fl for q in c]); sh.append(p[2])
        print('%s shift %7.1f %7.1f px  %3d stars  alignment residual %.2f px  flux scale %.3f  noise %.1f'%(f[-27:-12],*p[2],k.sum(),np.median(r[k]),fl,1.4826*np.median(abs(c[1]))))
    out=np.array(out); st=np.empty(out.shape[1:],'f4')
    for y in range(0,out.shape[2],200):
        q=out[:,:,y:y+200]; md=np.nanmedian(q,0); sg=1.4826*np.nanmedian(abs(q-md),0); n=np.nanmedian(sg)
        st[:,y:y+200]=np.nanmean(np.where(abs(q-md)<4*np.sqrt(n**2+(.25*md)**2),q,np.nan),0)
    h=fits.getheader(F[0]); h['NCOMBINE']=len(F); fits.writeto('neptune_stack.fits',np.nan_to_num(st),h,overwrite=True)
    pk=[np.nanmax(fits.getdata(f)) for f in F[:1]]; print('max raw',pk)
