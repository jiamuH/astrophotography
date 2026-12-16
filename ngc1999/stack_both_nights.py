"""Stack the 60 s gain 100 NGC 1999 frames on the pixel grid and brightness scale of the first night, then combine both nights.
Writes ngc1999_night2.fits and ngc1999_both_nights.fits. Pixels saturated in 60 s are taken from the first night. Option --test: 8 frames, files end in _test."""
import warnings; warnings.filterwarnings('ignore')
import sys,glob,time,argparse,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack','../ngc1360']
from concurrent.futures import ThreadPoolExecutor; from astropy.io import fits; from scipy.ndimage import affine_transform,maximum_filter,median_filter,gaussian_filter,distance_transform_edt
from xisf_reader import read_xisf; from stack_neptune import debayer,detect; from stack_ngc1999 import blocks,smooth
B='/Volumes/Jiamu12/asiair_data/'
def fit(ref,s,angles=np.arange(-4,4.1,.25)):
    """Affine map reference -> frame; the rotation between nights is searched first, then stars are matched again and refitted."""
    c=np.array([3124.,2088.]); best=(0,)
    for a in angles:
        t=np.radians(a); R=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); q=(ref[:150,:2]-c)@R+c; d=(s[:150,None,:2]-q[None]).reshape(-1,2); d=d[(abs(d)<400).all(1)]; h,x,y=np.histogram2d(d[:,0],d[:,1],bins=100,range=[[-400,400]]*2); j=np.unravel_index(h.argmax(),h.shape)
        if h.max()>best[0]: best=(h.max(),a,R,np.array([x[j[0]]+4,y[j[1]]+4]))
    _,a,R,t=best; A=np.column_stack([ref[:,:2],np.ones(len(ref))]); P=(ref[:,:2]-c)@R+c+t
    for lim in (14,8,4,3,3):
        D=np.hypot(*(s[:,None,:2]-P[None]).transpose(2,0,1)); m=D.argmin(0); k=D.min(0)<lim; T=s[m,:2]
        for _ in range(6): p=np.linalg.lstsq(A[k],T[k],rcond=None)[0]; r=np.hypot(*(A@p-T).T); k=(D.min(0)<lim)&(r<max(.3,3*np.median(r[k])))
        P=A@p
    return p,k,m,float(np.median(r[k])),a
def faint_trails(A,j,step=200,edge=20):
    """Satellite trails too faint for single pixels: smooth each frame minus the median frame, reject what stands out (only on dark sky), for rows j to j+step."""
    lo=max(j-edge,0); q=A[:,1,lo:j+step+edge]; md=np.nanmedian(q,0); sky=gaussian_filter(np.nan_to_num(md),3)<np.nanmedian(md)+6; out=[]
    for f in q:
        d=np.nan_to_num(f-md); s=1.4826*np.median(abs(d[::3,::3])); e=gaussian_filter(d.clip(-5*s,5*s),2.5); n=1.4826*np.median(abs(e[::3,::3])); out.append(maximum_filter(((e>4.5*n)&sky).astype('u1'),11)>0)
    return j,np.array(out)[:,j-lo:j-lo+step]
def main():
    ap=argparse.ArgumentParser(); a=ap.add_argument; a('--test',action='store_true'); a('--last',type=int,default=0,help='use only the first this many frames'); a('--keep-trails',action='store_true',help='skip the search for faint satellite trails'); a('--group',type=int,default=20); a('--workers',type=int,default=8); a('--first-night',default='ngc1999_newflat.fits'); a('--folder',default=B+'Dec_13_2026/Plan/Light/NGC 1999'); a('--flat',default='../calibration/masterflat_rgb_dec12_26.fits'); o=ap.parse_args(); t0=time.time()
    F=sorted(glob.glob(glob.escape(o.folder)+'/Light*.fit')); e='_test' if o.test else ''
    if o.last: F=F[:o.last]
    elif o.test: F=F[::len(F)//8][:8]
    flat=fits.getdata(o.flat).astype('f4'); dark=(read_xisf(B+'Calibration_data/Dark/masterdark_60s.xisf')[0][0]*65535).astype('f4'); hot=dark-median_filter(dark,(1,5)); bad=abs(hot)>60; y,x=np.where(bad); k=(x>1)&(x<6246)&(y>1)&(y<4174); y,x=y[k],x[k]
    one,h1=fits.getdata(o.first_night,header=True); one=one.astype('f4'); rb=[blocks(q) for q in one]; g=np.nan_to_num(one[1],nan=float(np.nanmedian(one[1]))); ref=detect(g-np.median(g),400); print('%d frames, %d reference stars, %d hot pixels'%(len(F),len(ref),len(y)),flush=True)
    def job(f):
        try:
            raw=fits.getdata(f).astype('f4'); sat=maximum_filter(raw>60000,5).astype('f4'); d=(raw-dark)/flat; d[y,x]=np.median([d[y-2,x],d[y+2,x],d[y,x-2],d[y,x+2]],0); c=debayer(d); s=detect(c[1]-np.median(c[1]),400); p,k,m,r,ang=fit(ref,s); fl=float(np.median((ref[:,2]/s[m,2])[k])); n=int(k.sum())
            if n<120 or r>.6 or not .06<fl<.3: return f,None,'REJECTED %d stars, residual %.2f, flux scale %.4f'%(n,r,fl)
            M=[[p[1,1],p[0,1]],[p[1,0],p[0,0]]]; kw=dict(offset=[p[2,1],p[2,0]],cval=np.nan,output='f4'); al=np.stack([affine_transform(q,M,order=3,**kw)*fl for q in c]); sm=affine_transform(sat,M,order=1,**kw)>.01
            for i in range(3): al[i]-=smooth(blocks(al[i])-rb[i],al[i].shape)
            al[:,sm]=np.nan; noise=1.4826*np.nanmedian(abs(np.diff(al[1][::5,::5],axis=1)))/2**.5; return f,(al,noise),'%d stars, rotation %.2f, residual %.2f px, flux scale %.4f, noise %.2f'%(n,ang,r,fl,noise)
        except Exception as x_: return f,None,'REJECTED (%s)'%x_
    top=np.zeros((3,)+flat.shape,'f4'); ws=np.zeros_like(top); used=0
    with ThreadPoolExecutor(o.workers) as ex:
        for i0 in range(0,len(F),o.group):
            A=[]; N=[]
            for f,res,msg in ex.map(job,F[i0:i0+o.group]):
                if o.test or res is None: print(f[-24:-4],msg,flush=True)
                if res: A.append(res[0]); N.append(res[1])
            if len(A)<3: print('group with fewer than 3 good frames skipped'); continue
            A=np.array(A); wt=(1/np.array(N)**2).astype('f4')[:,None,None,None]; sg=np.median(N)*1.2
            if not o.keep_trails:
                share=[]
                for j,bad_ in ex.map(lambda j:faint_trails(A,j),range(0,flat.shape[0],200)):
                    share.append(bad_.mean())
                    for i in range(len(A)): A[i,:,j:j+200][:,bad_[i]]=np.nan
                print('faint trails: %.2f%% of the pixels rejected'%(100*np.mean(share)))
            def comb(j): q=A[:,:,j:j+100]; md=np.nanmedian(q,0); ok=abs(q-md)<4*np.sqrt(sg**2+(.12*md.clip(0))**2+md.clip(0)/.768); top[:,j:j+100]+=np.where(ok,q*wt,0).sum(0); ws[:,j:j+100]+=(ok*wt).sum(0)
            list(ex.map(comb,range(0,flat.shape[0],100))); used+=len(A); el=time.time()-t0; dn=min(i0+o.group,len(F)); print('%d of %d frames done, %.1f min, about %.1f min left'%(dn,len(F),el/60,el/60*(len(F)/dn-1)),flush=True)
    two=np.where(ws>.3*np.median(ws),top/np.maximum(ws,1e-9),np.nan).astype('f4'); h=fits.getheader(F[0]); hn=h1.copy(); hn['NCOMBINE']=used; hn['EXPTIME']=60.*used; fits.writeto('ngc1999_night2%s.fits'%e,two,hn,overwrite=True)
    nz=lambda q:1.4826*np.nanmedian(abs(np.diff(q[1][1500:3600,600:5600],axis=1)))/2**.5; n1,n2=nz(one),nz(two); rel=(ws/np.median(ws)).clip(0,1); rel[~np.isfinite(two)]=0; cover=gaussian_filter((ws[1]>0).astype('f4'),3)>.5; cover[[0,-1]]=False; cover[:,[0,-1]]=False; rel*=((distance_transform_edt(cover)-25)/150).clip(0,1).astype('f4');   # fade the second night out towards its border
    w1=np.isfinite(one)/n1**2; w2=rel/n2**2
    both=(np.nan_to_num(one)*w1+np.nan_to_num(two)*w2)/np.maximum(w1+w2,1e-9); both[(w1+w2)==0]=np.nan; hn['EXPTIME']=h1['EXPTIME']+60.*used; hn['NCOMBINE']=h1['NCOMBINE']+used; fits.writeto('ngc1999_both_nights%s.fits'%e,both.astype('f4'),hn,overwrite=True)
    print('noise: first night %.3f, second night %.3f, both %.3f'%(n1,n2,nz(both))); print('saved ngc1999_both_nights%s.fits: %d new frames used, %.1f min'%(e,used,(time.time()-t0)/60))
if __name__=='__main__': main()
