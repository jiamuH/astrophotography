"""Stack the NGC 1999 frames (20 s, gain 0) at full resolution -> ngc1999_stack.fits. Each frame's sky is matched to a reference frame, so nebulosity is kept.
Options: --test (12 frames), --first/--last (frame numbers), --group (frames combined at a time), --workers, --folder, --zero (zero level in counts), --flat, --output, --dark (subtract the 120 s master dark instead of the zero level), --reference (text in the reference frame's name), --flipped (text in the names of frames taken after the meridian flip; they are turned 180 degrees)"""
import warnings; warnings.filterwarnings('ignore')
import sys,glob,time,argparse,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack','../ngc1360']
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits; from stack_ngc1360 import master,B,align; from stack_neptune import debayer,detect
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..'))   # the astrophotography folder, for the pipeline package
from pipeline.core import blocks,smooth
def main():
    ap=argparse.ArgumentParser(); a=ap.add_argument; a('--test',action='store_true'); a('--first',type=int,default=1); a('--last',type=int,default=446); a('--group',type=int,default=24); a('--workers',type=int,default=8); a('--zero',type=float,default=500.)
    a('--folder',default=B+'Dec_12_2026/Plan/Light/NGC 1999'); a('--flat',default='../calibration/masterflat_rgb_dec12_26.fits',help='master flat, .fits from calibration/make_flat.py or .xisf'); a('--output',default='ngc1999_stack.fits'); a('--dark',action='store_true'); a('--flipped',default=None); a('--reference',default=None,help='text in the name of the reference frame (default: the middle frame)'); o=ap.parse_args(); t0=time.time()
    F=sorted(glob.glob(glob.escape(o.folder)+'/Light*.fit'))[o.first-1:o.last]
    if o.test: F=F[::len(F)//12][:12]; o.group=6; o.output=o.output.replace('.fits','_test.fits')
    dark,flat,bad=master(o.flat); y,x=np.where(bad); k=(x>1)&(x<flat.shape[1]-2)&(y>1)&(y<flat.shape[0]-2); y,x=y[k],x[k]
    def load(f):
        d=(fits.getdata(f).astype('f4')-(dark if o.dark else o.zero))/flat; d[y,x]=np.median([d[y-2,x],d[y+2,x],d[y,x-2],d[y,x+2]],0); c=debayer(d)
        return np.ascontiguousarray(c[:,::-1,::-1]) if o.flipped and o.flipped in f else c
    # reference = the frame with the most stars out of a few near the middle
    mid=len(F)//2
    if o.reference: R=[f for f in sorted(glob.glob(glob.escape(o.folder)+'/Light*.fit')) if o.reference in f][0]; F=[R]+[f for f in F if f!=R]; mid=0
    c0=load(F[mid]); low=lambda c:c-np.median(c)
    ref=detect(low(c0[1]),400); rb=[blocks(q) for q in c0]; print('%d frames, reference %s, %d stars'%(len(F),F[mid][-24:-4],len(ref)),flush=True)
    def job(f):
        try:
            c=load(f); s=detect(low(c[1]),400); med=np.median(c,(1,2)); al,p,n,r,fl=align(c,ref,s)
            if n<120 or r>.6 or not .8<fl<1.5: return f,None,'REJECTED %d stars, residual %.2f, flux scale %.2f'%(n,r,fl)
            for i in range(3): al[i]-=smooth(blocks(al[i])-rb[i],al[i].shape)
            noise=1.4826*np.nanmedian(abs(np.diff(al[1][::5,::5],axis=1)))/2**.5; return f,(al,noise),'%d stars, residual %.2f, flux scale %.3f, noise %.2f, sky %s'%(n,r,fl,noise,np.round(med,1))
        except Exception as e: return f,None,'REJECTED (%s)'%e
    top=np.zeros((3,)+flat.shape,'f4'); wsum=np.zeros_like(top); used=0
    with ThreadPoolExecutor(o.workers) as ex:
        for g in range(0,len(F),o.group):
            A=[]; N=[]
            for f,res,msg in ex.map(job,F[g:g+o.group]):
                if o.test or res is None: print(f[-24:-4],msg,flush=True)
                if res: A.append(res[0]); N.append(res[1])
            if len(A)<3: print('group with fewer than 3 good frames skipped'); continue
            A=np.array(A); wt=(1/np.array(N)**2).astype('f4')[:,None,None,None]; sg=np.median(N)*1.2
            def comb(j):
                q=A[:,:,j:j+100]; md=np.nanmedian(q,0); ok=abs(q-md)<4*np.sqrt(sg**2+(.12*md.clip(0))**2+md.clip(0)/.768); W=ok*wt
                top[:,j:j+100]+=np.where(ok,q*wt,0).sum(0); wsum[:,j:j+100]+=W.sum(0)
            list(ex.map(comb,range(0,flat.shape[0],100))); used+=len(A); el=time.time()-t0; print('%d of %d frames done, %.1f min, about %.1f min left'%(min(g+o.group,len(F)),len(F),el/60,el/60*(len(F)/min(g+o.group,len(F))-1)),flush=True)
    h=fits.getheader(F[mid]); e=h['EXPTIME']; h['NCOMBINE']=used; h['EXPTIME']=e*used; h['COVERMAX']=float(wsum.max()); out=np.where(wsum>.5*np.median(wsum),top/np.maximum(wsum,1e-9),np.nan); fits.writeto(o.output,out.astype('f4'),h,overwrite=True)
    print('saved %s: %d frames, %.1f minutes of exposure'%(o.output,used,e*used/60))
if __name__=='__main__': main()
