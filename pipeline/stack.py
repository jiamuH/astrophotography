"""Align and combine every light frame of one target, from any number of nights -> <target folder>/<name>_stack.fits (red, green, blue; linear).
  python3 -m pipeline.stack "M 96"                          all folders named M 96 (spaces, case and _ - ignored) on the drive (and OTHER_DATA drives if connected)
  python3 -m pipeline.stack "M 96" --nights 2026-01-15      only frames from these UTC dates (several allowed)
  python3 -m pipeline.stack --folder PATH --folder PATH     explicit folders
  python3 -m pipeline.stack "M 96" --list                   list the frames found and the masters each set gets, then stop
Each frame: master dark of its exposure and gain (or the bias), flat of its filter nearest in date, hot pixels repaired, debayered
(pipeline.calibration chooses; --zero subtracts a constant instead of darks and bias).
Reference: the clearest of up to nine frames spread over the longest exposure (brightest stars after allowing for exposure and gain);
--reference TEXT picks it by name. Frames are aligned on stars (affine); a frame that fails is tried again turned 180 degrees
(the other side of the meridian). Each frame's sky is matched to the reference, its brightness scaled to the reference's stars, and frames
are combined weighted by 1/noise^2 after rejecting pixels far from the median. A frame is rejected with fewer than 120 matched stars,
a residual above 0.6 px, or star brightness outside 0.67-1.25 of that expected from its exposure and gain (cloud).
Before that, every frame's star shape is measured (pipeline.quality, saved next to the output as <output>_frame_quality.csv) and a frame is left out when its stars
are trailed or blurred: roundness (short axis / long axis) below --round (default 0.75) or width above --wide (default 1.3) times the median width.
Pointing: a frame whose header pointing is more than --max-offset degrees (default 0.5) from the median of all frames is left out (misfiled frames).
Mosaics: --mosaic NAME writes to <NAME>/<panel name>/<panel name>_stack.fits, one folder per panel, for pipeline.mosaic.
--include-sorted also searches sorted_data when finding folders by name.
Other options: --test (12 frames spread over the set, output ends in _test), --filter rgb|nb, --group, --workers, --output, --name"""
import warnings; warnings.filterwarnings('ignore')
import os,re,glob,time,argparse,numpy as np
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
from . import DATA,OTHER_DATA,ROOT
from .core import debayer,detect,align,blocks,smooth
from . import calibration as cal
SKIPDIRS=('Calibration_data','sorted_data','solar_videos')
norm=lambda s:re.sub(r'[\s_\-]','',s).lower()

def find(target,include_sorted=False):
    """Folders on the drive whose name matches the target and that hold light frames, oldest night first."""
    out=[]; skip=[x for x in SKIPDIRS if not (include_sorted and x=='sorted_data')]
    for d,sub,files in (x for root in [DATA]+[q for q in OTHER_DATA if os.path.isdir(q)] for x in os.walk(root)):
        sub[:]=sorted(x for x in sub if x not in skip and not x.startswith('.'))
        if norm(os.path.basename(d))==norm(target) and any(f.startswith('Light') and f.endswith('.fit') for f in files): out.append(d)
    return out

def frames(folders,nights=None):
    """Light frames in folder order, by name within a folder (as the ASIAIR numbers them); a file name seen before is a copy and is skipped."""
    F=[]; seen=set()
    for d in folders:
        for f in sorted(glob.glob(glob.escape(d)+'/Light*.fit')):
            b=os.path.basename(f)
            if b in seen: continue
            seen.add(b); F.append(f)
    H={f:fits.getheader(f) for f in F}
    if nights: F=[f for f in F if H[f]['DATE-OBS'][:10] in nights]
    return F,H

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); a=ap.add_argument
    a('target',nargs='?'); a('--folder',action='append'); a('--nights',nargs='+'); a('--list',action='store_true'); a('--test',action='store_true')
    a('--reference'); a('--round',type=float,default=.75); a('--wide',type=float,default=1.3); a('--filter',default='rgb'); a('--zero',type=float); a('--group',type=int,default=24); a('--workers',type=int,default=8); a('--output'); a('--name'); a('--mosaic'); a('--include-sorted',action='store_true'); a('--max-offset',type=float,default=.5)
    o=ap.parse_args(); t0=time.time()
    folders=o.folder or find(o.target,o.include_sorted); assert folders,'no folder with light frames named %r'%o.target
    F,H=frames(folders,o.nights); assert F,'no frames'
    name=o.name or norm(o.target or os.path.basename(folders[0])); out=o.output or (os.path.join(ROOT,o.mosaic,name,name+'_stack.fits') if o.mosaic else os.path.join(ROOT,name,name+'_stack.fits'))
    P=np.array([(H[f].get('RA',np.nan),H[f].get('DEC',np.nan)) for f in F],float)
    if np.isfinite(P).all() and len(F)>2:
        m=np.median(P,0); off=np.hypot((P[:,0]-m[0])*np.cos(np.radians(m[1])),P[:,1]-m[1]); far=off>o.max_offset
        for f,d in zip(np.array(F)[far],off[far]): print('  left out, pointed %.2f deg from the other frames: %s'%(d,os.path.basename(f)))
        F=[f for f,x in zip(F,far) if not x]
    from .quality import measure; import csv; Q=measure(F,o.workers); qf=out.replace('.fits','')+'_frame_quality.csv'; os.makedirs(os.path.dirname(qf),exist_ok=True)
    with open(qf,'w',newline='') as fh: w=csv.DictWriter(fh,list(Q[0])); w.writeheader(); w.writerows(Q)
    mw=np.median([q['width'] for q in Q]); bad=[(f,q) for f,q in zip(F,Q) if q['roundness']<o.round or q['width']>o.wide*mw]
    print('star shape of %d frames: median width %.2f px, median roundness %.2f; left out as trailed or blurred: %d'%(len(Q),mw,np.median([q['roundness'] for q in Q]),len(bad)))
    for f,q in bad: print('  %s  %s  roundness %.2f  width %.2f px'%(os.path.basename(f)[-30:-4],q['date'][:16],q['roundness'],q['width']))
    F=[f for f in F if f not in {b[0] for b in bad}]
    if o.test: F=F[::max(len(F)//12,1)][:12]; o.group=6
    if o.test: out=out.replace('.fits','_test.fits')
    C={}; sets={}
    for f in F:
        h=H[f]; k=(h['EXPTIME'],h['GAIN'],h['DATE-OBS'][:10])
        if k not in C: C[k]=cal.choose(h,o.filter)
        sets.setdefault(k[:2]+tuple(C[k][m] for m in ('dark','bias','flat','hot')),[]).append(f)
    print('%d frames in %d folder(s): %s'%(len(F),len(folders),'; '.join(d.replace(DATA,'').replace('/Volumes/','') for d in folders)))
    for k,v in sets.items():
        nights=sorted({H[f]['DATE-OBS'][:10] for f in v}); b=lambda p:p and os.path.basename(p)
        print('  %3d frames, %g s, gain %d, nights %s: dark %s, bias %s, flat %s, hot pixels from %s'%(len(v),k[0],k[1],', '.join(nights),b(k[2]) if o.zero is None else 'none (constant %g)'%o.zero,b(k[3]),b(k[4]),b(k[5])))
    if o.list: return
    choice={f:C[(H[f]['EXPTIME'],H[f]['GAIN'],H[f]['DATE-OBS'][:10])] for f in F}
    signal=lambda f:H[f]['EXPTIME']/H[f].get('EGAIN',1.)     # counts expected per unit of light
    def load(f):
        sub,flat,bad=cal.load_masters(choice[f],o.zero); y,x=np.where(bad); k=(x>1)&(x<flat.shape[1]-2)&(y>1)&(y<flat.shape[0]-2); y,x=y[k],x[k]
        d=(fits.getdata(f).astype('f4')-sub)/flat; d[y,x]=np.median([d[y-2,x],d[y+2,x],d[y,x-2],d[y,x+2]],0); return debayer(d)
    low=lambda c:c-np.median(c)
    def place(f,ref):
        """Aligned planes and numbers for frame f; tried turned 180 degrees if it does not align as it is."""
        c=load(f); s=detect(low(c[1]),400); turned=False
        try: res=align(c,ref,s)
        except Exception: res=None
        if res is None or res[2]<120 or res[3]>.6:
            c=np.ascontiguousarray(c[:,::-1,::-1]); s=s.copy(); s[:,0]=c.shape[2]-1-s[:,0]; s[:,1]=c.shape[1]-1-s[:,1]
            try: r2=align(c,ref,s)
            except Exception: r2=None
            if r2 is not None and (res is None or r2[2]>res[2]): res,turned=r2,True
        if res is None: raise ValueError('no alignment')
        return c,res,turned
    # reference
    if o.reference: R=[f for f in F if o.reference in os.path.basename(f)] or [f for d in folders for f in sorted(glob.glob(glob.escape(d)+'/Light*.fit')) if o.reference in os.path.basename(f)]; ref_f=R[0]
    else:
        E=max(H[f]['EXPTIME'] for f in F); cand=[f for f in F if H[f]['EXPTIME']==E]; cand=cand[::max(len(cand)//9,1)][:9]
        c0=load(cand[0]); r0=detect(low(c0[1]),400)
        cy,cx=np.array(c0.shape[1:])/2
        def light(f):
            if f==cand[0]: return 1.,0.,0.,False
            try: _,res,t=place(f,r0); sh=res[1].T@[cx,cy,1]-[cx,cy]; return (1/res[4] if res[2]>=120 else 0.),sh[0],sh[1],t
            except Exception: return 0.,0.,0.,True
        with ThreadPoolExecutor(o.workers) as ex: Q=list(ex.map(light,cand))
        L=[q[0]/signal(f) for q,f in zip(Q,cand)]; P=np.array([q[1:3] for q in Q])
        ok=[i for i,l in enumerate(L) if l>.97*max(L) and not Q[i][3]]     # clear enough and not turned: of these, the one pointed nearest the median, so the stack loses least at the edges
        m=np.median(P[[i for i in range(len(Q)) if not Q[i][3]]],0); ref_f=cand[min(ok,key=lambda i:np.hypot(*(P[i]-m)))]
        print('candidate shifts from the median pointing [px]: %s'%' '.join('%.0f'%np.hypot(*(P[i]-m)) if not Q[i][3] else 'turned' for i in range(len(Q))))
        print('reference chosen from %d frames, star brightness relative to the best: %s'%(len(cand),' '.join('%.2f'%(l/max(L)) for l in L)),flush=True)
    if ref_f not in choice: H[ref_f]=H.get(ref_f) or fits.getheader(ref_f); choice[ref_f]=cal.choose(H[ref_f],o.filter)   # named reference outside the selected frames
    if ref_f in F: F=[ref_f]+[f for f in F if f!=ref_f]     # reference first
    else: print('reference %s is outside the selected frames: used for alignment only, not stacked'%os.path.basename(ref_f),flush=True)
    c0=load(ref_f); ref=detect(low(c0[1]),400); rb=[blocks(q) for q in c0]; print('%d frames, reference %s, %d stars'%(len(F),os.path.basename(ref_f)[-30:-4],len(ref)),flush=True)
    def job(f):
        try:
            c,(al,p,n,r,fl),turned=place(f,ref); rel=fl*signal(f)/signal(ref_f); med=np.median(c,(1,2)); tag=', turned 180 degrees' if turned else ''
            if n<120 or r>.6 or not .8<rel<1.5: return f,None,'REJECTED %d stars, residual %.2f, star brightness %.2f of expected%s'%(n,r,1/rel,tag)
            for i in range(3): al[i]-=smooth(blocks(al[i])-rb[i],al[i].shape)
            noise=1.4826*np.nanmedian(abs(np.diff(al[1][::5,::5],axis=1)))/2**.5; return f,(al,noise,turned),'%d stars, residual %.2f, star brightness %.3f of expected, noise %.2f, sky %s%s'%(n,r,1/rel,noise,np.round(med,1),tag)
        except Exception as e: return f,None,'REJECTED (%s)'%e
    shape=c0.shape[1:]; top=np.zeros((3,)+shape,'f4'); wsum=np.zeros_like(top); used=0; nturn=0; rej=[]; expo=0.
    with ThreadPoolExecutor(o.workers) as ex:
        S=list(range(0,len(F),o.group))
        if len(S)>1 and len(F)-S[-1]<3: S.pop()      # a short last group joins the one before
        for g,e in zip(S,S[1:]+[len(F)]):
            A=[]; N=[]
            for f,res,msg in ex.map(job,F[g:e]):
                if o.test or res is None: print(os.path.basename(f)[-30:-4],msg,flush=True)
                if res: A.append(res[0]); N.append(res[1]); nturn+=res[2]; expo+=H[f]['EXPTIME']
                else: rej.append(os.path.basename(f))
            if len(A)<3: print('group with fewer than 3 good frames skipped'); rej+=['(group of %d skipped)'%len(A)]; expo-=sum(H[f]['EXPTIME'] for f in F[g:e] if os.path.basename(f) not in rej); continue
            A=np.array(A); wt=(1/np.array(N)**2).astype('f4')[:,None,None,None]; sg=np.median(N)*1.2
            def comb(j):
                q=A[:,:,j:j+100]; md=np.nanmedian(q,0); ok=abs(q-md)<4*np.sqrt(sg**2+(.12*md.clip(0))**2+md.clip(0)/.768); W=ok*wt
                top[:,j:j+100]+=np.where(ok,q*wt,0).sum(0); wsum[:,j:j+100]+=W.sum(0)
            list(ex.map(comb,range(0,shape[0],100))); used+=len(A); el=time.time()-t0; done=e
            print('%d of %d frames done, %.1f min, about %.1f min left'%(done,len(F),el/60,el/60*(len(F)/done-1)),flush=True)
    h=fits.getheader(ref_f); h['NCOMBINE']=used; h['EXPTIME']=expo; h['COVERMAX']=float(wsum.max())
    h['REFFRAME']=os.path.basename(ref_f)[-30:]; h['NTURNED']=(nturn,'frames turned 180 degrees')
    for k in sets: h.add_history('%g s gain %d: dark %s, flat %s'%(k[0],k[1],k[2] and os.path.basename(k[2]),os.path.basename(k[4])))
    os.makedirs(os.path.dirname(out),exist_ok=True); img=np.where(wsum>.5*np.median(wsum),top/np.maximum(wsum,1e-9),np.nan)
    fits.writeto(out,img.astype('f4'),h,overwrite=True)
    print('saved %s: %d of %d frames (%d turned 180 degrees), %.1f minutes of exposure%s'%(out,used,len(F),nturn,h['EXPTIME']/60,'; rejected: '+', '.join(rej) if rej else ''))

if __name__=='__main__': main()
