"""Master calibration frames: an index of all of them, making new ones, and choosing the right ones for a light frame.
  python3 -m pipeline.calibration                  show the index (calibration/masters.csv; made from the drive and the project if missing)
  python3 -m pipeline.calibration --rebuild        rebuild the index (keeps the 'use' and 'gain' you edited for files already listed)
  python3 -m pipeline.calibration --flat FOLDER    master flat from raw flats -> calibration/masterflat_<filter>_<date>.fits
  python3 -m pipeline.calibration --dark FOLDER    master dark from raw darks -> calibration/masterdark_<exposure>s_gain<gain>_<date>.fits
  python3 -m pipeline.calibration --choose FRAME   which masters a light frame gets
Options for making masters: --filter rgb|nb (default rgb), --test (every fifth frame, name ends in _test).
Masters made here are FITS with EXPTIME, GAIN, FILTER and DATE-OBS, so they are indexed without guessing. The PixInsight masters on the
drive do not record their gain; the index assumes 100 (all have the offset-50 level of about 501 counts) and says so in its note column.
Flats: bias subtracted, each Bayer colour normalised to 1; each exposure-time set is combined on its own (5 % clipping around the median).
Darks: mean after rejecting pixels more than 4 noise widths from the median, frame by frame."""
import os,re,csv,glob,time,struct,argparse,collections,numpy as np
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
from . import DATA,ROOT
from .core import read_xisf,hot_pixels,normalise_flat
INDEX=os.path.join(ROOT,'calibration','masters.csv'); COLS=['file','kind','exposure_s','gain','filter','date','use','note']
SKIP=('cloudbased','clonestamp','_test')      # master files listed but not used by default
ZERO=500.     # offset-50 level in counts, used when no dark or bias matches the gain

def _xisf_info(p):
    with open(p,'rb') as f: f.read(8); n=struct.unpack('<I',f.read(4))[0]; f.read(4); h=f.read(n).decode('utf8','replace')
    kw=dict(re.findall(r'<FITSKeyword name="([^"]+)" value="([^"]*)"',h)); ex=re.search(r'id="Instrument:FrameExposureTime"[^>]*value="([^"]+)"',h)
    return kw.get('IMAGETYP','').strip("' ").lower(),kw.get('DATE-OBS','').strip("'")[:10],float(ex[1]) if ex else None

def scan():
    """Rows for every master on the drive (Calibration_data) and in the project calibration folder."""
    rows=[]
    for p in sorted(glob.glob(DATA+'Calibration_data/*/*.xisf')+glob.glob(os.path.join(ROOT,'calibration','master*.fits'))):
        b=os.path.basename(p)
        if b.startswith('._'): continue
        note=[]
        if p.endswith('.xisf'):
            kind,date,ex=_xisf_info(p); kind=kind if kind in ('bias','dark','flat') else ('flat' if 'flat' in b.lower() else kind)
            if ex is None and kind=='dark': m=re.search(r'_(\d+)s',b); ex=float(m[1]) if m else None; note.append('exposure from file name')
            m=re.search(r'gain(\d+)',b,re.I); gain=int(m[1]) if m else 100
            if not m: note.append('gain not recorded, assumed 100')
        else:
            h=fits.getheader(p); kind=h.get('IMAGETYP','flat' if 'flat' in b else 'dark').lower(); date=str(h.get('DATE-OBS',''))[:10]; ex=h.get('EXPTIME'); gain=h.get('GAIN',100)
            if 'GAIN' not in h: note.append('gain not recorded, assumed 100')
        filt='nb' if re.search(r'_nb',b) else 'rgb'
        if kind=='bias': ex=0.
        use='no' if any(s in b for s in SKIP) else 'yes'
        if use=='no': note.append('variant or test file')
        if kind=='flat' and p.endswith('.xisf'): note.append('raw level, bias subtracted when loaded')
        rows.append(dict(file=p,kind=kind,exposure_s='' if ex is None else '%g'%ex,gain=gain,filter=filt if kind=='flat' else '',date=date,use=use,note='; '.join(note)))
    return rows

def index(rebuild=False):
    if os.path.exists(INDEX) and not rebuild: return list(csv.DictReader(open(INDEX)))
    old={r['file']:r for r in csv.DictReader(open(INDEX))} if os.path.exists(INDEX) else {}
    rows=scan()
    for r in rows:
        if r['file'] in old: r['use'],r['gain']=old[r['file']]['use'],old[r['file']]['gain']
    with open(INDEX,'w',newline='') as f: w=csv.DictWriter(f,COLS); w.writeheader(); w.writerows(rows)
    return [{k:str(v) for k,v in r.items()} for r in rows]

def _days(a,b): return abs((np.datetime64(a[:10])-np.datetime64(b[:10])).astype(int))

def choose(header,filt='rgb',rows=None):
    """Masters for a light frame: dark of the same exposure and gain (nearest date), else the bias; flat of the filter nearest in date;
    hot-pixel map from the dark of the same gain nearest in exposure. Returns a dict of file names (dark may be None)."""
    rows=[r for r in (rows or index()) if r['use']=='yes']; E=float(header['EXPTIME']); G=int(header['GAIN']); D=header['DATE-OBS'][:10]
    near=lambda L:min(L,key=lambda r:_days(r['date'],D))['file'] if L else None
    dark=near([r for r in rows if r['kind']=='dark' and int(r['gain'])==G and abs(float(r['exposure_s'])-E)<.01])
    bias=near([r for r in rows if r['kind']=='bias' and int(r['gain'])==G])
    flat=near([r for r in rows if r['kind']=='flat' and r['filter']==filt])
    darks=[r for r in rows if r['kind']=='dark' and int(r['gain'])==G]
    darks=darks or [r for r in rows if r['kind']=='dark']     # no dark at this gain: hot pixels from any gain
    hot=dark or (min(darks,key=lambda r:(abs(float(r['exposure_s'])-E),_days(r['date'],D)))['file'] if darks else None)
    return dict(dark=dark,bias=bias,flat=flat,hot=hot,flat_days=_days([r for r in rows if r['file']==flat][0]['date'],D) if flat else None)

def _read(p): return read_xisf(p)[0][0].astype('f4')*65535 if p.endswith('.xisf') else fits.getdata(p).astype('f4')
_cache={}
def load_masters(c,zero=None):
    """Arrays for a choose() result: (level to subtract, normalised flat, hot-pixel map). zero = a constant instead of dark/bias."""
    key=(c['dark'],c['bias'],c['flat'],c['hot'],zero)
    if key not in _cache:
        if zero is None and not (c['dark'] or c['bias']): zero=ZERO; print('no dark or bias at this gain: subtracting the constant %g'%ZERO,flush=True)
        sub=np.float32(zero) if zero is not None else _read(c['dark'] or c['bias'])
        f=_read(c['flat'])
        if c['flat'].endswith('.xisf'): f=f-_read(c['bias'])     # PixInsight flats on the drive are stored with the bias level in
        _cache[key]=(sub,normalise_flat(f),hot_pixels(_read(c['hot'])))
    return _cache[key]

def _group(files):
    G=collections.defaultdict(list)
    for f in files: G['%g'%fits.getheader(f)['EXPTIME']].append(f)
    return G

def make_flat(folder,filt,test):
    F=sorted(glob.glob(glob.escape(folder)+'/Flat*.fit')); assert F,'no Flat*.fit in '+folder; h=fits.getheader(F[0])
    bias=_read(choose(dict(EXPTIME=0,GAIN=h['GAIN'],**{'DATE-OBS':h['DATE-OBS']}))['bias']); print('%d flats, bias level %.1f'%(len(F),np.median(bias)),flush=True); t0=time.time()
    def norm(a):
        lv=[]
        for i in (0,1):
            for j in (0,1): m=float(np.median(a[i::2,j::2][600:1500:3,1000:2100:3])); a[i::2,j::2]/=m; lv.append(m)
        return a,lv
    S=[]; N=[]
    with ThreadPoolExecutor(4) as ex:
        for k,v in sorted(_group(F).items(),key=lambda kv:float(kv[0])):
            v=v[::5] if test else v; R=list(ex.map(lambda f:norm(fits.getdata(f).astype('f4')-bias),v)); q=np.stack([r[0] for r in R]); lv=np.array([r[1] for r in R]); out=np.empty(q.shape[1:],'f4')
            def comb(y): c=q[:,y:y+200]; md=np.median(c,0); ok=abs(c-md)<.05; out[y:y+200]=(c*ok).sum(0)/np.maximum(ok.sum(0),1)
            list(ex.map(comb,range(0,q.shape[1],200))); S.append(out); N.append(len(v)); print('%-6s s  %3d frames, levels above bias (four colour pixels) first %s last %s  [%.0f s]'%(k,len(v),lv[0].round(),lv[-1].round(),time.time()-t0),flush=True)
    M,_=norm(np.average(S,axis=0,weights=N).astype('f4')); d=h['DATE-OBS'][:10]
    n=os.path.join(ROOT,'calibration','masterflat_%s_%s%s.fits'%(filt,d,'_test' if test else ''))
    fits.writeto(n,M,fits.Header(dict(IMAGETYP='flat',FILTER=filt,GAIN=h['GAIN'],NCOMBINE=sum(N),**{'DATE-OBS':d},COMMENT='bias subtracted, each Bayer colour normalised to 1')),overwrite=True); return n

def make_dark(folder,test):
    F=sorted(glob.glob(glob.escape(folder)+'/Dark*.fit')); assert F,'no Dark*.fit in '+folder; G=_group(F); assert len(G)==1,'several exposure times: %s'%list(G)
    F=F[::5] if test else F; h=fits.getheader(F[0]); q=np.stack([fits.getdata(f).astype('f4') for f in F]); out=np.empty(q.shape[1:],'f4'); print('%d darks of %g s'%(len(F),h['EXPTIME']),flush=True)
    def comb(y):
        c=q[:,y:y+200]; md=np.median(c,0); s=1.4826*np.median(abs(c-md),0)+1; ok=abs(c-md)<4*s; out[y:y+200]=(c*ok).sum(0)/np.maximum(ok.sum(0),1)
    with ThreadPoolExecutor(4) as ex: list(ex.map(comb,range(0,q.shape[1],200)))
    d=h['DATE-OBS'][:10]; n=os.path.join(ROOT,'calibration','masterdark_%gs_gain%d_%s%s.fits'%(h['EXPTIME'],h['GAIN'],d,'_test' if test else ''))
    fits.writeto(n,out,fits.Header(dict(IMAGETYP='dark',EXPTIME=h['EXPTIME'],GAIN=h['GAIN'],NCOMBINE=len(F),**{'CCD-TEMP':h.get('CCD-TEMP'),'DATE-OBS':d})),overwrite=True); return n

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); a=ap.add_argument
    a('--rebuild',action='store_true'); a('--flat'); a('--dark'); a('--choose'); a('--filter',default='rgb'); a('--test',action='store_true'); o=ap.parse_args()
    if o.flat: print('saved',make_flat(o.flat,o.filter,o.test)); index(True)
    elif o.dark: print('saved',make_dark(o.dark,o.test)); index(True)
    elif o.choose:
        h=fits.getheader(o.choose); c=choose(h,o.filter); print('%s: %g s, gain %d, %s'%(os.path.basename(o.choose),h['EXPTIME'],h['GAIN'],h['DATE-OBS'][:10]))
        for k in ('dark','bias','flat','hot'): print('  %-4s %s'%(k,c[k] and os.path.basename(c[k])))
        print('  flat taken %d days from the frame'%c['flat_days'])
    else:
        for r in index(o.rebuild): print('%-4s %-5s %6s s  gain %-4s %-4s %s  %-45s %s'%(r['use'],r['kind'],r['exposure_s'],r['gain'],r['filter'],r['date'],os.path.basename(r['file']),r['note']))
