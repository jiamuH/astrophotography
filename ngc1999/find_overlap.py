"""Every frame on both drives whose field can overlap the NGC 1999 picture. Header pointing only (fast), then grouped."""
import os,re,collections,json,time; from concurrent.futures import ThreadPoolExecutor
T=time.time(); F=[]
for R in ('/Volumes/Jiamu12/asiair_data','/Volumes/Jiamu11/ASIAIR_data'):
    for d,s,f in os.walk(R):
        if re.search(r'Moon|Flat|Dark|Bias|solar|Video|MW_mosaic|RECYCLE|astrometry',d): s[:]=[]; continue
        F+=[os.path.join(d,q) for q in f if q.lower().endswith(('.fit','.fits')) and not q.startswith('._')]
print(len(F),'frames',flush=True)
def hd(f):
    with open(f,'rb') as g: b=g.read(11520).decode('latin1')
    h={}
    for i in range(0,len(b)-79,80):
        c=b[i:i+80]
        if c[:3]=='END': break
        if c[8]=='=': h[c[:8].strip()]=c[10:].split('/')[0].strip(" '")
    return f,h
G=collections.defaultdict(list)
with ThreadPoolExecutor(8) as p:
    for f,h in p.map(hd,F):
        try: ra,de=float(h.get('CRVAL1',h.get('RA'))),float(h.get('CRVAL2',h.get('DEC')))
        except (TypeError,ValueError): continue
        if abs(ra-84.2)<3.8 and abs(de+6.7)<3.2: G[(os.path.dirname(f).split('ata/',1)[1],h.get('DATE-OBS','')[:10],h.get('EXPTIME'),h.get('GAIN'),h.get('NAXIS1'),'CRVAL1' in h,round(ra*2)/2,round(de*2)/2)].append(f)
for k,v in sorted(G.items()): print(len(v),*k)
json.dump([[list(k),v] for k,v in G.items()],open('overlap_files.json','w')); print('%.0f s'%(time.time()-T))
