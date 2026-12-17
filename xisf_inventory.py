"""Inventory of PixInsight .xisf files under asiair_data: what kind each is (from its WBPP name suffix or folder), its size, and whether the raw
.fit frame it was made from still exists on a connected drive (same name before the suffix). Reads only; deletes nothing.
  python3 xisf_inventory.py                 summary by folder and kind; full list saved to xisf_inventory.csv
  python3 xisf_inventory.py --root /Volumes/Jiamu11     another drive or folder; list saved to xisf_inventory_<drive>.csv
Kinds: calibrated (_c), debayered (_c_d), registered (_c_d_r or a 'registered' folder), master (master* or a 'master' folder),
drizzle-integrated or other (everything else, for example integrations and processed images)."""
import os,re,csv,sys,collections
ROOT=sys.argv[sys.argv.index('--root')+1] if '--root' in sys.argv else '/Volumes/Jiamu12/asiair_data'; RAW=[ROOT,'/Volumes/Jiamu11/ASIAIR_data','/Volumes/Jiamu10/ASI2600MC']
raw=set()
for r in RAW:
    if not os.path.isdir(r): continue
    for d,_,fs in os.walk(r):
        raw.update(f[:-4] for f in fs if f.endswith('.fit') and not f.startswith('._') and os.path.getsize(os.path.join(d,f))>1e6)   # empty or truncated copies do not count
def kind(path,f):
    low=path.lower(); b=f[:-5]
    if 'master' in f.lower() or '/master' in low: return 'master',None
    m=re.match(r'(.*?)(_c(_cc)?(_d)?(_r)?(_\w+)?)$',b)
    if '/registered' in low or (m and m.group(5)): k='registered'
    elif '/debayered' in low or (m and m.group(4)): k='debayered'
    elif '/calibrated' in low or (m and m.group(1)!=b): k='calibrated'
    else: return 'other',None
    return k,(m.group(1) if m else b)
rows=[]
for d,_,fs in os.walk(ROOT):
    for f in fs:
        if not f.endswith('.xisf') or f.startswith('._'): continue
        p=os.path.join(d,f); k,src=kind(d,f); top='/'.join(os.path.relpath(p,ROOT).split('/')[:2])
        rows.append(dict(folder=top,kind=k,raw_exists='' if src is None else ('yes' if src in raw else 'no'),bytes=os.path.getsize(p),path=p))
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'xisf_inventory.csv' if '--root' not in sys.argv else 'xisf_inventory_%s.csv'%ROOT.strip('/').split('/')[1])
with open(out,'w',newline='') as fh: w=csv.DictWriter(fh,list(rows[0])); w.writeheader(); w.writerows(rows)
S=collections.defaultdict(lambda:[0,0])
for r in rows: s=S[(r['folder'],r['kind'],r['raw_exists'])]; s[0]+=r['bytes']; s[1]+=1
print('%-40s %-11s %-10s %8s %6s'%('folder','kind','raw frame','GB','files'))
for (fo,k,e),(b,n) in sorted(S.items(),key=lambda kv:-kv[1][0]):
    if b>1e9: print('%-40s %-11s %-10s %8.1f %6d'%(fo,k,{'yes':'exists','no':'MISSING','':'-'}[e],b/2**30,n))
print('total %.1f GB in %d files; full list in %s'%(sum(r['bytes'] for r in rows)/2**30,len(rows),out))
