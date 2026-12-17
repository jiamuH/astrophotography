"""Delete the WBPP intermediate .xisf files (calibrated, debayered, registered) listed in xisf_inventory.csv, after checking again, file by file,
that the raw .fit frame each was made from exists on a connected drive and is a real file (over 1 MB). Masters and other .xisf files are kept.
Folders left empty afterwards are removed.
  python3 delete_intermediate_xisf.py            dry run: counts and sizes only
  python3 delete_intermediate_xisf.py --delete   delete
  --root /Volumes/Jiamu11    use that drive's list (xisf_inventory_Jiamu11.csv, made by xisf_inventory.py --root)"""
import os,re,csv,sys
RAW=['/Volumes/Jiamu12/asiair_data','/Volumes/Jiamu11/ASIAIR_data','/Volumes/Jiamu10/ASI2600MC']
here=os.path.dirname(os.path.abspath(__file__)); go='--delete' in sys.argv
ROOT=sys.argv[sys.argv.index('--root')+1].rstrip('/') if '--root' in sys.argv else '/Volumes/Jiamu12/asiair_data'
LIST='xisf_inventory.csv' if '--root' not in sys.argv else 'xisf_inventory_%s.csv'%ROOT.strip('/').split('/')[1]
raw=set()
for r in RAW:
    if os.path.isdir(r):
        for d,_,fs in os.walk(r): raw.update(f[:-4] for f in fs if f.endswith('.fit') and not f.startswith('._') and os.path.getsize(os.path.join(d,f))>1e6)
R=[r for r in csv.DictReader(open(os.path.join(here,LIST))) if r['kind'] in ('calibrated','debayered','registered')]
done=kept=0; size=0; dirs=set()
for r in R:
    p=r['path']; f=os.path.basename(p); src=re.match(r'(.*?)(_c(_cc)?(_d)?(_r)?(_\w+)?)\.xisf$',f)
    if not os.path.exists(p): continue
    if not src or src.group(1) not in raw: kept+=1; print('kept, raw frame not found:',p); continue
    size+=os.path.getsize(p); done+=1; dirs.add(os.path.dirname(p))
    if go: os.remove(p)
print('%s %d files, %.1f GB; %d kept because their raw frame was not found'%('deleted' if go else 'would delete',done,size/2**30,kept))
if go:
    gone=0
    for d in sorted(dirs,key=len,reverse=True):
        while d.startswith(ROOT+'/') and d!=ROOT and os.path.isdir(d):
            left=[x for x in os.listdir(d) if not x.startswith('._') and x!='.DS_Store']
            if left: break
            for x in os.listdir(d): os.remove(os.path.join(d,x))
            os.rmdir(d); gone+=1; d=os.path.dirname(d)
    print('removed %d empty folders'%gone)
