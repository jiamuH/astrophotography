"""Compare 24 blocks of 1 MB spread over each video and photo on a card with same-name, same-size copies (or same-size renamed ones). Reads only.
Usage: python3 compare_contents.py CARD FOLDER [FOLDER ...]"""
import os,sys
from collections import defaultdict
M=1<<20; E=('.MP4','.ARW','.MOV','.JPG','.HIF','.FIT'); S=defaultdict(list); card=sys.argv[1]
def walk(root):
    for r,d,f in os.walk(root):
        d[:]=[x for x in d if not x.startswith('.') and x!='THMBNL']
        for x in f:
            if not x.startswith('.'): yield os.path.join(r,x)
files=[p for p in walk(card) if p.upper().endswith(E)]; sizes={os.path.getsize(p) for p in files}
for root in sys.argv[2:]:
    for p in walk(root):
        try: s=os.path.getsize(p)
        except OSError: continue
        if s in sizes: S[s].append(p)
def same(a,b,s):
    with open(a,'rb') as f,open(b,'rb') as g:
        for k in range(24):
            o=max(0,int((s-M)*k/23)); f.seek(o); g.seek(o)
            if f.read(M)!=g.read(M): return False
    return True
good=0
for a in sorted(files):
    s=os.path.getsize(a)
    if any(same(a,b,s) for b in sorted(S[s],key=lambda b:os.path.basename(b)!=os.path.basename(a))): good+=1
    else: print('NO IDENTICAL COPY:',a,'%.2f GB'%(s/1e9))
print('identical at all checked points:',good,'of',len(files))
