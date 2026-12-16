"""For each photo on a card, look for a same-size file (any name) in the given folders. Reads only.
Usage: python3 find_copies_by_size.py CARD_FOLDER FOLDER [FOLDER ...]"""
import os,sys
from collections import defaultdict,Counter
def walk(r):
    for d,ds,fs in os.walk(r):
        ds[:]=[x for x in ds if not x.startswith('.')]
        for x in fs:
            if x.upper().endswith('.CR2') and not x.startswith('.'):
                p=os.path.join(d,x)
                try: yield p,os.path.getsize(p)
                except OSError: pass
S=defaultdict(list); tot=Counter()
for r in sys.argv[2:]:
    for p,s in walk(r): S[s].append(p); tot[os.path.dirname(p)]+=1
print('CR2 files found elsewhere:'); [print(' ',n,d) for d,n in tot.items()]
same=ren=0; none=[]; where=Counter()
for p,s in sorted(walk(sys.argv[1])):
    m=[q for q in S[s] if os.path.basename(q)==os.path.basename(p)]
    if m: same+=1; where[os.path.dirname(m[0])]+=1
    elif S[s]: ren+=1
    else: none.append(os.path.basename(p))
print('same name and size',same,dict(where)); print('same size, other name',ren); print('no candidate',len(none),none[:1],none[-1:])
