"""Look for copies of a card's raw photos under any name: same size first, then the first 256 KB (holds the capture time and preview). Reads only.
Usage: python3 find_by_capture_time.py CARD FOLDER [FOLDER ...]"""
import os,sys,time,hashlib
from collections import defaultdict,Counter
def walk(root):
    for r,d,f in os.walk(root):
        d[:]=[x for x in d if not x.startswith('.')]
        for x in f:
            if x.upper().endswith('.ARW') and not x.startswith('.'): yield os.path.join(r,x)
h=lambda p:hashlib.md5(open(p,'rb').read(262144)).hexdigest()
card=list(walk(sys.argv[1])); sz={os.path.getsize(p) for p in card}; print(len(card),'raw photos,',len(sz),'different sizes'); t0=time.time(); C=Counter(); cand=[]
for root in sys.argv[2:]:
    for p in walk(root):
        s=os.stat(p); C[os.path.dirname(p),time.strftime('%Y-%m',time.localtime(s.st_mtime))]+=1
        if s.st_size in sz and time.strftime('%Y-%m',time.localtime(s.st_mtime))>='2026-08': cand.append(p)
for k,n in sorted(C.items()):
    if k[1]>='2026-07': print('  raw photos from July 2026 on:',*k,n)
H={h(p):p for p in card[::25]}; n=0
for p in cand:
    if time.time()-t0>80: print('stopped early'); break
    n+=h(p) in H
print('same-size candidates from August on:',len(cand),'| matches with',len(H),'sampled card photos:',n)
