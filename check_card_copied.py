"""Are all files of a memory card also on another disk (same name and size)? Usage: python3 check_card_copied.py CARD FOLDER [FOLDER ...]   Reads only."""
import os,sys,time
from collections import defaultdict,Counter
card=sys.argv[1]; files=[]
for r,d,f in os.walk(card):
    d[:]=[x for x in d if not x.startswith('.')]
    for x in f:
        if not x.startswith('.'): p=os.path.join(r,x); s=os.stat(p); files.append((p,x,s.st_size,s.st_mtime))
print(len(files),'files, %.1f GB'%(sum(x[2] for x in files)/1e9)); g=defaultdict(list)
for x in files: g[os.path.relpath(os.path.dirname(x[0]),card),os.path.splitext(x[1])[1].upper()].append(x)
day=lambda t:time.strftime('%Y-%m-%d',time.localtime(t))
for k,v in sorted(g.items()): print('  ',*k,len(v),'files %.1f GB'%(sum(x[2] for x in v)/1e9),day(min(x[3] for x in v)),'to',day(max(x[3] for x in v)),min(x[1] for x in v),max(x[1] for x in v))
want={(x[1],x[2]) for x in files}; names={x[1] for x in files}; found=defaultdict(set); t0=time.time(); stop=False
for root in sys.argv[2:]:
    for r,d,f in os.walk(root):
        d[:]=[x for x in d if x not in('node_modules','.git','.Trash') and not (x.startswith('.') )]
        for x in f:
            if x in names:
                try: s=os.path.getsize(os.path.join(r,x))
                except OSError: continue
                if (x,s) in want: found[x,s].add(r)
        if time.time()-t0>95: stop=True; break
    if stop: break
miss=[x for x in files if (x[1],x[2]) not in found]; print('search finished' if not stop else 'SEARCH STOPPED EARLY (time limit)','| with a copy:',len(files)-len(miss),'| without:',len(miss))
for k,n in Counter(r for s in found.values() for r in s).most_common(12): print('   copies in',k,n)
c=Counter((os.path.relpath(os.path.dirname(x[0]),card),day(x[3]),os.path.splitext(x[1])[1].upper()) for x in miss); [print('   MISSING',*k,n) for k,n in sorted(c.items())[:40]]
