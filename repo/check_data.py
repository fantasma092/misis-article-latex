from prepare import load, root
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from itertools import combinations

def audit_files():
    ds=load()
    seen=defaultdict(list)
    for split,names in ds.items():
        assert set(p.name for p in (root/'images'/split).glob('*.jpg'))==set(names)
        for n,gt in names.items():
            image=root/'images'/split/n
            seen[sha256(image.read_bytes()).digest()].append((split,n))
            rows=(root/'labels'/split/image.with_suffix('.txt').name).read_text().splitlines()
            assert len(rows)==len(gt)
            for row,target in zip(rows,gt):
                cls,x,y,w,h=map(float,row.split())
                mapped=((x-w/2)*1920,(y-h/2)*1080,w*1920,h*1080)
                assert cls==0 and max(abs(a-b) for a,b in zip(mapped,target))<1e-5
    dup=[g for g in seen.values() if len(g)>1]
    print('distinct jpeg',len(seen),'repeated groups',len(dup))
    for group in dup: print(group)
    for a,b in combinations(ds,2):
        print(a,b,'shared contents',sum({a,b}<={s for s,n in g} for g in dup))
    for n in Path('repo/pick60.txt').read_text().splitlines():
        assert n in ds['train']
    print('OK')
if __name__=='__main__': audit_files()
