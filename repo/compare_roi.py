"""Sensitivity checks and marginal coverage. Selection uses train only."""
from pathlib import Path
from itertools import combinations
import csv,json
import numpy as np
from roi_checks import time_groups
from roi_study import SEED,mask,label,draw,pct,validation,indicators,hits,video,groups
OUT=Path('private/roi72')

def write(file,rows):
    with (OUT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def time_check(names,x):
    baseline=mask(np.argsort(-x.sum(0),kind='stable')[:4])
    out=[]
    for seconds in [30,60]:
        blocks,near=time_groups(names,seconds)
        write(f'close{seconds}.csv',near)
        sums=np.array([x[g].sum(0) for g in blocks])
        rng=np.random.default_rng(SEED+seconds)
        for n in [20,40,60,72]:
            scores=draw(rng,blocks,n,True)@sums
            order=np.argsort(-scores,axis=1,kind='stable')[:,:4]
            out.append(dict(seconds=seconds,blocks=len(blocks),n=n,
                            exact=pct(((1<<order).sum(1)==baseline).mean())))
    write('temporal.csv',out)
    print('temporal',out)

def best(train,k):
    # Train-only maximum coverage with lexicographic tie breaking.
    return max(combinations(range(8),k),key=lambda ids:int(hits(train,mask(ids)).sum()))

def study():
    d=json.loads(Path('data/training.json').read_bytes())
    videos={i['id']:video(i['file_name']) for i in d['images']}
    ann=[r for r in d['annotations'] if r['bbox'][2]*r['bbox'][3]<1024]
    train=indicators([r['bbox'] for r in ann])[0]
    vp=np.array([videos[r['image_id']] for r in ann])
    _,small,(val,_,_)=validation()
    val=val[small]
    names=Path('repo/pick72.txt').read_text().splitlines()
    data=json.loads((OUT/'combined.json').read_bytes())
    x=np.array([[int(i in data[n]['indices']) for i in range(8)] for n in names])
    print('extra',x[60:].sum(0),'total',x.sum(0))
    time_check(names,x)
    rows=[]
    for n in (60,72):
        order=np.argsort(-x[:n].sum(0),kind='stable')
        for k in (3,4,5):
            ids=order[:k]
            rows.append((f'freq{n}',ids))
    rows.extend([('bottom',range(4,8)),('bottom_left',[0,4,5,6,7])])
    for k in (4,5):
        winner=best(train,k)
        rows.append(('max_train',winner))
        print('train',k,label(winner),'same after removing one recording',
              sum(best(train[vp!=key],k)==winner for key in set(vp)),len(set(vp)))
    table=[]
    for mode,ids in rows:
        m=mask(ids)
        table.append(dict(method=mode,k=len(ids),tiles=label(ids),train=int(hits(train,m).sum()),
            train_pct=pct(hits(train,m).mean()),val=int(hits(val,m).sum()),val_pct=pct(hits(val,m).mean())))
    write('modes.csv',table)
    marginal=[]
    for ids in [[4,5,7],list(range(4,8))]:
        prior=hits(val,mask(ids))
        for i in range(8):
            inside=hits(val,1<<i)
            marginal.append(dict(base=label(ids),base_hits=int(prior.sum()),tile=i+1,
                total=int(inside.sum()),already=int((prior&inside).sum()),added=int((~prior&inside).sum())))
    write('increment.csv',marginal)
if __name__=='__main__': study()
