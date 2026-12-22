"""Compare already saved predictions on paired validation frames, no GPU."""
from pathlib import Path
import json,sys,csv
from collections import defaultdict,Counter
import numpy as np
from roi_study import video,SEED,N
from tiles import grid

def locations(mode,rank):
    if mode.startswith('whole'): return [(0,0,1920,1080)]
    boxes=grid(1920,1080)
    fixed={'full':range(8),'bottom':range(4,8),'bottom_plus_left':[0,4,5,6,7]}
    ids=fixed[mode] if mode in fixed else rank[:int(mode[1:])]
    return [boxes[i] for i in ids]

def visible(gt,boxes):
    x,y,u,v,_=gt
    if any(a<=x and b<=y and u<=c and v<=d for a,b,c,d in boxes): return 'inside'
    if any(x<c and y<d and u>a and v>b for a,b,c,d in boxes): return 'partial'
    return 'outside'

def paired(a,b):
    assert a['truth']==b['truth'] and a['name']==b['name']
    small={i for i,(x,y,u,v,_) in enumerate(a['truth']) if (u-x)*(v-y)<1024}
    first=small-set(a['misses'])
    second=small-set(b['misses'])
    return first-second,second-first,len(small)

def run(stage):
    assert stage in ('smoke','val','test')
    folder=Path('runs/evaluation')
    report=json.loads((folder/f'{stage}.json').read_text())
    rank=report['rank']
    modes=list(report['stats'])
    data=defaultdict(dict)
    with (folder/f'{stage}.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            assert row['mode'] not in data[row['name']]
            data[row['name']][row['mode']]=row
    assert all(set(d)==set(modes) for d in data.values())
    if stage=='val':
        assert set(data)=={Path(n).name for n in Path('data/main_val.txt').read_text().splitlines()}
    vids=sorted({video(n) for n in data})
    weights=np.random.default_rng(SEED).multinomial(len(vids),np.ones(len(vids))/len(vids),size=N)
    pairs=[('whole640','full'),('whole1280','full'),('full','k4'),('k4','bottom'),('k5','bottom_plus_left')]
    pairs.extend(('full',m) for m in modes if m not in ('full','k4','whole640'))
    output=[]
    for a,b in pairs:
        if a not in modes or b not in modes: continue
        sums=np.zeros((len(vids),3),int)
        reasons=Counter()
        tiles=locations(b,rank)
        for n,d in data.items():
            lost,gained,total=paired(d[a],d[b])
            sums[vids.index(video(n))]+=[len(lost),len(gained),total]
            reasons.update(visible(d[b]['truth'][i],tiles) for i in lost)
        lost,gained,total=sums.sum(0)
        l,g,t=(weights@sums).T
        delta=100*(g[t>0]-l[t>0])/t[t>0]
        low,high=np.quantile(delta,[.025,.975])
        assert gained-lost==report['stats'][b]['hit']-report['stats'][a]['hit']
        ms=lambda m:report['stats'][m]['median_ms']
        output.append(dict(start=a,end=b,frames=len(data),small=total,lost=lost,gained=gained,
            lost_inside=reasons['inside'],lost_partial=reasons['partial'],lost_outside=reasons['outside'],
            delta_recall_pp=100*(gained-lost)/total,low_pp=low,high_pp=high,
            saved_median_pct=100*(1-ms(b)/ms(a))))
    with (folder/f'{stage}_paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
if __name__=='__main__': run(sys.argv[1])
