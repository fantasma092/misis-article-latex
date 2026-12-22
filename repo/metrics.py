"""One litter class, xyxy source pixels. AP over 101 recall levels."""
import numpy as np
from detection import iou,match
import statistics

IOU=tuple(i/100 for i in range(50,96,5))
LIMIT=100

def nms(pred,limit=LIMIT):
    """Stable descending greedy NMS, IoU > .5, stop at frame limit."""
    candidates=sorted(pred,key=lambda b:-b[4])
    if not candidates: return []
    a=np.asarray(candidates,float)
    areas=(a[:,2]-a[:,0])*(a[:,3]-a[:,1])
    active=np.arange(len(a))
    keep=[]
    while len(active) and len(keep)<limit:
        i=active[0]
        keep.append(candidates[i])
        j=active[1:]
        wh=np.maximum(0,np.minimum(a[i,2:4],a[j,2:4])-np.maximum(a[i,:2],a[j,:2]))
        inter=wh[:,0]*wh[:,1]
        active=j[(a[j,5]!=a[i,5]) | (2*inter<=areas[i]+areas[j]-inter)]
    return keep

def score(gt,pred):
    tp,fn,fp=match(gt,pred)
    small={i for i,(x,y,u,v,c) in enumerate(gt) if (u-x)*(v-y)<1024}
    return dict(tp=len(tp),gt=len(gt),pred=len(pred),small=len(small),hit=len(small.intersection(tp)),
                misses=fn,false_positives=fp)

def summary(rows):
    def total(key): return sum(r[key] for r in rows)
    def ratio(x,y): return x/y if y else None
    times=[r['ms'] for r in rows]
    return dict(precision=ratio(total('tp'),total('pred')),recall=ratio(total('tp'),total('gt')),
                recall_small=ratio(total('hit'),total('small')),f1=ratio(2*total('tp'),total('gt')+total('pred')),
                median_ms=statistics.median(times),fps=ratio(1000*len(rows),sum(times)),frames=len(rows),
                small=total('small'),hit=total('hit'),tp=total('tp'),pred=total('pred'),gt=total('gt'))

def flags(gt,pred):
    """Inputs are sorted by confidence. Re-match separately at every IoU."""
    used=[set() for _ in IOU]
    for p in pred:
        overlaps=sorted(((iou(p,g),i) for i,g in enumerate(gt) if p[5]==g[4]),reverse=True)
        result=0
        for value,i in overlaps:
            if value<.5: break
            for t,cut in enumerate(IOU):
                if value<cut: break
                if not result&(1<<t) and i not in used[t]:
                    result|=1<<t
                    used[t].add(i)
        yield p[4],result

def ap(entries,count):
    if count==0: return dict(map50=None,map50_95=None,ap=[])
    entries=sorted(entries,key=lambda x:-x[0])
    masks=np.fromiter((m for _,m in entries),np.uint16)
    levels=np.arange(101)*int(count)
    vals=[]
    for bit in range(len(IOU)):
        tp=np.cumsum((masks>>bit)&1,dtype=np.int64)
        precision=tp/np.arange(1,len(tp)+1)
        envelope=np.maximum.accumulate(precision[::-1])[::-1]
        idx=np.searchsorted(tp*100,levels,side='left')
        vals.append(float(np.append(envelope,0.)[idx].mean()))
    return dict(map50=vals[0],map50_95=float(np.mean(vals)),ap=vals)
