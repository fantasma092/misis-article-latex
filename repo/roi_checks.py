"""Sensitivity to temporal clustering. Reserve sample independent of labels."""
from roi_study import (np,Path,json,datetime,video,clip,groups,draw,mask,pct,save,
                       validation,indicators,hits,OUT,SEED,Counter)
import random

def time_groups(names,seconds):
    stamps=Path('repo/frame_times.txt').read_text().split()
    if len(names)==72:
        stamps+=Path('repo/frame_times_extra.txt').read_text().split()
    assert len(stamps)==len(names)
    times=[datetime.strptime(n[:8]+t,'%Y%m%d%H%M%S') for n,t in zip(names,stamps)]
    assert all(-2<=(t-datetime.strptime(n[:14],'%Y%m%d%H%M%S')).total_seconds()<=181
               for t,n in zip(times,names))
    keys=list(map(video,names))
    nearby=[]
    for i in range(len(names)):
        for j in range(i):
            diff=abs((times[i]-times[j]).total_seconds())
            if diff<=seconds:
                nearby.append(dict(i=j+1,j=i+1,seconds=int(diff),same=video(names[i])==video(names[j])))
                old=keys[i]
                keys=[keys[j] if k==old else k for k in keys]
    return groups(keys),sorted(nearby,key=lambda row:row['seconds'])

def reserve(names,train):
    # One seeded draw per missing clip, prioritising as yet unseen videos.
    rng=random.Random(SEED)
    missing=set(map(clip,train))-set(map(clip,names))
    keys=sorted(missing)
    rng.shuffle(keys)
    out=[]
    available=set(map(video,names))
    while keys:
        k=next((k for k in keys if video(k) not in available),keys[0])
        keys.remove(k)
        available.add(video(k))
        out.append(rng.choice(sorted(n for n in train if clip(n)==k)))
    assert len(out)==12 and not set(out)&set(names) and len(set(map(clip,out+names)))==72
    assert all((Path('data/images/train')/n).is_file() for n in out)
    (OUT/'reserve12.txt').write_text(''.join(n+'\n' for n in out))
    print('reserve',out[:4])

def check():
    names=Path('repo/pick60.txt').read_text().splitlines()
    data=json.loads(Path('private/roi.json').read_bytes())
    x=np.array([[int(i in data[n]['indices']) for i in range(8)] for n in names])
    baseline=mask(np.argsort(-x.sum(0),kind='stable')[:4])
    res=[]
    for seconds in [30,60]:
        blocks,near=time_groups(names,seconds)
        save(f'close{seconds}.csv',near)
        print(seconds,len(blocks),Counter(map(len,blocks)),len(near),near[:4])
        sums=np.array([x[b].sum(0) for b in blocks])
        rng=np.random.default_rng(SEED+seconds)
        for n in (20,40,60):
            scores=draw(rng,blocks,n,True)@sums
            order=np.argsort(-scores,axis=1,kind='stable')[:,:4]
            res.append(dict(seconds=seconds,blocks=len(blocks),n=n,
                       exact=pct(((1<<order).sum(1)==baseline).mean())))
    save('temporal.csv',res)
    print(res)
    d=json.loads(Path('data/training.json').read_bytes())
    train={i['id']:i['file_name'] for i in d['images']}
    reserve(names,list(train.values()))
    boxes=np.array([a['bbox'] for a in d['annotations']])
    small=boxes[:,2]*boxes[:,3]<1024
    full=indicators(boxes)[0]
    _,valsmall,(valfull,_,_)=validation()
    rows=[]
    for ids in [(2,5,6,8),(5,6,7,8),(2,5,6,7,8),(1,5,6,7,8),tuple(range(1,9))]:
        m=mask([i-1 for i in ids])
        rows.append(dict(tiles=' '.join(map(str,ids)),train_small=pct(hits(full,m)[small].mean()),
                    val_small=pct(hits(valfull,m)[valsmall].mean()),val_all=pct(hits(valfull,m).mean())))
    save('consistency.csv',rows)
    print(rows)
if __name__=='__main__': check()
