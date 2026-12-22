"""CPU-only study of manual train annotations and validation geometry."""
import csv, json, hashlib, os
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
from profile_roi import summarize
from tiles import grid

OUT=Path('private/roi60')
N=10000
SEED=20261220
GRID=np.array(grid(1920,1080))
def video(n): return n.split('_Trim')[0]
def clip(n): return n.split('_frame')[0]
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def groups(names):
    return [np.flatnonzero(np.array(names)==key) for key in sorted(set(names))]

def draw(rng,blocks,n,replace,reps=N):
    # Reject paths that would split the last recording. No truncated clusters.
    count=len(blocks)
    sizes=np.array(list(map(len,blocks)))
    out=[]
    while sum(map(len,out))<reps:
        order=(rng.integers(count,size=(2048,n)) if replace else
               rng.random((2048,count)).argsort(axis=1)[:,:n])
        cumulative=sizes[order].cumsum(axis=1)
        rows,cols=np.nonzero(cumulative==n)
        take=order[rows]
        selected=np.zeros((len(rows),count),int)
        np.add.at(selected,(np.arange(len(rows))[:,None],take),
                  (np.arange(take.shape[1])<=cols[:,None]).astype(int))
        out.append(selected)
    w=np.vstack(out)[:reps]
    assert np.all(w@sizes==n)
    return w

def indicators(boxes):
    x,y,w,h=np.asarray(boxes,float).T[:,:,None]
    a,b,c,d=GRID.T
    full=(x>=a)&(y>=b)&(x+w<=c)&(y+h<=d)
    center=(x+w/2>=a)&(y+h/2>=b)&(x+w/2<c)&(y+h/2<d)
    touch=(x<c)&(x+w>a)&(y<d)&(y+h>b)
    return [m.astype(int)@(1<<np.arange(8)) for m in (full,center,touch)]

def mask(ids): return int(sum(1<<int(i) for i in ids))
def hits(codes,m): return (codes&m)!=0
def pct(a): return round(float(100*a),3)
def bounds(x): return list(map(pct,np.quantile(x,[.025,.975])))
def label(ids): return ' '.join(str(i+1) for i in sorted(ids))

def validation():
    d=json.loads(Path('data/validation.json').read_bytes())
    approved={Path(p).name for p in Path('data/main_val.txt').read_text().splitlines()}
    names={i['id']:i['file_name'] for i in d['images'] if i['file_name'] in approved}
    assert len(names)==len(approved)==1200
    rows=list(dict.fromkeys((names[r['image_id']],*r['bbox']) for r in d['annotations']
                            if r['image_id'] in names))
    boxes=np.array([r[1:] for r in rows])
    return rows,boxes[:,2]*boxes[:,3]<1024,indicators(boxes)

def scene_audit(names):
    images=[]
    for n in names:
        with Image.open(Path('data/images/train')/n) as im:
            assert im.size==(1920,1080)
            images.append(np.asarray(im.crop((0,0,1920,940)).convert('L').resize((128,64)),float))
    # Block SSIM on grey previews without the dashboard timestamp.
    a=np.array(images).reshape(len(names),8,8,16,8).transpose(0,1,3,2,4).reshape(len(names),128,64)
    mu=a.mean(2)
    z=a-mu[:,:,None]
    var=(z*z).mean(2)
    pairs=[]
    for i in range(len(names)-1):
        j=slice(i+1,None)
        l=(2*mu[i]*mu[j]+6.5025)/(mu[i]**2+mu[j]**2+6.5025)
        c=(2*(z[i]*z[j]).mean(2)+58.5225)/(var[i]+var[j]+58.5225)
        for k,v in enumerate((l*c).mean(1),i+1):
            pairs.append(dict(first=i+1,second=k+1,same_video=video(names[i])==video(names[k]),ssim=round(float(v),5)))
    pairs.sort(key=lambda r:-r['ssim'])
    save('pairs.csv',pairs)
    print('most similar',pairs[:3],next(r for r in pairs if r['same_video']))

def main(size=60):
    global OUT
    assert size in (60,72)
    OUT=Path(f'private/roi{size}')
    OUT.mkdir(exist_ok=True,parents=True)
    raw=Path('private/roi.json').read_bytes()
    data=json.loads(raw)
    names=Path(f'repo/pick{size}.txt').read_text().splitlines()
    if size==72:
        assert raw==Path('private/roi60/original.json').read_bytes()
        additional=json.loads(Path('private/roi60/additional.json').read_bytes())
        assert set(additional)==set(names[60:]) and not set(data)&set(additional)
        data.update(additional)
        raw=json.dumps(data,indent=2).encode()
        assert all(v['rule']==2 for v in data.values())
    train=[i['file_name'] for i in json.loads(Path('data/training.json').read_bytes())['images']]
    assert len(names)==len(set(names))==len(set(map(clip,names)))==size and set(names)<=set(train)
    assert all(type(r['poor_visibility']) is bool and r['seconds']>0 for r in data.values())
    profile=summarize(names,data)
    assert profile['valid']==size
    if size==72:
        assert set(map(video,names))==set(map(video,train))
        assert set(map(clip,names))==set(map(clip,train))
        (OUT/'combined.json').write_bytes(raw)
        (OUT/'profile.json').write_text(json.dumps(profile,indent=2))
        export={n:{k:data[n][k] for k in ('indices','poor_visibility')} for n in names}
        (OUT/'annotations.json').write_text(json.dumps(dict(seed=SEED,grid=profile['grid'],frames=export),indent=2))
    hashes={hashlib.sha256((Path('data/images/train')/n).read_bytes()).digest() for n in names}
    assert len(hashes)==len(names)
    scene_audit(names)
    x=np.array([[int(i in data[n]['indices']) for i in range(8)] for n in names])
    freq=x.mean(0)
    order=np.argsort(-freq,kind='stable')
    assert list(order)==profile['ranking']
    vids=list(map(video,names))
    blocks=groups(vids)
    sums=np.array([x[g].sum(0) for g in blocks])
    print('recordings',len(blocks),'missing',Counter(video(n) for n in train if video(n) not in vids))
    clock=lambda v:datetime.strptime(v[:14],'%Y%m%d%H%M%S')
    session={}
    prev=None
    for v in sorted(set(vids)):
        if prev is None or (clock(v)-clock(prev)).total_seconds()>600: key=v
        session[v]=key
        prev=v
    sessions=[session[v] for v in vids]
    save('frames.csv',[dict(number=i+1,name=n,video=vids[i],time_group=sessions[i],tiles=label(np.flatnonzero(x[i]))) for i,n in enumerate(names)])
    print('counts',x.sum(0),'sessions',Counter(sessions))
    truth,small,(full,center,touch)=validation()
    valvid=[video(r[0]) for r in truth]
    vb=groups(valvid)
    unique=np.array([v not in vids for v in valvid])
    rng=np.random.default_rng(SEED)
    valweights=rng.multinomial(len(vb),np.ones(len(vb))/len(vb),size=N)
    def byvid(s): return np.array([s[g].sum() for g in vb])
    denom=valweights@byvid(small)
    coverage=[]
    for k in [*range(1,9),'bottom']:
        ids=order[:k] if k!='bottom' else range(4,8)
        m=mask(ids)
        ok=hits(full,m)
        lo,hi=bounds((valweights@byvid(ok&small))/denom)
        coverage.append(dict(k=k,tiles=label(ids),all=int(ok.sum()),all_pct=pct(ok.mean()),
               small=int(ok[small].sum()),small_pct=pct(ok[small].mean()),
               center_small=int(hits(center,m)[small].sum()),outside_small=int((~hits(touch,m))[small].sum()),
               lo=lo,hi=hi,other_small_pct=pct(ok[small&unique].mean())))
    save('coverage.csv',coverage)
    print('val',len(truth),small.sum(),len(vb),'other',small[unique].sum(),len(set(valvid)-set(vids)))
    top4=mask(order[:4])
    bottom=mask(range(4,8))
    delta=hits(full,top4).astype(int)-hits(full,bottom).astype(int)
    print('paired difference',bounds((valweights@byvid(delta*small))/denom),Counter(delta[small]))
    save('validation_by_video.csv',[dict(video=valvid[g[0]],in_roi=valvid[g[0]] in vids,
            small=int(small[g].sum()),top4=int((small&hits(full,top4))[g].sum()),
            bottom=int((small&hits(full,bottom))[g].sum())) for g in vb])
    save('geometry.csv',[dict(frame=r[0],x=r[1],y=r[2],w=r[3],h=r[4],small=bool(small[i]),
        full=int(full[i]),center=int(center[i]),touch=int(touch[i])) for i,r in enumerate(truth)])
    lookup=np.array([hits(full[small],m).mean() for m in range(256)])
    stats=[]
    detail=[]
    for replace in (False,True):
        for n in ((20,40,60) if size==60 else (20,40,60,72)):
            if not replace and n==size: continue
            w=draw(rng,blocks,n,replace)
            f=w@sums/n
            rank=np.argsort(-f,axis=1,kind='stable')
            method='bootstrap' if replace else 'subset'
            for k in (3,4,5):
                masks=(1<<rank[:,:k]).sum(1)
                target=mask(order[:k])
                selected=(masks[:,None]&(1<<np.arange(8)))!=0
                overlap=selected[:,order[:k]].sum(1)
                sorted_f=np.take_along_axis(f,rank,axis=1)
                tie=sorted_f[:,k-1]==sorted_f[:,k]
                lo,hi=bounds(lookup[masks])
                stats.append(dict(method=method,n=n,k=k,exact=pct((masks==target).mean()),
                    jaccard=pct((overlap/(2*k-overlap)).mean()),tie=pct(tie.mean()),
                    mae=pct(np.abs(f-freq).mean()),coverage_lo=lo,coverage_hi=hi))
                if k==4:
                    for i in range(8):
                        lower,upper=bounds(f[:,i])
                        detail.append(dict(method=method,n=n,tile=i+1,count=int(x[:,i].sum()),freq=pct(freq[i]),
                            low=lower,high=upper,selected=pct(selected[:,i].mean())))
    save('stability.csv',stats)
    save('tiles.csv',detail)
    sensitivity=[]
    for kind,groupset in [('video',vids),('session',sessions)]:
        for key in sorted(set(groupset)):
            keep=np.array(groupset)!=key
            ids=np.argsort(-x[keep].mean(0),kind='stable')[:4]
            sensitivity.append(dict(kind=kind,omitted=key,remaining=int(keep.sum()),tiles=label(ids),
                                    same=mask(ids)==top4,small_pct=pct(lookup[mask(ids)])))
    save('omit.csv',sensitivity)
    print('equal weight per recording',np.mean([x[g].mean(0) for g in blocks],axis=0))
    print('changed', [r for r in sensitivity if not r['same']])
    print('source hash',hashlib.sha256(raw).hexdigest())
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 60)
