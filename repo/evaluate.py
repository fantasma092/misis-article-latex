"""Seven modes. Run from workspace root, only after training completes."""
from pathlib import Path
from collections import defaultdict
import json,csv,time,random,hashlib,sys,platform,os,fcntl
from prepare import root,load,seed
from metrics import nms,score,summary,flags,ap,LIMIT,IOU
from detection import shift
from tiles import grid
from split_audit import audit,video
from roi_study import indicators
from compare_roi import best
import numpy as np

OUT=Path('runs/evaluation')
PROFILE=Path('private/roi72/profile.json')
LOW=.001
MODES=('whole640','whole1280','full','k4','bottom','k5','bottom_plus_left')
SWEEP=[i/20 for i in range(1,11)]
def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
    temp.replace(path)

def freeze(path,obj):
    if path.exists():
        if json.loads(path.read_bytes())!=json.loads(json.dumps(obj)):
            raise RuntimeError(f'Changed protocol or inputs: {path}')
    else: dump(path,obj)

def locations(mode,rank):
    if mode.startswith('whole'): return [(0,0,1920,1080)]
    tiles=grid(1920,1080)
    ids={'full':range(8),'k4':rank[:4],'bottom':range(4,8),
         'k5':rank[:5],'bottom_plus_left':[0,4,5,6,7]}[mode]
    return [tiles[i] for i in ids]

def infer(model,img,box,size,conf):
    x,y,u,v=box
    r=model.predict(img[y:v,x:u],imgsz=size,device='mps',conf=conf,iou=.5,max_det=LIMIT,
                    rect=False,quantize=32,verbose=False,save=False,augment=False)[0]
    if tuple(model.predictor.imgsz)!=(size,size): raise RuntimeError('wrong inference size')
    return shift(r.boxes.data.cpu().tolist(),box)

def combine(parts):
    if len(parts)==1: return sorted(parts[0],key=lambda p:-p[4])[:LIMIT]
    return nms([box for part in parts for box in part])

def detect(model,img,mode,rank,conf,cache=None):
    # Cache reuse only for the untimed AP pass. No reuse across timed modes.
    import torch
    timed=cache is None
    if timed:
        torch.mps.synchronize()
        start=time.perf_counter_ns()
    size=1280 if mode=='whole1280' else 640
    boxes=locations(mode,rank)
    parts=[]
    for box in boxes:
        key=(size,box)
        if timed:
            part=infer(model,img,box,size,conf)
        else:
            if key not in cache: cache[key]=infer(model,img,box,size,conf)
            part=cache[key]
        parts.append(part)
    pred=combine(parts)
    if timed:
        torch.mps.synchronize()
        return pred,(time.perf_counter_ns()-start)/1e6,len(boxes)
    return pred,None,len(boxes)

def plan(weight,rank,folder):
    import torch,cv2,ultralytics
    profile=json.loads(PROFILE.read_bytes())
    assert profile['valid']==72 and rank==[4,1,5,7,6,2,0,3]
    d=json.loads((root/'training.json').read_bytes())
    small=[a['bbox'] for a in d['annotations'] if a['bbox'][2]*a['bbox'][3]<1024]
    hits=indicators(small)[0]
    assert best(hits,5)==(0,4,5,6,7) and best(hits,4)==(4,5,6,7)
    source=['evaluate.py','metrics.py','detection.py','tiles.py','split_audit.py','paired_validation.py',
            'prepare.py','roi_study.py','compare_roi.py','PROTOCOL.md','after_training.py']
    return dict(model='YOLO11n',weights=digest(weight),imgsz=[640,1280],rank=rank,
        modes={m:locations(m,rank) for m in MODES},roi=digest(PROFILE),ap_floor=LOW,limit=LIMIT,
        nms_iou=.5,match_iou=.5,small_area_lt=1024,ap_ious=IOU,recall_levels=101,
        working_rule='highest F1 on whole640 val, then highest threshold',thresholds=SWEEP,
        seed=seed,warmup_per_mode=3,batch=1,rect=False,device='mps',dtype='float32',
        metrics=['precision','recall','recall_small','map50','map50_95','median_ms','fps'],
        timing='random mode order per frame, sync MPS, no file IO, fps = frames / sum seconds',
        split=audit(folder),versions=dict(torch=str(torch.__version__),ultralytics=ultralytics.__version__,
        cv2=cv2.__version__,numpy=np.__version__,python=platform.python_version(),os=platform.platform()),
        sources={s:digest(Path('repo')/s) for s in source},input_manifest=digest('repo/input.sha256'),
        val_manifest=digest('data/main_val.txt'))

def read_rows(path):
    with path.open() as f:
        for line in f: yield json.loads(line)

def capture(model,stage,folder,rank,low,conf,names,truth):
    import cv2
    split='val' if stage=='smoke7' else stage
    path=folder/(stage+('_ap' if low else '')+'.jsonl')
    done=set()
    if path.exists():
        # Recover only a partial final line after an interrupted write.
        with path.open('rb+') as f:
            while line:=f.readline():
                if not line.endswith(b'\n'):
                    f.seek(-len(line),1)
                    f.truncate()
                    break
                r=json.loads(line)
                key=(r['name'],r['mode'])
                if key in done or r['conf']!=conf: raise ValueError(key)
                done.add(key)
    if not done<={(n,m) for n in names for m in MODES}: raise ValueError('unexpected rows')
    if len(done)==len(names)*len(MODES): return path
    def read(n):
        img=cv2.imread(str(root/'images'/split/n))
        if img is None or img.shape[:2]!=(1080,1920): raise ValueError(n)
        return img
    warm=read(names[0])
    for mode in MODES:
        for _ in range(3): detect(model,warm,mode,rank,conf)
    rng=random.Random(seed)
    with path.open('a') as f:
        for idx,n in enumerate(names,1):
            modes=[m for m in rng.sample(MODES,len(MODES)) if (n,m) not in done]
            if not modes: continue
            img=read(n)
            gt=list(dict.fromkeys((x,y,x+w,y+h,0) for x,y,w,h in truth[n]))
            cache={} if low else None
            for mode in modes:
                pred,ms,count=detect(model,img,mode,rank,conf,cache)
                row=dict(name=n,mode=mode,conf=conf,boxes=pred,truth=gt,passes=count,ms=ms)
                if not low: row.update(score(gt,pred))
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
            if idx%50==0 or idx==len(names): print(path.name,idx,len(names),time.ctime(),flush=True)
    return path

def choose(path):
    counts={c:[0,0,0] for c in SWEEP}
    for r in read_rows(path):
        if r['mode']!='whole640': continue
        for c in SWEEP:
            s=score(r['truth'],[p for p in r['boxes'] if p[4]>c])
            for i,k in enumerate(('tp','gt','pred')): counts[c][i]+=s[k]
    scores={c:2*tp/(g+p) for c,(tp,g,p) in counts.items()}
    return max(scores,key=lambda c:(scores[c],c)),scores

def aggregate(apfile,opfile,groups):
    # Deterministic ties by frame ID and detection order, including after resume.
    low=defaultdict(dict)
    for r in read_rows(apfile):
        low[r['mode']][r['name']]=list(flags(r['truth'],r['boxes']))
    ops=defaultdict(dict)
    for r in read_rows(opfile):
        ops[r['mode']][r['name']]={k:r[k] for k in ('ms','tp','gt','small','hit','pred')}
    result={}
    for tag,names in groups.items():
        result[tag]={}
        for m in MODES:
            ordered=sorted(names)
            s=summary([ops[m][n] for n in ordered])
            s.update(ap((entry for n in ordered for entry in low[m][n]),s['gt']))
            result[tag][m]=s
    return result

def export(path,stats):
    with path.open('w',newline='') as f:
        keys=['subset','mode','frames','gt','small','tp','pred','hit','precision','recall','recall_small',
              'map50','map50_95','median_ms','fps','f1']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        w.writeheader()
        for tag,modes in stats.items():
            for m,s in modes.items(): w.writerow(dict(subset=tag,mode=m,**s))

def evaluate(stage):
    from train import YOLO,torch,settings
    if stage not in ('val','test','smoke7'): raise ValueError(stage)
    smoke=stage=='smoke7'
    folder=OUT/'pilot7_fp32' if smoke else OUT
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/'benchmark.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not smoke:
        with open('runs/main/results.csv') as f: history=list(csv.DictReader(f))
        if int(history[-1]['epoch'])!=30: raise RuntimeError('training incomplete')
    assert torch.backends.mps.is_available()
    weight=Path('runs/pilot' if smoke else 'runs/main')/'weights/best.pt'
    rank=json.loads(PROFILE.read_bytes())['ranking']
    cfg=plan(weight,rank,folder)
    lockfile=folder/'protocol.json'
    if stage=='test':
        frozen=json.loads(lockfile.read_bytes())
        assert frozen['validation']==digest(folder/'val.json')
        assert frozen['design']==json.loads(json.dumps(cfg))
        conf=frozen['working_conf']
    else: freeze(folder/'design.json',cfg)
    settings.update({'sync':False})
    model=YOLO(weight)
    assert len(model.names)==1
    split='val' if smoke else stage
    truth=load(only=split)[split]
    names=sorted(truth) if split=='test' else sorted(Path(n).name for n in (root/'main_val.txt').read_text().splitlines())
    if smoke: names=names[:4]
    assert len(names)==len(set(names)) and set(names)<=set(truth)
    groups={'all':names}
    if split=='test':
        for tag in ('shared_train','unseen_train','unseen_train_val'):
            groups[tag]=[n for n in names if video(n) in cfg['split'][tag]['videos']]
        for v in cfg['split']['unseen_train_val']['videos']:
            groups[v]=[n for n in names if video(n)==v]
    else:
        seen={video(Path(n).name) for n in (root/'main_train.txt').read_text().splitlines()}
        unseen=[n for n in names if video(n) not in seen]
        if unseen: groups['unseen_train']=unseen
    low=capture(model,stage,folder,rank,True,LOW,names,truth)
    if split=='val':
        conf,sweep=choose(low)
        freeze(folder/'threshold.json',dict(conf=conf,f1_grid=sweep,weights=cfg['weights']))
    print('working threshold',conf,flush=True)
    op=capture(model,stage,folder,rank,False,conf,names,truth)
    stats=aggregate(low,op,groups)
    report=dict(weights=cfg['weights'],conf=conf,rank=rank,stats=stats['all'],groups=stats,
                files={p.name:digest(p) for p in (low,op)})
    export(folder/f'{stage}.csv',stats)
    dump(folder/f'{stage}.json',report)
    if not smoke:
        from paired_validation import run
        run(stage)
    if stage=='val':
        freeze(lockfile,dict(design=cfg,working_conf=conf,validation=digest(folder/'val.json'),
            comparisons=['whole640/full','whole1280/full','full/k4','k4/bottom','k5/bottom_plus_left'],
            primary=['recall_small','median_ms'],test_size=2374,bootstrap_recordings=10000))
    print(stage,'complete',time.ctime(),flush=True)

if __name__=='__main__': evaluate(sys.argv[1])
