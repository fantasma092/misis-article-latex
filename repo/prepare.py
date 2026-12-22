"""Run from project root. Preserve the source splits, including empty frames."""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import json, random, shutil, sys, zipfile
from PIL import Image

root = Path('data').resolve()
seed = 20261220
splits = dict(train='training', val='validation', test='testing')

def load(only=None):
    result = {}
    for split,stem in splits.items():
        if only is not None and split!=only: continue
        d=json.loads((root/(stem+'.json')).read_bytes())
        ids={i['id']:i['file_name'] for i in d['images']}
        frames={n:[] for n in ids.values()}
        assert len(ids)==len(frames)==len(d['images'])
        assert all((i['width'],i['height'])==(1920,1080) for i in d['images'])
        assert any(c['id']==1 and c['name']=='litter' for c in d['categories'])
        for a in d['annotations']:
            x,y,w,h=a['bbox']
            assert a['category_id']==1 and not a['iscrowd']
            assert 0<=x<x+w<=1920 and 0<=y<y+h<=1080
            frames[ids[a['image_id']]].append((x,y,w,h))
        result[split]=frames
        print(split,len(frames),len(d['annotations']), 'empty',sum(not b for b in frames.values()),
              'small',sum(w*h<1024 for boxes in frames.values() for x,y,w,h in boxes),
              'repeat boxes',sum(len(b)-len(set(b)) for b in frames.values()))
    return result

def sequence(name):
    prefix,num=Path(name).stem.rsplit('_frame',1)
    return prefix,int(num)

def sample(names,n):
    rng=random.Random(seed)
    groups=defaultdict(list)
    for name in sorted(names):
        groups[sequence(name)[0]].append(name)
    keys=sorted(groups)
    rng.shuffle(keys)
    return [rng.choice(groups[key]) for key in keys[:n]]

def audit(ds):
    for a,b in combinations(ds,2):
        left=set(map(sequence,ds[a]))
        right=set(map(sequence,ds[b]))
        common={r for r,i in left}&{r for r,i in right}
        print(a,b,'common clips',len(common),'same filenames',ds[a].keys()&ds[b].keys(),
              'frames in first with neighbour +/-1 in second',sum((r,i-1) in right or (r,i+1) in right for r,i in left))
    picks=sample(ds['train'],60)
    assert len(set(picks))==60
    for n in (5,60):
        Path(f'repo/pick{n}.txt').write_text(''.join(s+'\n' for s in picks[:n]))

def extract(ds):
    index=defaultdict(list)
    for split,frames in ds.items():
        for name in frames:
            assert Path(name).name==name
            index[name].append(split)
        for kind in ('images','labels'):
            (root/kind/split).mkdir(parents=True,exist_ok=True)
    for archive in sorted(root.glob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            assert sum(i.file_size for i in z.filelist)<shutil.disk_usage(root).free
            found=0
            for item in z.filelist:
                name=Path(item.filename).name
                if name not in index: continue
                found+=1
                for split in index[name]:
                    dest=root/'images'/split/name
                    if dest.exists():
                        import zlib
                        assert zlib.crc32(dest.read_bytes())==item.CRC, name
                        continue
                    buf=z.read(item)
                    temp=dest.with_suffix('.tmp')
                    temp.write_bytes(buf)
                    with Image.open(temp) as im:
                        assert im.size==(1920,1080) and im.format=='JPEG' and im.getexif().get(274,1)==1
                        im.load()
                    lines=['0 %.10f %.10f %.10f %.10f'%((x+w/2)/1920,(y+h/2)/1080,w/1920,h/1080)
                           for x,y,w,h in ds[split][name]]
                    (root/'labels'/split/dest.with_suffix('.txt').name).write_text(''.join(l+'\n' for l in lines))
                    temp.replace(dest)
            print(archive.name,found,flush=True)

def manifests(ds,pilot):
    paths={}
    if pilot:
        with zipfile.ZipFile(root/'0-11.zip') as archive:
            pool={Path(p).name for p in archive.namelist()}
    for split in splits:
        names=sorted(n for n in ds[split] if (root/'images'/split/n).exists())
        print(split,'missing',len(ds[split])-len(names))
        if not pilot and len(names)!=len(ds[split]): raise ValueError('Incomplete data')
        if split=='val': names=sorted(set(names)-ds['test'].keys())
        if split=='test': continue
        if pilot:
            names=random.Random(seed).sample(sorted(pool.intersection(names)),256 if split=='train' else 64)
        paths[split]=names
    tag='pilot' if pilot else 'main'
    cfg=f'path: {root}\nnames: [litter]\n'
    for split,names in paths.items():
        f=root/f'{tag}_{split}.txt'
        f.write_text(''.join(str(root/'images'/split/n)+'\n' for n in names))
        cfg+=f'{split}: {f.name}\n'
    (root/f'{tag}.yaml').write_text(cfg)

if __name__=='__main__':
    ds=load()
    audit(ds)
    if len(sys.argv)>1:
        extract(ds)
        manifests(ds,sys.argv[1]=='pilot')
