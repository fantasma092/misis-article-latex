from tiles import grid, frequencies, select
from mark import read_list
import json, sys
from pathlib import Path

def summarize(names,data):
    if set(names)!=set(data): raise ValueError('Incomplete review or incorrect manifest')
    boxes=grid(1920,1080)
    rows=[]
    for name in names:
        r=data[name]
        if len(names)==60 and r.get('rule')!=2: raise ValueError('Review required: '+name)
        ids=r['indices']
        if ids!=sorted(set(ids)) or any(type(i)!=int or not 0<=i<8 for i in ids):
            raise ValueError(name)
        if r['boxes_xyxy']!=[list(boxes[i]) for i in ids]: raise ValueError(name)
        if r['poor_visibility']:
            if ids: raise ValueError(name)
        else: rows.append(ids)
    scores=frequencies(rows,8)
    return dict(valid=len(rows),excluded=len(names)-len(rows),grid=boxes,frequency=scores,
                ranking=select(scores,8),same_as_bottom=set(select(scores,4))==set(range(4,8)))

if __name__=='__main__':
    names=read_list(Path('data/images/train'),Path(sys.argv[1]))
    data=json.loads(Path('private/roi.json').read_text())
    result=summarize(names,data)
    print(result, 'seconds',sum(r['seconds'] for r in data.values()))
    if len(names)==60:
        if names!=Path('repo/pick60.txt').read_text().splitlines(): raise ValueError('Wrong sample')
        Path('private/profile.json').write_text(json.dumps(result,indent=2))
        export={n:{k:data[n][k] for k in ('indices','poor_visibility')} for n in names}
        Path('private/annotations.json').write_text(json.dumps(dict(seed=20261220,grid=result['grid'],frames=export),indent=2))
