"""Use only image filenames for the recording audit."""
from pathlib import Path
from collections import Counter
import csv
from roi_study import video,clip

def audit(folder):
    names={s:sorted(p.name for p in Path('data/images',s).glob('*.jpg')) for s in ('train','val','test')}
    assert list(map(len,names.values()))==[7990,1201,2374]
    counts={s:Counter(map(video,v)) for s,v in names.items()}
    train,val,test=[set(counts[s]) for s in names]
    overlap=set(names['val'])&set(names['test'])
    assert not set(names['train'])&(set(names['val'])|set(names['test']))
    selected={Path(p).name for p in Path('data/main_val.txt').read_text().splitlines()}
    assert selected==set(names['val'])-overlap
    with (folder/'recordings.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['recording','train','validation_raw','validation_used','test'])
        used=Counter(map(video,selected))
        for v in sorted(train|val|test): w.writerow([v,counts['train'][v],counts['val'][v],used[v],counts['test'][v]])
    groups={'all':test,'shared_train':test&train,'unseen_train':test-train,
            'unseen_train_val':test-(train|val)}
    summary={k:dict(videos=sorted(v),frames=sum(counts['test'][i] for i in v)) for k,v in groups.items()}
    summary['val_test_overlap']=sorted(overlap)
    summary['common_clips']=sorted(set(map(clip,names['test']))&set(map(clip,names['train'])))
    return summary
if __name__=='__main__':
    import json
    out=Path('private')
    result=audit(out)
    (out/'split_audit.json').write_text(json.dumps(result,indent=2))
    print({key:(len(r['videos']),r['frames']) for key,r in result.items() if isinstance(r,dict)})
