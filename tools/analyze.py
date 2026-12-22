"""Recalculate published aggregate comparisons. No inference or input photographs."""
import csv, hashlib, json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / 'results'


def rows(filename):
    with (RESULTS / (filename + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def frequencies(n):
    marks = json.loads((BASE / 'annotations/annotations.json').read_bytes())
    names = (BASE / 'repo/pick72.txt').read_text().splitlines()
    assert set(names) == set(marks['frames']) and len(names) == len(set(names)) == 72
    assert len({x.split('_Trim')[0] for x in names[:n]}) == {60: 37, 72: 41}[n]
    counts = np.zeros(8, dtype=int)
    for name in names[:n]:
        f = marks['frames'][name]
        idx = f['indices']
        assert not f['poor_visibility'] and len(idx) == len(set(idx)) and set(idx) <= set(range(8))
        counts[idx] += 1
    if n == 72:
        profile = json.loads((BASE / 'annotations/profile.json').read_bytes())
        assert profile['grid'] == marks['grid'] and counts.sum() == 431
        assert np.array_equal(counts / n, profile['frequency'])
        assert np.array_equal(np.argsort(-counts, kind='stable'), profile['ranking'])
    return counts


def check():
    protocol = json.loads((RESULTS / 'protocol.json').read_bytes())
    cfg = protocol['design']
    for name, sha in cfg['sources'].items():
        assert hashlib.sha256((BASE / 'repo' / name).read_bytes()).hexdigest() == sha, name
    assert hashlib.sha256((BASE / 'annotations/profile.json').read_bytes()).hexdigest() == cfg['roi']
    for n in (60, 72):
        c = frequencies(n)
        print(n, n*8, c.sum(), c, 'rank', np.argsort(-c, kind='stable') + 1)
    table = rows('test_by_video')
    ids = sorted({r['video'] for r in table})
    assert len(ids) == 18
    hits = {}
    for row in rows('test_summary'):
        m = row['mode']
        v = sorted([r for r in table if r['mode'] == m], key=lambda r:r['video'])
        assert [r['video'] for r in v] == ids
        def vec(key):
            return np.array([int(r[key]) for r in v])
        hits[m] = vec('hit')
        small = vec('small')
        assert small.sum() == 3636 and vec('gt').sum() == 4189
        for num, den, field in [('tp','pred','precision'), ('tp','gt','recall'), ('hit','small','recall_small')]:
            assert np.isclose(vec(num).sum()/vec(den).sum(), float(row[field]), atol=1e-12, rtol=0)
        print(m, hits[m].sum(), *(round(100*float(row[k]),2) for k in ('precision','recall','recall_small')), round(int(row['frames'])/float(row['total_sec']),2))
    w = np.random.default_rng(cfg['seed']).multinomial(len(ids), np.ones(len(ids))/len(ids),
                                                        size=protocol['bootstrap_recordings'])
    for r in rows('test_pairs'):
        a, b = r['start'], r['end']
        d = hits[b]-hits[a]
        interval = np.quantile(100*(w@d)/(w@small), [.025,.975])
        assert np.allclose(interval, [float(r[k]) for k in ('low_pp','high_pp')], atol=1e-10, rtol=0)
        omit = 100*(d.sum()-d)/(small.sum()-small)
        print(a,b,'net',d.sum(),'wins',(d>0).sum(),'pp',round(100*d.sum()/small.sum(),2),
              'interval',interval.round(2),'omit',round(omit.min(),2),round(omit.max(),2))
    for r in rows('tile_contribution'):
        if r['video']=='all' and r['group'] in ('already_full','new_full'):
            print(*(r[k] for k in ('start','end','group','small','gained','lost','net')))


if __name__ == '__main__':
    check()


