"""Reproduce cluster resampling with the original order of RNG calls. Run from repository root."""
import sys
from pathlib import Path
import json
import numpy as np
from analyze import BASE, rows
sys.path.insert(0, str(BASE / 'repo'))
from roi_study import draw, groups, mask, video, SEED, N
from roi_checks import time_groups

names = Path('repo/pick72.txt').read_text().splitlines()
frames = json.loads(Path('annotations/annotations.json').read_bytes())['frames']
x = np.array([[int(i in frames[n]['indices']) for i in range(8)] for n in names])
rank = np.argsort(-x.sum(0),kind='stable')
blocks = groups(list(map(video,names)))
sums = np.array([x[b].sum(0) for b in blocks])
rng = np.random.default_rng(SEED)
# The original pipeline computed validation coverage before sampling.
v = len({r['video'] for r in rows('validation_by_video')})
rng.multinomial(v, np.ones(v)/v, size=N)
for replace in (False, True):
    for n in (20,40,60,72):
        if n == 72 and not replace:
            continue
        order = np.argsort(-(draw(rng,blocks,n,replace)@sums),axis=1,kind='stable')
        for k in (3,4,5):
            value = np.mean((1<<order[:,:k]).sum(1)==mask(rank[:k]))*100
            method = 'bootstrap' if replace else 'subset'
            row = next(r for r in rows('stability') if r['method']==method and int(r['n'])==n and int(r['k'])==k)
            assert abs(value-float(row['exact'])) < 1e-8
            print(method,n,k,round(value,2))
for seconds in (30,60):
    rng = np.random.default_rng(SEED+seconds)
    blocks,_ = time_groups(names,seconds)
    sums = np.array([x[b].sum(0) for b in blocks])
    for n in (20,40,60,72):
        order = np.argsort(-(draw(rng,blocks,n,True)@sums),axis=1,kind='stable')
        value = np.mean((1<<order[:,:4]).sum(1)==mask(rank[:4]))*100
        row = next(r for r in rows('temporal') if int(r['seconds'])==seconds and int(r['n'])==n)
        assert abs(value-float(row['exact'])) < 1e-8
        print(seconds,n,round(value,2))
