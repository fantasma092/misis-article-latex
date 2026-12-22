"""Create a NEW, separate workspace for the original relative-path scripts."""
import json
import shutil
import sys
from pathlib import Path

src = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
if out == src or src in out.parents:
    raise ValueError('Use a new directory outside this repository')
sys.path.insert(0, str(src/'repo'))
from profile_roi import summarize

marks = json.loads((src/'annotations/annotations.json').read_bytes())
names = (src/'repo/pick72.txt').read_text().splitlines()
data = {n: dict(f, boxes_xyxy=[marks['grid'][i] for i in f['indices']])
        for n,f in marks['frames'].items()}
profile = json.dumps(summarize(names,data), indent=2).encode()
if profile != (src/'annotations/profile.json').read_bytes():
    raise ValueError('Profile mismatch')
out.mkdir()
shutil.copytree(src/'repo',out/'repo',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for folder in ['private/roi72','data','runs']:
    (out/folder).mkdir(parents=True)
(out/'private/roi72/profile.json').write_bytes(profile)
(out/'private/roi72/combined.json').write_text(json.dumps(data,indent=2))
print('Workspace ready. Supply the inputs listed in repo/input.sha256 under data/.')
