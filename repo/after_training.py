"""Local queue. No modification of the training process or weights."""
from pathlib import Path
import time, csv, subprocess, sys, json, fcntl, hashlib, os
from datetime import datetime
ROOT=Path.cwd()
folder=Path('runs/evaluation')
def state(s):
    line=datetime.now().isoformat(timespec='seconds')+' '+s
    print(line,flush=True)
    (folder/'queue.txt').write_text(line+'\n')

def wait_training():
    state('Ожидание окончания обучения и проверки best.pt, last.pt')
    previous=None
    while True:
        log=Path('private/main.log')
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-12000))
            tail=f.read().decode(errors='replace')
        with Path('runs/main/results.csv').open() as f:
            rows=list(csv.DictReader(f))
        n=int(rows[-1]['epoch'])
        if n!=previous:
            state(f'Завершено эпох {n}/30')
            previous=n
        if n==30 and all(k in tail for k in ['best (1080, 1920)','last (1080, 1920)','total_seconds ']):
            for name in ['best','last']:
                assert (Path('runs/main/weights')/(name+'.pt')).stat().st_size>1000000
            time.sleep(10)
            return
        if 'Traceback (most recent call last)' in tail or time.time()-log.stat().st_mtime>3600:
            raise RuntimeError('Проверить private/main.log — ошибка или нет прогресса более часа')
        time.sleep(30)

def verify(stage):
    report=json.loads((folder/f'{stage}.json').read_bytes())
    count={'val':1200,'test':2374}[stage]
    assert len(report['stats'])==7 and (folder/f'{stage}_paired.csv').is_file()
    for name,sha in report['files'].items():
        h=hashlib.sha256()
        with (folder/name).open('rb') as f:
            for i,line in enumerate(f,1): h.update(line)
        assert i==count*7 and h.hexdigest()==sha
    for s in report['stats'].values():
        assert s['frames']==count and s['median_ms']>0 and s['fps']>0
        for k in ('precision','recall','recall_small','map50','map50_95'):
            assert s[k] is not None and 0<=s[k]<=1
    cfg=json.loads((folder/'protocol.json').read_bytes())
    assert report['weights']==cfg['design']['weights'] and cfg['working_conf']==report['conf']
    assert cfg['validation']==hashlib.sha256((folder/'val.json').read_bytes()).hexdigest()
    state(f'{stage} проверено, порог {report["conf"]}, {count} кадров × 7 режимов')

def main():
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        wait_training()
        subprocess.run([sys.executable,'-m','unittest','discover','-s','repo'],check=True)
        for stage in ('val','test'):
            state('Запуск '+stage)
            subprocess.run([sys.executable,'-u','repo/evaluate.py',stage],check=True)
            verify(stage)
        state('Измерения завершены и проверены')
    except Exception:
        state('Остановлено до следующего этапа. См. private/queue.log')
        raise
if __name__=='__main__': main()
