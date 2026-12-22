"""Start from workspace root with the data directory alongside repo."""
import os, sys, json, time, resource
from pathlib import Path
base=Path.cwd()
os.environ.update(YOLO_CONFIG_DIR=str(base/'private/yolo'), MPLCONFIGDIR=str(base/'private/mpl'),
                  YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
import torch
from ultralytics import YOLO, settings

def snapshot(t):
    torch.mps.synchronize()
    record=dict(epoch=t.epoch+1, time=time.time(), rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                allocated=torch.mps.current_allocated_memory(),driver=torch.mps.driver_allocated_memory())
    with (t.save_dir/'memory.jsonl').open('a') as f: print(json.dumps(record),file=f)
    print(record,flush=True)

def train(tag,epochs,resume=False):
    assert tag in ('pilot','main') and torch.backends.mps.is_available()
    folder=base/'runs'/tag
    if folder.exists() and not resume: raise FileExistsError(folder)
    settings.update({'sync':False,'wandb':False,'comet':False,'mlflow':False,'clearml':False})
    model=YOLO(folder/'weights/last.pt' if resume else base/'data/yolo11n.pt')
    model.add_callback('on_model_save',snapshot)
    start=time.monotonic()
    model.train(data=str(base/'data'/f'{tag}.yaml'), device='mps', imgsz=640, batch=4,
                epochs=epochs, workers=0, cache=False, seed=20261220, amp=False, plots=False,
                save=True, save_period=1, project=str(base/'runs'),name=tag,resume=resume,
                close_mosaic=0,optimizer='AdamW',lr0=0.001,patience=0)
    for name in ['best','last']:
        loaded=YOLO(folder/f'weights/{name}.pt').to('mps')
        first=Path(f'data/{tag}_val.txt').read_text().splitlines()[0]
        print(name,loaded.predict(first,imgsz=640,device='mps',verbose=False)[0].orig_shape)
    print('total_seconds',time.monotonic()-start)

if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]),'--resume' in sys.argv)
