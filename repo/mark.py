"""python mark.py TRAIN_FOLDER PICK_LIST.txt roi.json
One relative path per line. OpenCV GUI required. Saves only reviewed frames."""
import json, time, os
from pathlib import Path
import sys
from tiles import grid

def read_list(root, manifest):
    names = [s.strip() for s in manifest.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError('Empty list or duplicate names')
    for name in names:
        p = (root / name).resolve()
        if Path(name).is_absolute() or root.resolve() not in p.parents or not p.is_file():
            raise ValueError(name)
    return names

def save(out, data):
    pending=out.with_suffix(out.suffix+'.tmp')
    pending.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    pending.replace(out)

def main(root, manifest, out):
    import cv2 as cv
    import numpy as np
    names=read_list(root,manifest)
    data=json.loads(out.read_text()) if out.exists() else {}
    if not set(data).issubset(names):
        raise ValueError("Different image list for this output")
    win="ROI | 1-8 or click: toggle | Enter: save | B: back | Q: quit"
    side=260
    cv.namedWindow(win,cv.WINDOW_AUTOSIZE)
    chosen=set()
    def toggle(index):
        chosen.symmetric_difference_update([index])
    def click(event,x,y,flags,param):
        if event==cv.EVENT_LBUTTONDOWN and 0<=x<side*4 and 0<=y<side*2:
            toggle(y//side*4+x//side)
    cv.setMouseCallback(win,click)
    pos=next((i for i,n in enumerate(names) if n not in data),len(names)-1)
    if os.getenv("REVIEW_FROM_START")=="1": pos=0
    elif len(names)==60:
        pos=next((i for i,n in enumerate(names) if data.get(n,{}).get("rule")!=2),len(names)-1)
    while 0<=pos<len(names):
        started=time.monotonic()
        name=names[pos]
        img=cv.imread(str(root/name))
        if img is None or img.shape[:2]!=(1080,1920):
            raise ValueError(f"Expected 1920x1080: {name}")
        boxes=grid(1920,1080)
        chosen=set(data.get(name,{}).get('indices',[]))
        base=np.zeros((side*2+40,side*4,3),np.uint8)
        for i,(a,b,c,d) in enumerate(boxes):
            x,y=i%4*side,i//4*side
            base[y:y+side,x:x+side]=cv.resize(img[b:d,a:c],(side,side),interpolation=cv.INTER_AREA)
        cv.putText(base,f"{pos+1}/{len(names)}   Choose all tiles with visible roadside.   Enter = save. V = poor visibility.",(10,side*2+27),0,.57,(255,255,255),1,cv.LINE_AA)
        while True:
            display=base.copy()
            for i in range(8):
                x,y=i%4*side,i//4*side
                col=(80,255,70) if i in chosen else (180,180,180)
                cv.rectangle(display,(x+1,y+1),(x+side-2,y+side-2),col,5 if i in chosen else 1)
                cv.rectangle(display,(x+6,y+6),(x+32,y+36),(0,0,0),-1)
                cv.putText(display,str(i+1),(x+10,y+29),0,.75,col,2)
            cv.imshow(win,display)
            key=cv.waitKey(40)&255
            if key in (27,113,81) or cv.getWindowProperty(win,cv.WND_PROP_VISIBLE)<1:
                cv.destroyAllWindows()
                return
            if 49<=key<=56:
                toggle(key-49)
            if key in (98,66) and pos>0:
                pos-=1
                break
            if key in (10,13,86,118):
                poor=key in (86,118)
                if poor: chosen.clear()
                data[name]={'rule':2,'poor_visibility':poor,'seconds':round(time.monotonic()-started,2),'indices':sorted(chosen),'boxes_xyxy': [boxes[i] for i in sorted(chosen)]}
                save(out,data)
                pos+=1
                break
    cv.destroyAllWindows()

if __name__=='__main__':
    if len(sys.argv)!=4:
        raise SystemExit(__doc__)
    main(*map(Path,sys.argv[1:]))
