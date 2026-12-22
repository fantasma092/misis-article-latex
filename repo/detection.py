"""Boxes in source pixels. GT ends in class, predictions in score and class."""
def iou(a,b):
    w,h=[max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in (0,1)]
    union=sum((r[2]-r[0])*(r[3]-r[1]) for r in (a,b))-w*h
    return w*h/union if union else 0.

def shift(pred,tile):
    x,y,_,_=tile
    return [(a+x,b+y,c+x,d+y,s,k) for a,b,c,d,s,k in pred]

def merge(pred,threshold=.5):
    kept=[]
    for box in sorted(pred,key=lambda b:-b[4]):
        if not any(box[-1]==r[-1] and iou(box,r)>threshold for r in kept):
            kept.append(box)
    return kept

def match(gt,pred):
    used,fp=[],[]
    for j in sorted(range(len(pred)),key=lambda j:-pred[j][4]):
        score,i=max(((iou(r,pred[j]),i) for i,r in enumerate(gt)
                     if i not in used and r[-1]==pred[j][-1]),default=(0,None))
        if score>=.5: used.append(i)
        else: fp.append(j)
    return used,[i for i in range(len(gt)) if i not in used],fp
