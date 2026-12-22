"""Rebuild the three vector figures from aggregate data."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze import rows, frequencies

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42, 'font.size':7.6, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.linewidth':.6, 'xtick.major.size':2.5,
                     'ytick.major.size':2.5,'axes.axisbelow':True})
ink, teal, amber = '#142c45','#007778','#b74908'


def save(fig, stem):
    fig.savefig(out/(stem+'.pdf'), metadata={'CreationDate':None})
    plt.close(fig)


data = rows('scale')
x = np.array([0]+[int(r['pixels']) for r in data])
y = np.cumsum([0]+[int(r['count']) for r in data])
assert y[-1] == 12254
fig, ax = plt.subplots(figsize=(3.39,1.84))
fig.subplots_adjust(.115,.24,.976,.87)
for f, name, col, style in [(1/3,'Кадр 640',ink,'-'),(2/3,'Кадр 1280',amber,'--'),(1,'Фрагмент',teal,'-.')]:
    ax.step(x*f,100*y/y[-1],where='post',label=name,color=col,ls=style,lw=1.4)
ax.grid(axis='y',color='.88',lw=.5)
ax.set(xlim=(0,32),ylim=(0,103),xticks=[0,6,12,18,24,30],yticks=[0,25,50,75,100],
       xlabel='Меньшая сторона рамки, пиксели')
ax.set_title('Доля рамок, %',loc='left',fontsize=8,pad=3)
ax.legend(loc='lower right', frameon=False,fontsize=7)
ax.plot(6,100*y[x==18]/y[-1],marker='o',color=ink,ms=3.5)
save(fig,'scale')

fig, axes = plt.subplots(1,2, figsize=(3.39,1.025))
fig.subplots_adjust(.01,.04,.99,.79,wspace=.06)
for ax,n in zip(axes,(60,72)):
    a = np.array([int(r['count']) for r in rows('maps') if int(r['n'])==n])
    assert np.array_equal(a,frequencies(n))
    pct = a.reshape(2,4)*100/n
    ax.pcolormesh(pct,cmap='Blues',vmin=22,vmax=100,shading='nearest')
    ax.invert_yaxis()
    ax.set_axis_off()
    ax.set_title(str(n)+' кадров',pad=3,fontsize=8)
    for (i,j), value in np.ndenumerate(pct):
        ax.text(j,i,f'{value:.1f}'.replace('.',','),ha='center',va='center',
                color='white' if value>=70 else ink,fontsize=7.6,weight='bold')
    for i in range(3):
        ax.axvline(i+.5,color='white',lw=1)
    ax.axhline(.5,color='white',lw=1)
save(fig,'maps')

v = rows('test_by_video')
names = sorted({r['video'] for r in v})
def series(m):
    return np.array([100*int(r['hit'])/int(r['small']) for r in sorted(v,key=lambda r:r['video']) if r['mode']==m])
full = series('full')
fig,ax=plt.subplots(figsize=(3.39,2.83))
fig.subplots_adjust(.128,.155,.973,.9)
ix = np.arange(len(names))
for i, name in enumerate(names):
    if next(r['shared'] for r in v if r['video']==name)=='0':
        ax.axhspan(i-.5,i+.5,color='#e1e7eb',lw=0,zorder=-1)
ax.grid(axis='x',color='.8',lw=.5)
ax.axvline(0,lw=.8,color=ink)
dx,dy = full-series('whole640'),full-series('whole1280')
ax.hlines(ix,dy,dx,lw=.8,color='.5')
ax.scatter(dx,ix,s=13,c=teal,marker='o',label='Сетка минус кадр 640')
ax.scatter(dy,ix,s=13,c=amber,marker='x',lw=1.05,label='Сетка минус кадр 1280')
ax.set(yticks=ix,yticklabels=[n[-3:] for n in names],ylim=(17.5,-.5),xlabel='Разность полноты, п. п.')
ax.tick_params(axis='y',length=0,labelsize=7.2)
ax.legend(loc='lower center',bbox_to_anchor=(.47,1.005),ncol=2,frameon=False,
          handletextpad=.25,columnspacing=.7,handlelength=1,fontsize=6.8)
save(fig,'videos')
