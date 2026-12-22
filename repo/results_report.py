"""Validation/test tables and charts with no re-fitting or mode selection."""
from pathlib import Path
import json,os,csv
os.environ.setdefault('MPLCONFIGDIR',str(Path('private/mpl').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
folder=Path('runs/evaluation')
labels=dict(whole640='Кадр 640', whole1280='Кадр 1280',full='Вся сетка',k4='Частота 4',
            bottom='Нижний ряд',k5='Частота 5',bottom_plus_left='Охват 5')
def f(x,scale=100):
    return '—' if x is None else f'{x*scale:.2f}'.replace('.',',')
def table(stats):
    out=['| Режим | Точность, % | Полнота, % | Малые, % | mAP50, % | mAP50–95, % | мс | кадр/с |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in labels.items():
        s=stats[k]
        cells=[label]+[f(s[j]) for j in ('precision','recall','recall_small','map50','map50_95')]
        out.append('| '+' | '.join(cells+[f(s['median_ms'],1),f(s['fps'],1)])+' |')
    return out

def chart(stage,stats):
    fig,ax=plt.subplots(1,2,figsize=(9,3.25),sharey=True,layout='constrained')
    for a,(key,title) in zip(ax,[('recall_small','Полнота для мелких объектов, %'),('median_ms','Медиана времени на кадр, мс')]):
        values=[stats[m][key]*(100 if key=='recall_small' else 1) for m in labels]
        bars=a.barh(np.arange(7),values,color=['#304e69']*2+['#ac481e']+['#09756b']*4,height=.65)
        a.set_yticks(np.arange(7),list(labels.values()))
        a.bar_label(bars,labels=[f'{v:.1f}'.replace('.',',') for v in values],padding=4,fontsize=10)
        a.set_xlim(0,max(values)*1.28)
        a.set_title(title,fontsize=11)
        a.set_xticks([])
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
    ax[0].invert_yaxis()
    fig.savefig(folder/f'{stage}_comparison.png',dpi=240)
    plt.close(fig)

def report(stage):
    obj=json.loads((folder/f'{stage}.json').read_bytes())
    names=dict(all='Вся выборка',shared_train='Общие записи с обучением',
               unseen_train='Записи вне обучения',unseen_train_val='Записи вне обучения и проверки')
    out=['# '+('Проверочная выборка' if stage=='val' else 'Тестовая выборка'),'',
         f'YOLO11n, порог {f(obj["conf"],1)}. Метрики AP рассчитаны по обнаружениям от 0,001.',
         'Время измерено при рабочем пороге без чтения диска. Малые рамки имеют площадь менее 1024 пикселей².',
         '',f'![Полнота и задержка]({stage}_comparison.png)']
    for key,stats in obj['groups'].items():
        a=stats['whole640']
        out+=['','## '+names.get(key,key),'',f'{a["frames"]} кадров, {a["gt"]} эталонных рамок, из них {a["small"]} мелких.','']+table(stats)
    out+=['','## Парные сравнения на всей выборке','',
          'Разность полноты мелких объектов выражена в процентных пунктах. В скобках приведён центральный интервал 10 000 повторов по записям. Положительная экономия означает снижение медианы времени.','','| Первый → второй | Потеряно | Найдено новых | Разность полноты | Экономия, % |','|---|---:|---:|---:|---:|']
    with (folder/f'{stage}_paired.csv').open() as h:
        for r in csv.DictReader(h):
            delta,lo,hi,ms=[f(float(r[j]),1) for j in ('delta_recall_pp','low_pp','high_pp','saved_median_pct')]
            out.append(f'| {labels[r["start"]]} → {labels[r["end"]]} | {r["lost"]} | {r["gained"]} | {delta} ({lo}…{hi}) | {ms} |')
    out+=['','Число охваченных рамок по геометрии не входит в показатели обнаружения. Разные записи могут относиться к одной поездке.']
    chart(stage,obj['stats'])
    (folder/f'{stage}_report.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':
    for stage in ('val','test'):
        if (folder/f'{stage}_paired.csv').exists(): report(stage)
