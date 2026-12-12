"""Run repeatable one-factor experiments and write raw data, summaries and figures."""
import argparse,csv,json,platform,sys
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .problems import Problem,variant_number
from .algorithm import Config,ga,random_search

CONFIGS={'GA_base':Config(),'GA_pop120':replace(Config(),population=120),'GA_sigma004':replace(Config(),sigma=.04),'GA_pc060':replace(Config(),crossover=.6),'GA_fixed':replace(Config(),adaptive=False)}
LABELS={'GA_base':'ГА: базовый','GA_pop120':'Популяция 120','GA_sigma004':'Начальный шаг 0,04','GA_pc060':'Кроссинговер 0,60','GA_fixed':'Фиксированный шаг','random':'Случайный поиск'}

def write(path,header,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

def run(problem,budget,seeds,out):
    out.mkdir(parents=True,exist_ok=True); figures=out/'figures'; figures.mkdir(exist_ok=True)
    runs=[]; histories=[]; summary=[]; curves={}; results={}; grid=np.arange(120,budget+1,120); grid=np.unique(np.r_[grid,budget]);
    for key,cfg in [*CONFIGS.items(),('random',None)]:
        trajectories=[]; rs=[]
        for seed in seeds:
            r=ga(problem,cfg,budget,seed) if cfg else random_search(problem,budget,seed)
            rs.append(r); runs.append((key,seed,r.best,r.evaluations,r.seconds,json.dumps(r.point.tolist())))
            histories.extend((key,seed,*h) for h in r.history)
            h=np.array(r.history); idx=np.searchsorted(h[:,1],grid,side='right')-1; trajectories.append(h[idx,2]);
        vals=np.array([r.best for r in rs]); results[key]=vals; curves[key]=np.array(trajectories)
        summary.append((key,len(rs),min(vals),np.mean(vals),np.median(vals),np.std(vals,ddof=1) if len(vals)>1 else 0,max(vals),np.mean([r.seconds for r in rs])))
        print(key, 'median=',np.median(vals),flush=True)
    write(out/'runs.csv',['method','seed','best','evaluations','seconds','point'],runs)
    write(out/'history.csv',['method','seed','generation','evaluations','best_so_far','sigma_fraction','diversity'],histories)
    write(out/'summary.csv',['method','n','best','mean','median','std_sample','worst','mean_seconds'],summary)
    write(out/'convergence.csv',['method','evaluations','min','mean','max','q25','median','q75'],((k,int(b),np.min(a[:,j]),np.mean(a[:,j]),np.max(a[:,j]),*np.quantile(a[:,j],[.25,.5,.75])) for k,a in curves.items() for j,b in enumerate(grid)))
    # Explicit generation-based graph for baseline GA, plus budget-aligned comparison.
    base=np.array([[h[4] for h in histories if h[0]=='GA_base' and h[1]==s] for s in seeds]); gens=np.arange(base.shape[1]);
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,ax=plt.subplots(figsize=(7.4,4)); ax.fill_between(gens,base.min(0),base.max(0),alpha=.16,label='Мин.–макс.'); ax.plot(gens,base.mean(0),label='Среднее'); ax.set(xlabel='Поколение (0 — инициализация)',ylabel='Лучшее найденное значение f',title='Сходимость базового ГА'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(figures/'generation.pdf'); fig.savefig(figures/'generation.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.2));
    for k,a in curves.items(): ax.plot(grid,np.mean(a,axis=0),label=LABELS[k])
    ax.set(xlabel='Число оценок целевой функции',ylabel='Среднее лучшее значение f',title='Сравнение при одинаковом бюджете'); ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figures/'budget.pdf'); fig.savefig(figures/'budget.png'); plt.close(fig)
    # Log scale exposes differences near zero; only valid for positive trajectories.
    if all(np.all(a > 0) for a in curves.values()):
        fig,ax=plt.subplots(figsize=(7.4,4.2))
        for k,a in curves.items(): ax.plot(grid,np.mean(a,axis=0),label=LABELS[k])
        ax.set(xlabel='Число оценок целевой функции',ylabel='Среднее лучшее значение f (лог. шкала)',title='Точность поиска на логарифмической шкале',yscale='log'); ax.grid(alpha=.2,which='both'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figures/'budget_log.pdf'); fig.savefig(figures/'budget_log.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.4)); ax.boxplot(list(results.values()),vert=False,tick_labels=[LABELS[k] for k in results]); ax.set(xlabel='Итоговое значение f',title='Распределения результатов по seed'); ax.grid(axis='x',alpha=.2); fig.tight_layout(); fig.savefig(figures/'distribution.pdf'); fig.savefig(figures/'distribution.png'); plt.close(fig)
    p2=Problem(problem.variant,2); lo,hi=p2.bounds; x=np.linspace(lo,hi,250); xx,yy=np.meshgrid(x,x); zz=p2.evaluate(np.stack([xx,yy],axis=-1)); fig,ax=plt.subplots(figsize=(6,4.6)); im=ax.contourf(xx,yy,zz,levels=35,cmap='viridis'); fig.colorbar(im,ax=ax,label='f(x)'); ax.set(xlabel='x₁',ylabel='x₂',title=f'{problem.name}: демонстрация d = 2'); fig.tight_layout(); fig.savefig(figures/'landscape.pdf'); fig.savefig(figures/'landscape.png'); plt.close(fig)
    metadata={'variant':problem.variant,'dimension':problem.dimension,'bounds':problem.bounds,'budget':budget,'seeds':list(seeds),'configurations':{k:asdict(c) for k,c in CONFIGS.items()},'default_mutation_probability':1/problem.dimension,'baseline':'uniform random search','python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__,'platform':platform.platform()}
    (out/'config.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser(description=__doc__); g=ap.add_mutually_exclusive_group(required=True); g.add_argument('--variant',type=int); g.add_argument('--number',type=int); ap.add_argument('--group',type=int,choices=[507,517,527]); ap.add_argument('--year',type=int,default=26); ap.add_argument('--runs',type=int,default=30); ap.add_argument('--seed',type=int,default=1000); ap.add_argument('--budget',type=int,default=12000); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args();
    if a.number is not None and a.group is None: ap.error('--number requires --group')
    if a.runs<1 or a.budget<120 or a.seed<0: ap.error('runs >=1, budget >=120, seed >=0 required')
    v=a.variant if a.variant is not None else variant_number(a.number,(a.group-507)//10,a.year)
    run(Problem(v),a.budget,list(range(a.seed,a.seed+a.runs)),a.out)
if __name__=='__main__': main()
