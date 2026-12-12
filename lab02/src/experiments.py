"""Run paired-seed experiments, save all measurements and figures."""
import argparse, csv, json, statistics, sys, platform
from pathlib import Path
from dataclasses import asdict, replace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .problem import load_instance, write_instance
from .algorithm import CONFIGS, run
from .exact import solve

LABELS={'penalty_onepoint':'Штраф / 1 точка','penalty_uniform':'Штраф / равномерный','repair_onepoint':'Ремонт / 1 точка','repair_uniform':'Ремонт / равномерный','random_repair':'Случайный + ремонт'}

def save_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def figures(out, rows, histories, optimum, selected, p):
    figdir=out/'figures'; figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight'); fig.savefig(figdir/(name+'.png'),dpi=160,bbox_inches='tight'); plt.close(fig)
    grid=np.arange(60,rows[0]['evaluations']+1,60); grid=np.unique(np.r_[grid,rows[0]['evaluations']])
    agg=[]
    fig,ax=plt.subplots(figsize=(8,4.4))
    for cfg in LABELS:
        series=[]
        for h in histories[cfg]:
            x=np.array([r['evaluations'] for r in h]); y=np.array([r['best'] for r in h]); series.append(y[np.maximum(0,np.searchsorted(x,grid,side='right')-1)])
        a=np.array(series); mean=a.mean(axis=0); lo=np.quantile(a,.25,axis=0); hi=np.quantile(a,.75,axis=0)
        line,=ax.plot(grid,mean,label=LABELS[cfg]); ax.fill_between(grid,lo,hi,alpha=.12,color=line.get_color())
        agg.extend(dict(config=cfg,evaluations=int(x),mean=float(m),q25=float(l),q75=float(u)) for x,m,l,u in zip(grid,mean,lo,hi))
    ax.axhline(optimum,ls='--',color='black',lw=1,label='Точный максимум'); ax.set(xlabel='Оценённые кандидаты',ylabel='Лучшая допустимая ценность'); ax.legend(fontsize=8,loc='lower right'); save(fig,'convergence'); save_csv(out/'convergence.csv',agg)
    fig,ax=plt.subplots(figsize=(8,4.4)); vals=[[r['best_value'] for r in rows if r['config']==c] for c in LABELS]; ax.boxplot(vals); ax.set_xticks(range(1,6),list(LABELS.values()),rotation=16,ha='right'); ax.axhline(optimum,ls='--',color='black',lw=1); ax.set_ylabel('Итоговая ценность'); save(fig,'distribution')
    fig,ax=plt.subplots(figsize=(8,4.2)); x=np.arange(5); a=[np.mean([r['raw_feasible_fraction'] for r in rows if r['config']==c])*100 for c in LABELS]; b=[np.mean([r['feasible_fraction'] for r in rows if r['config']==c])*100 for c in LABELS]; ax.bar(x-.18,a,.36,label='До обработки'); ax.bar(x+.18,b,.36,label='После обработки'); ax.set_xticks(x,list(LABELS.values()),rotation=16,ha='right'); ax.set(ylabel='Допустимые кандидаты, %',ylim=(0,110)); ax.legend(); save(fig,'feasibility')
    fig,ax=plt.subplots(figsize=(8,4.2)); modules=list(dict.fromkeys(f.module for f in p.features)); chosen=p.decode(selected); util=[sum(f.value for f in chosen if f.module==m) for m in modules]; ax.barh(modules,util); ax.invert_yaxis(); ax.set_xlabel('Ценность выбранных функций, баллы'); save(fig,'release')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data')); ap.add_argument('--out',type=Path,default=Path('results/v04')); ap.add_argument('--runs',type=int,default=30); ap.add_argument('--budget',type=int,default=6000); ap.add_argument('--seed',type=int,default=42000); ap.add_argument('--regenerate-data',action='store_true'); a=ap.parse_args()
    if a.runs<1 or a.budget<60: ap.error('runs >=1, budget >=60')
    if a.regenerate_data: write_instance(a.data)
    p=load_instance(a.data); a.out.mkdir(parents=True,exist_ok=True)
    exact_mask,opt=solve(p); configs=[replace(c,budget=a.budget,pm=1/p.n) for c in CONFIGS]
    rows=[]; hs={c.name:[] for c in configs}; history=[]
    for cfg in configs:
        for seed in range(a.seed,a.seed+a.runs):
            r,h=run(p,cfg,seed); r['gap_percent']=100*(opt-r['best_value'])/opt; r['optimal']=int(r['best_value']==opt); rows.append(r); hs[cfg.name].append(h); history.extend(dict(config=cfg.name,seed=seed,**z) for z in h)
        print(cfg.name,'mean',statistics.mean(r['best_value'] for r in rows if r['config']==cfg.name),flush=True)
    save_csv(a.out/'runs.csv',rows); save_csv(a.out/'history.csv',history)
    summary=[]
    for cfg in configs:
        rr=[r for r in rows if r['config']==cfg.name]; vs=[r['best_value'] for r in rr]; avg=lambda k:statistics.mean(r[k] for r in rr)
        summary.append(dict(config=cfg.name,runs=len(rr),best=max(vs),mean=statistics.mean(vs),median=statistics.median(vs),std=statistics.stdev(vs) if len(vs)>1 else 0,worst=min(vs),optimal_runs=sum(r['optimal'] for r in rr),mean_gap_percent=avg('gap_percent'),raw_feasible_fraction=avg('raw_feasible_fraction'),feasible_fraction=avg('feasible_fraction'),mean_seconds=avg('seconds')))
    save_csv(a.out/'summary.csv',summary)
    best=max((r for r in rows if r['config']!='random_repair'),key=lambda r:r['best_value']); mask=sum(1<<i for i,b in enumerate(best['mask']) if b=='1')
    release=[dict(id=f'F{f.id:02}',module=f.module,name=f.name,cost_10k_rub=f.cost,days=f.days,value=f.value,requires=';'.join(f'F{i+1:02}' for i in f.deps)) for f in p.decode(mask)]
    save_csv(a.out/'best_release.csv',release)
    schedule=[]; elapsed=0
    for item in release:
        schedule.append(dict(**item,start_day=elapsed+1,end_day=elapsed+item['days'])); elapsed+=item['days']
    save_csv(a.out/'best_schedule.csv',schedule)
    (a.out/'best.json').write_text(json.dumps(best,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    ec,et,ev=p.totals(exact_mask); (a.out/'exact.json').write_text(json.dumps(dict(value=ev,cost=ec,days=et,mask=p.bitstring(exact_mask)),indent=2)+'\n')
    (a.out/'config.json').write_text(json.dumps(dict(data_seed=json.loads((a.data/'instance.json').read_text())['seed'],seeds=list(range(a.seed,a.seed+a.runs)),budget=p.budget,deadline=p.deadline,configs=[asdict(c) for c in configs],python=sys.version,platform=platform.platform(),numpy=np.__version__,matplotlib=matplotlib.__version__),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    examples=[]
    for name,m in [('base_account',1),('base_catalog',1<<6),('missing_dependency',1<<3),('all_features',p.full)]:
        s,ok,c,t,v,miss=p.evaluate(m); examples.append(dict(example=name,mask=p.bitstring(m),cost=c,days=t,value=v,missing=miss,feasible=ok,score=s))
    save_csv(a.out/'examples.csv',examples); figures(a.out,rows,hs,opt,mask,p)
if __name__=='__main__':main()
