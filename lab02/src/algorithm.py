"""Binary GA and random feasible baseline; no optimisation libraries."""
from dataclasses import dataclass, asdict
import random, time

@dataclass(frozen=True)
class Config:
    name: str
    handling: str
    crossover: str
    population: int=60
    pc: float=.9
    pm: float=1/36
    tournament: int=3
    budget: int=6000
    elite: int=1

CONFIGS=[Config('penalty_onepoint','penalty','onepoint'),Config('penalty_uniform','penalty','uniform'),Config('repair_onepoint','repair','onepoint'),Config('repair_uniform','repair','uniform'),Config('random_repair','repair','random')]

def cross(a,b,n,kind,rng):
    full=(1<<n)-1
    if kind=='onepoint':
        mask=(1<<rng.randrange(1,n))-1
    elif kind=='uniform': mask=rng.getrandbits(n)
    else: raise ValueError(kind)
    return (a&mask)|(b&(full^mask))

def mutate(a,n,p,rng):
    for i in range(n):
        if rng.random()<p: a^=1<<i
    return a

def run(problem,cfg,seed):
    if cfg.population<2 or cfg.budget<cfg.population or cfg.elite!=1 or not 0<=cfg.pc<=1 or not 0<=cfg.pm<=1: raise ValueError('invalid config')
    rng=random.Random(seed); start=time.perf_counter(); n=problem.n
    count=0; feasible=0; raw_feasible=0; best_mask=0; best_value=-1; history=[]
    def assess(raw):
        nonlocal count,feasible,raw_feasible,best_mask,best_value
        # Raw diagnostic is not a second candidate; only post-processing fitness enters selection.
        raw_result=problem.evaluate(raw); raw_ok=raw_result[1]
        x=problem.repair(raw) if cfg.handling=='repair' else raw
        score,ok,c,t,v,miss=problem.evaluate(x) if x!=raw else raw_result
        count+=1; raw_feasible+=raw_ok; feasible+=ok
        if ok and v>best_value: best_value=v; best_mask=x
        return x,score
    def record(g,pop):
        history.append(dict(generation=g,evaluations=count,best=best_value,feasible_fraction=feasible/count,raw_feasible_fraction=raw_feasible/count,diversity=len({x for x,s in pop})/len(pop)))
    if cfg.crossover=='random':
        # Same empty anchor and repair as repair GA; sampling not uniform over feasible sets.
        g=0; pop=[]
        while count<cfg.budget:
            pop=[assess(0 if count==0 else rng.getrandbits(n)) for _ in range(min(cfg.population,cfg.budget-count))]
            record(g,pop); g+=1
    else:
        pop=[assess(0)]+[assess(rng.getrandbits(n)) for _ in range(cfg.population-1)]
        g=0; record(g,pop)
        def parent():
            return max((pop[rng.randrange(len(pop))] for _ in range(cfg.tournament)),key=lambda a:a[1])[0]
        while count<cfg.budget:
            new=[max(pop,key=lambda a:a[1])]
            for _ in range(min(cfg.population-1,cfg.budget-count)):
                a=parent(); b=parent()
                child=cross(a,b,n,cfg.crossover,rng) if rng.random()<cfg.pc else a
                new.append(assess(mutate(child,n,cfg.pm,rng)))
            pop=new; g+=1; record(g,pop)
    c,t,v=problem.totals(best_mask)
    return dict(config=cfg.name,seed=seed,evaluations=count,best_value=v,cost=c,days=t,mask=problem.bitstring(best_mask),feasible_fraction=feasible/count,raw_feasible_fraction=raw_feasible/count,seconds=time.perf_counter()-start),history
