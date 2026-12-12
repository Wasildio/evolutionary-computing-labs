"""Real-coded GA, without a ready-made optimization package."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .problems import Problem

@dataclass(frozen=True)
class Config:
    population: int=60
    crossover: float=.9
    alpha: float=.25
    mutation: float | None=None  # per coordinate, default 1/d
    sigma: float=.08             # fraction of box width
    adaptive: bool=True
    tournament: int=3
    elite: int=1
    def validate(self,d):
        if self.population<30 or not 1<=self.elite<self.population or self.tournament<2: raise ValueError('invalid population, elite or tournament')
        if not 0<=self.crossover<=1 or not 0<=(1/d if self.mutation is None else self.mutation)<=1 or not 0<self.sigma<=.3 or self.alpha<0: raise ValueError('invalid operator parameter')

@dataclass
class Result:
    best: float
    point: np.ndarray
    evaluations: int
    history: list
    seconds: float

def repair(x,lo,hi):
    return np.clip(x,lo,hi)

def select(fitness,n,k,rng):
    candidates=rng.integers(len(fitness),size=(n,k))
    return candidates[np.arange(n),np.argmin(fitness[candidates],axis=1)]

def ga(problem: Problem, cfg: Config, budget: int, seed: int):
    d=problem.dimension; cfg.validate(d); mu=cfg.population
    if budget<mu: raise ValueError('budget must cover initial population')
    rng=np.random.default_rng(seed); lo,hi=problem.bounds; width=hi-lo
    start=perf_counter(); p=rng.uniform(lo,hi,(mu,d)); f=problem.evaluate(p); used=mu
    j=int(np.argmin(f)); best=float(f[j]); point=p[j].copy(); sigma=cfg.sigma; gen=0
    history=[(gen,used,best,sigma,float(np.mean(np.std(p,axis=0))/width))]
    pm=1/d if cfg.mutation is None else cfg.mutation
    while used<budget:
        n=min(mu,budget-used)
        a=select(f,n,cfg.tournament,rng); b=select(f,n,cfg.tournament,rng)
        u=p[a]; v=p[b]; gap=np.abs(u-v)
        blend=rng.uniform(size=(n,d))*(1+2*cfg.alpha)-cfg.alpha
        children=np.where(rng.random((n,1))<cfg.crossover,np.minimum(u,v)+blend*gap,u).copy()
        children+= (rng.random((n,d))<pm)*rng.normal(0,sigma*width,(n,d))
        children=repair(children,lo,hi); scores=problem.evaluate(children); used+=n; gen+=1
        j=int(np.argmin(scores))
        if scores[j]<best: best=float(scores[j]); point=children[j].copy()
        # Success feedback, based on the complete offspring operator, not pure mutation.
        if cfg.adaptive:
            success=float(np.mean(scores<f[a])); sigma=float(np.clip(sigma*np.exp(.8*(success-.2)),1e-4,.3))
        # Full offspring replacement, except retained best parents; no re-evaluation.
        if n==mu:
            keep=np.argsort(f)[:cfg.elite]; worst=np.argsort(scores)[-cfg.elite:][::-1]
            better=f[keep]<scores[worst]; children[worst[better]]=p[keep[better]]; scores[worst[better]]=f[keep[better]]
            p,f=children,scores
        else:
            # Final partial generation: update archive but do not replace population.
            pass
        history.append((gen,used,best,sigma,float(np.mean(np.std(p,axis=0))/width)))
    return Result(best,point,used,history,perf_counter()-start)

def random_search(problem,budget,seed,chunk=60):
    if budget<1 or chunk<1: raise ValueError('positive budget and chunk required')
    rng=np.random.default_rng(seed); lo,hi=problem.bounds; start=perf_counter(); best=float('inf'); point=None; hist=[]; used=0
    while used<budget:
        n=min(chunk,budget-used); p=rng.uniform(lo,hi,(n,problem.dimension)); f=problem.evaluate(p); used+=n; j=int(np.argmin(f))
        if f[j]<best: best=float(f[j]); point=p[j].copy()
        hist.append((len(hist),used,best,float('nan'),float('nan')))
    return Result(best,point,used,hist,perf_counter()-start)
