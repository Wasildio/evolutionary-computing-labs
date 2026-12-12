"""Independent exact reference: enumerate each module, combine via 2-resource DP.
Works for the supplied disjoint six-feature modules only. Not part of GA.
"""
import numpy as np
from .problem import bits

def solve(problem):
    groups={}
    for i,f in enumerate(problem.features): groups.setdefault(f.module,[]).append(i)
    B,T=problem.budget,problem.deadline
    dp=np.full((B+1,T+1),-1,dtype=np.int64); dp[0,0]=0
    stages=[]
    for ids in groups.values():
        groupmask=sum(1<<i for i in ids)
        if any(problem.deps[i]&~groupmask for i in ids): raise ValueError('cross-module dependency')
        nxt=np.full_like(dp,-1); chosen=np.zeros_like(dp,dtype=np.uint64)
        for local in range(1<<len(ids)):
            m=sum(1<<ids[j] for j in bits(local))
            if problem.missing(m): continue
            c,t,v=problem.totals(m)
            if c>B or t>T: continue
            src=dp[:B+1-c,:T+1-t]; dest=nxt[c:,t:]; ch=chosen[c:,t:]
            cand=src+v; take=(src>=0)&(cand>dest)
            dest[take]=cand[take]; ch[take]=m
        stages.append(chosen); dp=nxt
    c,t=map(int,np.unravel_index(dp.argmax(),dp.shape)); value=int(dp[c,t]); m=0
    for ch in reversed(stages):
        part=int(ch[c,t]); m|=part; dc,dt,_=problem.totals(part); c-=dc; t-=dt
    assert c==t==0 and problem.evaluate(m)[1] and problem.totals(m)[2]==value
    return m,value
