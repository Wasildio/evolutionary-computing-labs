import itertools, random, tempfile, unittest
from dataclasses import replace
from pathlib import Path
from src.problem import Problem,Feature,generate,write_instance,load_instance,bits
from src.algorithm import CONFIGS,cross,mutate,run
from src.exact import solve

class Lab02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.p=load_instance(Path(__file__).resolve().parents[1]/'data')
    def test_generation(self):
        with tempfile.TemporaryDirectory() as d:
            write_instance(d); p=load_instance(d); self.assertEqual(p.features,self.p.features)
            self.assertEqual(p.features,tuple(generate())); self.assertEqual(p.n,36)
    def test_examples(self):
        p=self.p
        for m in [1,1<<6,0]: self.assertTrue(p.evaluate(m)[1])
        for m in [1<<3,p.full]: self.assertFalse(p.evaluate(m)[1]); self.assertLess(p.evaluate(m)[0],0)
    def test_lookup_matches_direct_sums(self):
        rng=random.Random(12); p=self.p
        for _ in range(500):
            m=rng.getrandbits(p.n); fs=p.decode(m)
            self.assertEqual(p.totals(m),(sum(f.cost for f in fs),sum(f.days for f in fs),sum(f.value for f in fs)))
            self.assertEqual(p.missing(m),sum(not(m>>j&1) for f in fs for j in f.deps))
    def test_repair_feasibility_and_idempotence(self):
        rng=random.Random(7); p=self.p
        for m in [0,p.full]+[rng.getrandbits(p.n) for _ in range(1000)]:
            out=p.repair(m); self.assertTrue(p.evaluate(out)[1]); self.assertEqual(p.repair(out),out)
            if p.evaluate(m)[1]: self.assertEqual(m,out)
    def test_repair_adds_transitive_dependencies(self):
        self.assertEqual(self.p.repair(1<<3),0b1011)
    def test_crossover_invariant(self):
        rng=random.Random(10); n=self.p.n; full=self.p.full
        for kind in ['onepoint','uniform']:
            for _ in range(100):
                a,b=rng.getrandbits(n),rng.getrandbits(n); c=cross(a,b,n,kind,rng)
                self.assertEqual(c&~full,0); self.assertEqual(c&~(a|b),0); self.assertEqual(c&(a&b),a&b)
    def test_mutation_boundaries(self):
        p=self.p; rng=random.Random(2); m=rng.getrandbits(p.n)
        self.assertEqual(mutate(m,p.n,0,rng),m); self.assertEqual(mutate(m,p.n,1,rng),p.full^m)
    def test_budget_and_archive(self):
        p=self.p
        for c in CONFIGS:
            r,h=run(p,replace(c,budget=123),42); m=sum(1<<i for i,b in enumerate(r['mask']) if b=='1')
            self.assertEqual(r['evaluations'],123); self.assertEqual(h[-1]['evaluations'],123)
            self.assertTrue(p.evaluate(m)[1]); self.assertEqual(p.totals(m)[2],r['best_value'])
            self.assertEqual([z['best'] for z in h],sorted(z['best'] for z in h))
            if c.handling=='repair': self.assertEqual(r['feasible_fraction'],1)
    def test_seed_reproducibility(self):
        for c in CONFIGS:
            c=replace(c,budget=237); a,h=run(self.p,c,11); b,j=run(self.p,c,11)
            a.pop('seconds'); b.pop('seconds'); self.assertEqual(a,b); self.assertEqual(h,j)
    def test_exact_against_bruteforce(self):
        fs=[Feature(1,'A','a',2,3,5,()),Feature(2,'A','b',3,2,10,(0,)),Feature(3,'B','c',2,1,6,()),Feature(4,'B','d',1,3,7,(2,))]
        for budget,deadline in itertools.product(range(1,9),repeat=2):
            p=Problem(fs,budget,deadline); m,v=solve(p)
            self.assertEqual(v,max(p.totals(x)[2] for x in range(16) if p.evaluate(x)[1])); self.assertTrue(p.evaluate(m)[1])
    def test_exact_instance(self):
        m,v=solve(self.p); self.assertEqual(v,844); self.assertTrue(self.p.evaluate(m)[1])
    def test_reject_cross_module_dp(self):
        p=Problem([Feature(1,'a','a',1,1,1,()),Feature(2,'b','b',1,1,1,(0,))],2,2)
        with self.assertRaises(ValueError): solve(p)

if __name__=='__main__': unittest.main()
