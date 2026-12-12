import unittest
import numpy as np
from src.problems import Problem,variant_number
from src.algorithm import Config,ga,random_search,repair,select

class TestProblems(unittest.TestCase):
    def test_variant_formula(self):
        self.assertEqual(variant_number(1,0,26),4)
        self.assertEqual(variant_number(1,1,26),11)
        self.assertEqual(variant_number(1,2,26),18)
        self.assertEqual(variant_number(10,1,26),4)
        self.assertEqual(Problem(4).dimension,9)
    def test_all_vectorized(self):
        rng=np.random.default_rng(42)
        for v in range(1,21):
            with self.subTest(v=v):
                p=Problem(v); self.assertEqual(p.dimension,5+v%6)
                x=rng.uniform(*p.bounds,(8,p.dimension))
                y=p.evaluate(x); self.assertEqual(y.shape,(8,)); self.assertTrue(np.all(np.isfinite(y)))
                np.testing.assert_allclose(y,[p.evaluate(z) for z in x],rtol=1e-12,atol=1e-10)
    def test_reference_values(self):
        for v in (1,3,4,5,8,11,13,15,16,17,18):
            p=Problem(v); self.assertAlmostEqual(float(p.evaluate(np.zeros(p.dimension))),0,places=10)
        for v in (2,7,19,20):
            p=Problem(v); x=np.ones(p.dimension)*(1 if v in (2,7) else -1)
            self.assertAlmostEqual(float(p.evaluate(x)),0,places=10)
        p=Problem(12); self.assertAlmostEqual(float(p.evaluate(np.sqrt(np.arange(1,p.dimension+1)))),0,places=10)
        p=Problem(9); x=[1.];
        for _ in range(p.dimension-1): x.append(np.sqrt(x[-1]/2))
        self.assertAlmostEqual(float(p.evaluate(x)),0,places=10)
    def test_invalid_dimension(self):
        with self.assertRaises(ValueError): Problem(3).evaluate([1,2])

class TestGA(unittest.TestCase):
    def test_repair(self):
        np.testing.assert_array_equal(repair(np.array([-5,0,7]),-1,2),[-1,0,2])
    def test_tournament(self):
        f=np.array([9.,2.,-3.,5.]); r=np.random.default_rng(19); reference=r.integers(4,size=(30,3)); expected=reference[np.arange(30),np.argmin(f[reference],axis=1)]
        np.testing.assert_array_equal(select(f,30,3,np.random.default_rng(19)),expected)
    def test_reproducibility_and_exact_budget(self):
        p=Problem(4); a=ga(p,Config(),1001,99); b=ga(p,Config(),1001,99)
        self.assertEqual(a.best,b.best); np.testing.assert_array_equal(a.point,b.point); self.assertEqual(a.history,b.history)
        self.assertEqual(a.evaluations,1001); self.assertEqual(a.history[-1][1],1001)
        self.assertTrue(np.all(np.diff([r[2] for r in a.history])<=0))
        self.assertTrue(np.all((a.point>=p.bounds[0])&(a.point<=p.bounds[1])))
        self.assertAlmostEqual(a.best,float(p.evaluate(a.point)))
    def test_count_actual_candidates(self):
        class Counted:
            dimension=5; bounds=(-1,1)
            count=0
            def evaluate(self,x):
                self.count+=len(x); return np.sum(x*x,axis=1)
        for method in (lambda p:ga(p,Config(),1001,1),lambda p:random_search(p,1001,1)):
            p=Counted(); r=method(p); self.assertEqual(p.count,r.evaluations); self.assertEqual(p.count,1001)
    def test_random(self):
        p=Problem(4); a=random_search(p,1001,7); b=random_search(p,1001,7)
        self.assertEqual(a.best,b.best); self.assertEqual(a.evaluations,1001); np.testing.assert_array_equal(a.point,b.point)
    def test_all_variants_smoke(self):
        for v in range(1,21):
            with self.subTest(v=v):
                p=Problem(v); r=ga(p,Config(),180,12)
                self.assertTrue(np.isfinite(r.best)); self.assertTrue(np.all((r.point>=p.bounds[0])&(r.point<=p.bounds[1])))
    def test_invalid_config(self):
        with self.assertRaises(ValueError): ga(Problem(1),Config(population=20),100,1)

if __name__=='__main__': unittest.main()
