import unittest
import numpy as np
from recall.hybrid import Hybrid, uncertain
from recall.synthetic import generate

class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events=generate(seed=42)[0]
        cls.model=Hybrid().fit(cls.events)
        cls.result=cls.model.replay(cls.events)

    def test_inclusive_bounds(self):
        np.testing.assert_array_equal(uncertain([.41999,.42,.5,.58,.58001]),[0,1,1,1,0])

    def test_outside_unchanged(self):
        r=self.result
        self.assertTrue(np.isfinite(r.hybrid).all() and r.hybrid.between(0,1).all())
        np.testing.assert_array_equal(r.hlr[~r.in_band],r.hybrid[~r.in_band])
        self.assertTrue((r.hlr[r.in_band]!=r.hybrid[r.in_band]).any())

    def test_no_same_day_or_future_outcomes(self):
        e=self.events.copy()
        e.loc[e.day>=46,'remembered']=1-e.loc[e.day>=46,'remembered']
        alt=self.model.replay(e)
        for name in ['hlr','hybrid']:
            np.testing.assert_allclose(alt.loc[alt.day<=46,name],self.result.loc[self.result.day<=46,name],atol=1e-12)

    def test_baseline_reproduced(self):
        r=self.result
        self.assertEqual(len(r),909)
        self.assertEqual(r.in_band.sum(),168)
        self.assertEqual(((r.hlr>=.5)==r.remembered).sum(),674)
