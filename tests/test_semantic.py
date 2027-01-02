import tempfile,unittest
from pathlib import Path
import numpy as np
from recall.semantic import build_vectors,retrieve
from recall.synthetic import generate

class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path=Path(cls.tmp.name)/'notes.vdb'
        cls.notes=generate(42)[1]
        cls.encoder,cls.labels=build_vectors(cls.notes,cls.path)

    def test_vectors(self):
        with np.load(self.path,allow_pickle=False) as d:
            self.assertEqual(d['vectors'].shape,(len(self.notes),384))
            np.testing.assert_allclose(np.linalg.norm(d['vectors'],axis=1),1,atol=1e-5)
            self.assertEqual(len(set(self.labels)),6)

    def test_private_filter(self):
        res=retrieve('array',self.encoder,self.path,student_id=1)
        self.assertTrue(res)
        self.assertTrue(all(r['student_id']==1 for r in res))
        self.assertEqual(len(res),len(set(r['mistake'] for r in res)))
        self.assertFalse(retrieve(' ',self.encoder,self.path))
        self.assertFalse(retrieve('graph',self.encoder,self.path,student_id=999))

    def test_old_index(self):
        with tempfile.TemporaryDirectory() as d:
            old=Path(d)/'legacy.npz'
            np.savez(old,vectors=np.zeros((1,20)))
            with self.assertRaisesRegex(ValueError,'rebuild'):
                retrieve('tree',self.encoder,old)
