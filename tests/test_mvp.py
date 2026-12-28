import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from recall.synthetic import generate,COLS
from recall.database import Database,PAGE_SIZE,ROWS_PER_PAGE
from recall.features import make_features,FEATURES
from recall.models import train
from recall.planner import make_plan
from recall.semantic import build_vectors,retrieve

ROOT=Path(__file__).resolve().parents[1]
class MVPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events,cls.notes=generate(students=12)
        cls.samples,_=make_features(cls.events)
        cls.models,cls.metrics=train(cls.samples)
    def test_deterministic(self):
        pd.testing.assert_frame_equal(self.events,generate(students=12)[0])
    def test_no_current_outcome_leakage(self):
        events=pd.DataFrame([[1,0,0,1,0,10,0,4,0,1],[1,0,0,1,3,10,0,4,1,1],[1,0,0,1,7,10,0,4,2,0]],columns=COLS)
        a,_=make_features(events)
        events.loc[1,"remembered"]=0
        b,_=make_features(events)
        pd.testing.assert_series_equal(a.iloc[0][FEATURES],b.iloc[0][FEATURES])
        self.assertEqual(a.iloc[1].previous_successes,1)
        self.assertEqual(b.iloc[1].previous_successes,0)
    def test_same_day_topic_no_leakage(self):
        events=pd.DataFrame([[1,0,0,1,0,10,0,4,0,1],[1,1,0,1,0,10,0,4,0,1],[1,0,0,1,3,10,0,4,1,1],[1,1,0,1,3,10,0,4,1,0]],columns=COLS)
        a,_=make_features(events)
        self.assertEqual(a.topic_mastery.tolist(),[.5,.5])
    def test_split(self):
        day=self.metrics["split_day"]
        self.assertEqual(self.metrics["train_rows"],sum(self.samples.day<day))
        self.assertEqual(self.metrics["test_rows"],sum(self.samples.day>=day))
    def test_hlr_decays(self):
        rows=pd.concat([self.samples.iloc[[0]]]*3,ignore_index=True)
        rows["days_elapsed"]=[0,5,10]
        p=self.models["half_life_regression"].predict_proba(rows)[:,1]
        self.assertTrue(np.all(np.diff(p)<0))
    def test_plan_budget(self):
        _,candidates=make_features(self.events,int(self.events.day.max())+1)
        for budget in [0,10,45,100]:
            plan=make_plan(candidates,self.models,1,budget)
            self.assertLessEqual(sum(x["minutes"] for x in plan),budget)
            self.assertEqual(len(plan),len({x["problem"] for x in plan}))
    def test_semantic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"vectors.vdb"
            v,_=build_vectors(self.notes,path)
            query=self.notes.iloc[0].mistake
            results=retrieve(query,v,path,3)
            self.assertTrue(results)
            self.assertAlmostEqual(results[0]["score"],1,places=5)
    def test_database_persistence_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            self.events.to_csv(d/"source.csv",index=False)
            db=Database(d/"store.rdb")
            self.assertEqual(db.import_csv(d/"source.csv"),len(self.events))
            self.assertEqual(db.path.stat().st_size%PAGE_SIZE,0)
            reopened=Database(db.path)
            reopened.export_csv(d/"result.csv")
            pd.testing.assert_frame_equal(self.events,pd.read_csv(d/"result.csv"),check_dtype=False)
            with open(db.path,"r+b") as f:f.truncate(4097)
            with self.assertRaises(ValueError): list(reopened.read_records())
    def test_database_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Database(Path(tmp)/"store.rdb")
            db.write_records(self.events.itertuples(index=False,name=None))
            expected=self.events[self.events.student_id==1].reset_index(drop=True)
            actual=pd.DataFrame(db.read_records(student_id=1),columns=COLS)
            pd.testing.assert_frame_equal(expected,actual,check_dtype=False)
            self.assertEqual(list(db.read_records(student_id=999)),[])
    def test_empty_and_invalid_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Database(Path(tmp)/"store.rdb")
            self.assertEqual(db.write_records([]),0)
            self.assertEqual(db.path.stat().st_size,PAGE_SIZE)
            self.assertEqual(list(db.read_records()),[])
            with self.assertRaises(ValueError): db.write_records([(1,)*9])
            self.assertEqual(list(db.read_records()),[])
    def test_page_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Database(Path(tmp)/"store.rdb")
            row=(1,0,0,1,0,10,0,4,0,1)
            for count in [ROWS_PER_PAGE-1,ROWS_PER_PAGE,ROWS_PER_PAGE+1]:
                db.write_records([row]*count)
                self.assertEqual(len(list(db.read_records())),count)
                self.assertEqual(db.path.stat().st_size,PAGE_SIZE*(1+(count+ROWS_PER_PAGE-1)//ROWS_PER_PAGE))

if __name__=="__main__":unittest.main()
